import multiprocessing as mp
import os
import signal
from collections import defaultdict
from concurrent.futures import (
    FIRST_COMPLETED,
    ProcessPoolExecutor,
    as_completed,
    wait,
)

from verl.utils.reward_score.ttrl.auto_extract import auto_extract
from verl.utils.reward_score.ttrl.qwen.qwen_eval import (
    qwen_reward_fn,
    qwen_reward_fn_gpqa,
    simplerl_reward_fn,
)
from verl.utils.reward_score.ttrl.latex_clean import normalize_latex


# Module-level mapping so worker processes can look up verify functions by name.
_TASK2VERIFY = {
    "math": qwen_reward_fn,
    "simplerl_math": simplerl_reward_fn,
    "gpqa": qwen_reward_fn_gpqa,
}

# The defaults remain compatible with training. Evaluation opts into the
# environment settings exported by test_three_datasets.sh.
_DEFAULT_NUM_WORKERS = min(8, os.cpu_count() or 1)
_MIN_PARALLEL_BATCH = 16
_SAFE_MIN_PARALLEL_BATCH = max(
    _MIN_PARALLEL_BATCH,
    int(os.getenv("TTRL_VERIFY_MIN_PARALLEL_BATCH", "256")),
)
_VERIFY_TIMEOUT_SECONDS = float(os.getenv("TTRL_VERIFY_TIMEOUT_SECONDS", "0"))
_VERIFY_CHUNK_SIZE = max(1, int(os.getenv("TTRL_VERIFY_CHUNK_SIZE", "64")))
_PROGRESS_EVERY = max(0, int(os.getenv("TTRL_VERIFY_PROGRESS_EVERY", "0")))
_PROCESS_START_METHOD = os.getenv("TTRL_VERIFY_PROCESS_START_METHOD")


class _VerificationTimeout(TimeoutError):
    pass


def _handle_timeout(signum, frame):
    del signum, frame
    raise _VerificationTimeout("verification timed out")


def _verify_single(args):
    """Worker function for one verification. The tuple is picklable."""
    task, output_text, label = args
    cleaned = normalize_latex(output_text)
    verify_fn = _TASK2VERIFY[task]

    if _VERIFY_TIMEOUT_SECONDS <= 0 or not hasattr(signal, "setitimer"):
        return verify_fn(cleaned, label)

    try:
        previous_handler = signal.signal(signal.SIGALRM, _handle_timeout)
    except ValueError:
        # Signal handlers are only available from a process' main thread.
        return verify_fn(cleaned, label)

    signal.setitimer(signal.ITIMER_REAL, _VERIFY_TIMEOUT_SECONDS)
    try:
        return verify_fn(cleaned, label)
    except _VerificationTimeout:
        return 0.0
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)


def _verify_chunk(args):
    """Verify one bounded chunk to reduce IPC and avoid flooding the pipe."""
    start_idx, task, outputs, labels = args
    values = [
        _verify_single((task, output, label))
        for output, label in zip(outputs, labels)
    ]
    return start_idx, values


def _verify_parallel_bounded(task, all_outputs, all_labels, num_workers):
    """Run a spawn-based, bounded process pool safe to call from a Ray worker."""
    n = len(all_outputs)
    chunks = [
        (
            start,
            task,
            all_outputs[start : start + _VERIFY_CHUNK_SIZE],
            all_labels[start : start + _VERIFY_CHUNK_SIZE],
        )
        for start in range(0, n, _VERIFY_CHUNK_SIZE)
    ]
    rewards = [0.0] * n
    context = mp.get_context(_PROCESS_START_METHOD or "spawn")
    max_in_flight = max(num_workers * 2, 1)
    completed = 0

    with ProcessPoolExecutor(
        max_workers=num_workers, mp_context=context
    ) as executor:
        chunk_iter = iter(chunks)
        futures = {}

        for _ in range(min(max_in_flight, len(chunks))):
            chunk = next(chunk_iter)
            futures[executor.submit(_verify_chunk, chunk)] = chunk[0]

        while futures:
            done, _ = wait(futures, return_when=FIRST_COMPLETED)
            for future in done:
                futures.pop(future)
                start_idx, values = future.result()
                rewards[start_idx : start_idx + len(values)] = values
                previous_completed = completed
                completed += len(values)
                crossed_progress_boundary = (
                    _PROGRESS_EVERY
                    and completed // _PROGRESS_EVERY
                    != previous_completed // _PROGRESS_EVERY
                )
                if _PROGRESS_EVERY and (
                    crossed_progress_boundary
                    or (
                        completed == n
                        and n >= _PROGRESS_EVERY
                    )
                ):
                    print(
                        f"[auto_verify] parallel progress: {completed}/{n}",
                        flush=True,
                    )

                try:
                    chunk = next(chunk_iter)
                except StopIteration:
                    continue
                futures[executor.submit(_verify_chunk, chunk)] = chunk[0]

    return rewards


def _verify_parallel_legacy(task, all_outputs, all_labels, num_workers):
    """Keep the original training behavior unless safe eval mode is enabled."""
    work_items = [
        (task, output, label)
        for output, label in zip(all_outputs, all_labels)
    ]
    rewards = [0.0] * len(work_items)
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {
            executor.submit(_verify_single, item): idx
            for idx, item in enumerate(work_items)
        }
        for future in as_completed(futures):
            rewards[futures[future]] = future.result()
    return rewards


def verify_many(task, all_outputs, all_labels, num_workers=None):
    """Verify model outputs against labels without prediction metadata."""
    assert task in _TASK2VERIFY, f"{task} not in {list(_TASK2VERIFY.keys())}"
    assert len(all_outputs) == len(all_labels), (
        f"{len(all_outputs)} outputs vs {len(all_labels)} labels"
    )

    if num_workers is None:
        env_num_workers = os.getenv("TTRL_VERIFY_NUM_WORKERS")
        if env_num_workers is None:
            num_workers = _DEFAULT_NUM_WORKERS
        else:
            try:
                num_workers = int(env_num_workers)
            except ValueError:
                print(
                    "[auto_verify] Invalid TTRL_VERIFY_NUM_WORKERS="
                    f"{env_num_workers!r}; using {_DEFAULT_NUM_WORKERS}"
                )
                num_workers = _DEFAULT_NUM_WORKERS

    n = len(all_outputs)
    parallel_threshold = (
        _SAFE_MIN_PARALLEL_BATCH
        if _PROCESS_START_METHOD
        else _MIN_PARALLEL_BATCH
    )
    if num_workers > 1 and n >= parallel_threshold:
        try:
            if _PROCESS_START_METHOD:
                rewards = _verify_parallel_bounded(
                    task, all_outputs, all_labels, num_workers
                )
            else:
                rewards = _verify_parallel_legacy(
                    task, all_outputs, all_labels, num_workers
                )
        except Exception as exc:
            print(
                f"[auto_verify] Parallel execution failed ({exc}), "
                "falling back to serial",
                flush=True,
            )
            rewards = _verify_serial(task, all_outputs, all_labels)
    else:
        rewards = _verify_serial(task, all_outputs, all_labels)

    return rewards


def auto_verify(
    task,
    all_outputs,
    all_labels,
    extra_info=None,
    num_workers=None,
):
    """Verify outputs and return rewards plus extracted predictions."""
    verify_extra_info = defaultdict(list)
    rewards = verify_many(
        task, all_outputs, all_labels, num_workers=num_workers
    )

    verify_extra_info["acc"] = rewards
    verify_extra_info["pred"] = auto_extract(
        task, all_outputs, extra_info=extra_info
    )

    return rewards, verify_extra_info


def _verify_serial(task, all_outputs, all_labels):
    """Serial verification fallback with timeout and progress support."""
    rewards = []
    total = len(all_outputs)
    for index, (output, label) in enumerate(
        zip(all_outputs, all_labels), start=1
    ):
        rewards.append(_verify_single((task, output, label)))
        if _PROGRESS_EVERY and (
            index % _PROGRESS_EVERY == 0
            or (index == total and total >= _PROGRESS_EVERY)
        ):
            print(
                f"[auto_verify] serial progress: {index}/{total}",
                flush=True,
            )
    return rewards
