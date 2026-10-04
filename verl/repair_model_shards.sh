#!/bin/bash
# Usage: ./repair_model_shards.sh <hf_repo_id> <local_model_dir>
# Checks every *.safetensors shard against the sha256 published on the hub and
# re-downloads (in place) any shard that is missing or does not match.
# Writes RUNNING / OK / FAILED to <local_model_dir>/.repair_status for the eval queues.
set -u
REPO=${1:?hf repo id required}
DIR=${2:?local model dir required}

source /root/miniconda3/etc/profile.d/conda.sh
conda activate ttrl
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_ENABLE_HF_TRANSFER=0 HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_ETAG_TIMEOUT=60

STATUS="$DIR/.repair_status"
log() { echo "[$(date '+%F %T')] $*"; }
sha() { sha256sum "$1" | cut -d' ' -f1; }

echo RUNNING > "$STATUS"
cd "$DIR" || exit 1

# Copies moved aside by the first (interrupted) repair attempt today are known-bad.
rm -f ./*.safetensors.corrupt_zero_20260925

manifest=""
for attempt in $(seq 1 10); do
  manifest=$(curl -s --max-time 60 "$HF_ENDPOINT/api/models/$REPO/tree/main" | python -c '
import json, sys
for x in json.load(sys.stdin):
    if x["path"].endswith(".safetensors"):
        print(x["path"], x["lfs"]["oid"])
' 2>/dev/null)
  [ -n "$manifest" ] && break
  log "could not fetch manifest (attempt $attempt), retrying in 30s"; sleep 30
done
if [ -z "$manifest" ]; then echo FAILED > "$STATUS"; log "no manifest, giving up"; exit 1; fi
log "manifest:"; echo "$manifest"

while read -r f exp <&3; do
  ok=0
  if [ -f "$f" ] && [ "$(sha "$f")" = "$exp" ]; then ok=1; log "$f already OK"; fi
  if [ $ok = 0 ] && [ -f "$f" ]; then rm -f "$f"; log "removed bad $f"; fi
  for attempt in $(seq 1 20); do
    [ $ok = 1 ] && break
    rm -f ".cache/huggingface/download/$f.metadata"
    log "attempt $attempt: downloading $f"
    if ! hf download "$REPO" "$f" --local-dir "$DIR" < /dev/null; then
      log "download error, retrying in 30s (partial file kept for resume)"; sleep 30; continue
    fi
    got=$(sha "$f")
    if [ "$got" = "$exp" ]; then
      ok=1; log "$f sha256 OK"
    else
      log "$f sha256 MISMATCH ($got), deleting fresh copy and retrying"
      rm -f "$f" .cache/huggingface/download/*."$exp".incomplete
    fi
  done
  if [ $ok = 0 ]; then echo FAILED > "$STATUS"; log "giving up on $f"; exit 1; fi
done 3<<< "$manifest"

echo OK > "$STATUS"
log "all shards verified OK"
