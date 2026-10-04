#!/usr/bin/env bash
set -u

run_log=${1:?run log required}
exit_file=${2:?exit file required}
health_log=${3:?health log required}

for ((sample = 0; sample < 720; sample++)); do
  if [[ -f "$exit_file" ]]; then
    printf '%s FINISHED exit=%s\n' "$(date '+%F %T')" "$(cat "$exit_file")" >> "$health_log"
    exit 0
  fi

  now=$(date +%s)
  if [[ -f "$run_log" ]]; then
    bytes=$(stat -c %s "$run_log")
    mtime=$(stat -c %Y "$run_log")
    age=$((now - mtime))
  else
    bytes=0
    age=-1
  fi

  gpu_util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null)
  avg_util=$(printf '%s\n' "$gpu_util" | awk 'NF { total += $1; count++ } END { if (count) printf "%.0f", total / count; else print 0 }')
  gpu_summary=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu,pstate --format=csv,noheader 2>/dev/null | tr '\n' ';')

  state=ACTIVE
  if (( age < 0 )); then
    state=QUEUED
  elif (( age > 1800 && avg_util < 10 )); then
    state=STALL_SUSPECTED
  elif (( age > 7200 )); then
    state=LONG_SILENCE_REVIEW
  fi
  printf '%s %s log_bytes=%s log_age_sec=%s avg_gpu_util=%s gpu="%s"\n' \
    "$(date '+%F %T')" "$state" "$bytes" "$age" "$avg_util" "$gpu_summary" >> "$health_log"
  sleep 60
done

printf '%s MONITOR_TIMEOUT\n' "$(date '+%F %T')" >> "$health_log"
