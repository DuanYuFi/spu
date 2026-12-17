#!/usr/bin/env bash
set -euo pipefail
data=$1
logs=$2
shift 2
mkdir -p "$logs"
pids=()
for rank in 0 1 2; do
  python -u worker.py "$rank" 127.0.0.1:32341,127.0.0.1:32342,127.0.0.1:32343 "local-$$" "$data/$rank" "$@" >"$logs/$rank.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if ((status)); then
  grep -hE 'Error|failed|exception' "$logs"/*.log | head -20
  exit 1
fi
python report.py "$logs" "$data" "$@"
