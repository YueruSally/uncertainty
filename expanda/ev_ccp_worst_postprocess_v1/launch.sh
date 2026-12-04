#!/usr/bin/env bash
set -euo pipefail
EV_COMPARE_EXP=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$EV_COMPARE_EXP"
EV_COMPARE_STAMP=$(date -u +%Y%m%dT%H%M%SZ)_$$
EV_COMPARE_OUT="$EV_COMPARE_EXP/results/ev_ccp_worst_1000_$EV_COMPARE_STAMP"
EV_COMPARE_LOG="$EV_COMPARE_EXP/results/ev_ccp_worst_1000_$EV_COMPARE_STAMP.log"
mkdir -p "$EV_COMPARE_EXP/results"
nohup python3 -B -u ev_ccp_worst_postprocess_v1/run.py --hv-only --out "$EV_COMPARE_OUT" >"$EV_COMPARE_LOG" 2>&1 </dev/null &
printf 'PID: %s\nNew output: %s\nLive log: tail -F "%s"\n' "$!" "$EV_COMPARE_OUT" "$EV_COMPARE_LOG"
