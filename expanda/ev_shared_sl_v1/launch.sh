#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
EV_OUT="$PWD/results/ev"
mkdir -p "$EV_OUT/logs"
EV_STAMP=$(date -u +%Y%m%dT%H%M%SZ)
EV_LOG="$EV_OUT/logs/driver_${EV_STAMP}_$$.log"
nohup nice -n 10 python3 -B -u ev_shared_sl_v1/entry.py --out "$EV_OUT" --workers 2 >"$EV_LOG" 2>&1 </dev/null &
EV_PID=$!
printf 'EV driver PID: %s\nOutput: %s\nLog: %s\n' "$EV_PID" "$EV_OUT" "$EV_LOG"
printf 'Live log: tail -F "%s"\nMonitor: python3 -B ev_shared_sl_v1/monitor_ev.py --watch\n' "$EV_LOG"
printf 'The driver performs all alignment checks before collection; launch is not proof of preflight success.\n'
