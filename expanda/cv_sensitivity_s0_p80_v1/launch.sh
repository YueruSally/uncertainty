#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
OUT="$PWD/transformer_ppo_runs/diagnostics/ccp_cv_s0_p80_stage1_v1"
LOG="$PWD/transformer_ppo_runs/diagnostics/cv_s0_p80_stage1_$(date -u +%Y%m%dT%H%M%SZ)_$$.log"
mkdir -p "$(dirname "$OUT")"
nohup nice -n 10 python3 -B -u cv_sensitivity_s0_p80_v1/stage1.py --out "$OUT" >"$LOG" 2>&1 </dev/null &
PID=$!
printf 'Stage 1 PID: %s\nOutput: %s\nLog: %s\n' "$PID" "$OUT" "$LOG"
printf 'Monitor: python3 -B cv_sensitivity_s0_p80_v1/monitor.py\n'
printf 'Live log: tail -F "%s"\n' "$LOG"
