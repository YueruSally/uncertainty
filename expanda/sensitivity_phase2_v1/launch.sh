#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
DIAG="$PWD/transformer_ppo_runs/diagnostics"
PARENT="$DIAG/ccp_alpha08_single_full_v1"
CV1="$DIAG/ccp_cv_s0_p80_stage1_v1"
AUDIT="$DIAG/confidence_grid_stage1_20261128T174143796945Z"
CV2="$DIAG/ccp_cv_s0_p80_stage2_v1"
CONF="$DIAG/ccp_confidence_grid_shared_sl_phase2_v1"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# Complete both source checks before either study begins computational work.
python3 -B -u sensitivity_phase2_v1/phase2.py --study cv --parent "$PARENT" --cv-stage1 "$CV1" --out "$CV2" --prepare-only
python3 -B -u sensitivity_phase2_v1/phase2.py --study confidence --parent "$PARENT" --audit "$AUDIT" --out "$CONF" --prepare-only
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$CV2/logs" "$CONF/logs"
CVLOG="$CV2/logs/driver_${STAMP}_$$.log"
CFLOG="$CONF/logs/driver_${STAMP}_$$.log"
nohup nice -n 10 python3 -B -u sensitivity_phase2_v1/phase2.py --study cv --parent "$PARENT" --cv-stage1 "$CV1" --out "$CV2" --workers 1 >"$CVLOG" 2>&1 </dev/null &
CVPID=$!
nohup nice -n 10 python3 -B -u sensitivity_phase2_v1/phase2.py --study confidence --parent "$PARENT" --audit "$AUDIT" --out "$CONF" --workers 2 >"$CFLOG" 2>&1 </dev/null &
CFPID=$!
printf 'CV stage 2 PID: %s\nOutput: %s\nLog: %s\nConfidence SL PID: %s\nOutput: %s\nLog: %s\n' "$CVPID" "$CV2" "$CVLOG" "$CFPID" "$CONF" "$CFLOG"
printf 'Monitor: python3 -B -u sensitivity_phase2_v1/monitor.py --watch\n'
