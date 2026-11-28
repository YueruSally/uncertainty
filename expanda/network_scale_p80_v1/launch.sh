#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
workers="${1:-2}"
case "$workers" in 1|2) ;; *) printf 'workers must be 1 or 2\n' >&2; exit 2;; esac
out="${2:-$PWD/transformer_ppo_runs/diagnostics/ccp_alpha08_network_scale_s0_s7_s10_v1}"
parent="${3:-$PWD/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1}"
mkdir -p "$out/logs"
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
log="$out/logs/driver_${stamp}_$$.log"
# All computation, including preflight, is detached from the terminal. No TTY flow-control stalls.
nohup python3 -B -u network_scale_p80_v1/entry.py --out "$out" --parent "$parent" --workers "$workers" > "$log" 2>&1 < /dev/null &
pid=$!
printf 'Network P80 PID: %s\nOutput: %s\nLog: %s\n' "$pid" "$out" "$log"
printf 'Live progress: python3 -B network_scale_p80_v1/monitor.py --out "%s"\n' "$out"
printf 'Live log: tail -F "%s"\n' "$log"
