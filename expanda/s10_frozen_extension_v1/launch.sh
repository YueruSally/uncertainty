#!/usr/bin/env bash
set -euo pipefail
S10_CODE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
S10_ROOT="${1:?Provide NEW experiment output directory}"
S10_SOURCE="${2:-/home/lunet/cokt2/uncertainty-learning-components/expanda}"
mkdir -p "$S10_ROOT/logs"
S10_LOG="$S10_ROOT/logs/driver_$(date -u +%Y%m%dT%H%M%SZ)_$$.log"
nohup /opt/anaconda/bin/python3 -B -u "$S10_CODE_DIR/driver.py" --out "$S10_ROOT" --source "$S10_SOURCE" > "$S10_LOG" 2>&1 < /dev/null &
S10_PID=$!
printf '后台 PID：%s\n输出目录：%s\n主日志：%s\n进度：%s/STATUS.json\n冒烟结果：%s/SMOKE.json\n失败任务：%s/FAILED_TASKS.json\n' "$S10_PID" "$S10_ROOT" "$S10_LOG" "$S10_ROOT" "$S10_ROOT" "$S10_ROOT"
printf '续跑（完成任务校验后跳过）：bash "%s/launch.sh" "%s" "%s"\n' "$S10_CODE_DIR" "$S10_ROOT" "$S10_SOURCE"
/opt/anaconda/bin/python3 -B -u "$S10_CODE_DIR/monitor.py" "$S10_ROOT" --until-started
