#!/usr/bin/env bash
# Copy/package only. No training, searches or objective evaluations are started.
set -euo pipefail
expanda_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
build_stamp="$(date -u +%Y%m%dT%H%M%SZ)_$$"
package_dir="$expanda_dir/full_repository_$build_stamp"
package_log="$expanda_dir/full_repository_build_$build_stamp.log"
nohup python3 -B -u "$expanda_dir/full_repository_v1/build.py" \
  --out "$package_dir" >"$package_log" 2>&1 </dev/null &
package_pid=$!
printf '打包进程 PID：%s\n新目录：%s\n完成后的 ZIP：%s.zip\n日志：%s\n' \
  "$package_pid" "$package_dir" "$package_dir" "$package_log"
printf '实时查看：tail -F "%s"\n' "$package_log"
printf '完成标记：%s/COMPLETE.json（失败时是 BUILD_FAILED.json）\n' "$package_dir"
