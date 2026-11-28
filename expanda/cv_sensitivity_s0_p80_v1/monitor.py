#!/usr/bin/env python3
"""Read-only live monitor. Ctrl+C stops only this viewer."""
import argparse
import json
from pathlib import Path
import subprocess
import time
from datetime import datetime, timezone

p=argparse.ArgumentParser();p.add_argument('--once',action='store_true');a=p.parse_args()
root=Path(__file__).resolve().parents[1]/'transformer_ppo_runs/diagnostics/ccp_cv_s0_p80_stage1_v1'
try:
    while True:
        print('\n'+datetime.now(timezone.utc).isoformat(),flush=True)
        try:
            s=json.loads((root/'STATUS.json').read_text())
            print(json.dumps(s,ensure_ascii=False,indent=2),flush=True)
            if s.get('completed') or s.get('stage')=='stopped':break
            if s.get('pid'):subprocess.run(['ps','-p',str(s['pid']),'-o','pid,ppid,stat,etime,time,pcpu,pmem,args'])
        except (FileNotFoundError,json.JSONDecodeError):print('等待状态文件……',flush=True)
        if a.once:break
        time.sleep(10)
except KeyboardInterrupt:print('\n已退出监控，后台复评继续运行。')
