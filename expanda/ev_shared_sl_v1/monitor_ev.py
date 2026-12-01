#!/usr/bin/env python3
from ev_common import *
import argparse
import subprocess
import time

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', type=Path, default=EXP / 'results/ev')
    ap.add_argument('--watch', action='store_true'); args = ap.parse_args()
    try:
        while True:
            print('\nUTC:', stamp(), flush=True)
            s = read(args.out / 'STATUS.json')
            print(json.dumps(s, ensure_ascii=False, indent=2), flush=True)
            if not s.get('completed'):
                pids = [s['pid']] + [r['pid'] for r in s.get('running', [])]
                subprocess.run(['ps', '-p', ','.join(map(str, pids)), '-o', 'pid,ppid,stat,etime,time,pcpu,pmem,args'])
                for r in s.get('running', []):
                    print('工作日志：', r['log'])
            if not args.watch:
                break
            time.sleep(10)
    except KeyboardInterrupt:
        print('已退出监控，后台实验继续。')
