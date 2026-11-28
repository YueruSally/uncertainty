#!/usr/bin/env python3
"""Read-only live monitor; Ctrl+C never signals the experiment."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from datetime import datetime,timezone


def read(path):
    try:return json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError,ValueError):return {}


def snapshot(root):
    now=datetime.now(timezone.utc);s=read(root/'STATUS.json');launch=read(root/'LAUNCH.json')
    print('\n'+'='*88+'\nUTC: '+now.isoformat(timespec='seconds'),flush=True)
    print('目录:',root,'\n阶段:',s.get('stage','等待预检启动'),'| 完成:',s.get('completed',False))
    print('进度:',s.get('done','—'),'/',s.get('total','—'))
    print('配置/实例:',s.get('configuration',''),s.get('instance',''),s.get('network',''))
    if s.get('scenario_group'):print('复评:',s['scenario_group'],'| 当前方案:',s.get('plans_done'),'/',s.get('plans_total'))
    if s.get('updated_utc'):
        age=(now-datetime.fromisoformat(s['updated_utc'])).total_seconds()
        print('状态距今:',round(age,1),'秒')
    eta=s.get('estimated_remaining_stage_hours')
    if eta is not None:print('当前阶段剩余估计:',round(eta*60,1),'分钟（不等于整轮剩余）')
    if s.get('error'):print('错误:',s['error'])
    if s.get('results'):print('结果目录:',s['results'])
    if s.get('completed'):return True
    ids={int(x) for x in (launch.get('pid'),s.get('pid')) if x}
    try:
        raw=subprocess.check_output(['ps','-eo','pid,ppid,stat,etime,pcpu,pmem,args'],text=True)
        lines=raw.splitlines();entries=[]
        for line in lines[1:]:
            vals=line.strip().split(None,6)
            if len(vals)==7:entries.append((int(vals[0]),int(vals[1]),line))
        while True:
            extra={pid for pid,ppid,line in entries if ppid in ids}
            if extra<=ids:break
            ids|=extra
        print('\n'+lines[0])
        found=[line for pid,ppid,line in entries if pid in ids]
        print('\n'.join(found) if found else '未找到记录的进程；检查日志，勿重复启动。')
    except (OSError,subprocess.SubprocessError):print('进程信息不可读')
    logs=sorted((root/'logs').glob('driver_*.log'),key=lambda p:p.stat().st_mtime)
    if logs:
        print('\n最近主日志:',logs[-1])
        with logs[-1].open('rb') as f:
            f.seek(max(0,logs[-1].stat().st_size-4500));tail=f.read().decode('utf-8',errors='replace').splitlines()[-4:]
        for line in tail:print(line[:800])
    return False


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent.parent/'transformer_ppo_runs/diagnostics/ccp_alpha08_network_scale_s0_s7_s10_v1')
    parser.add_argument('--interval',type=float,default=10.)
    parser.add_argument('--once',action='store_true')
    args=parser.parse_args()
    try:
        while True:
            done=snapshot(args.out)
            if args.once or done:break
            time.sleep(max(1,args.interval))
    except KeyboardInterrupt:print('\n已退出监控；后台实验不受影响。')


if __name__=='__main__':main()
