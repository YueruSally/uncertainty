#!/usr/bin/env python3
import argparse
import fcntl
import os
import signal
import subprocess
import sys
import time
from collections import deque
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from addon import *


def schedule(root,plan,workers):
    tasks=plan['tasks'];pending=deque(t for t in tasks if not completed(t))
    done=len(tasks)-len(pending);running=[];durations=[];start=time.monotonic();last=0
    try:
        while pending or running:
            while pending and len(running)<workers:
                t=pending.popleft();folder=Path(t['folder'])
                require(root in folder.parents,'Task outside new output directory')
                if folder.exists():folder.rename(folder.with_name(folder.name+'.incomplete-'+str(time.time_ns())))
                folder.mkdir(parents=True)
                tp=root/'tasks'/(canonical(t)+'.json');freeze(tp,t)
                lp=root/'logs'/(t['instance']+f"_{t['seed']}_{time.time_ns()}.log")
                lp.parent.mkdir(exist_ok=True);stream=lp.open('x')
                proc=subprocess.Popen([sys.executable,'-B','-u',str(HERE/'entry.py'),'--out',str(root),
                    '--worker',str(tp)],stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
                running.append(dict(proc=proc,stream=stream,log=str(lp),task=t,start=time.monotonic()))
            for x in list(running):
                code=x['proc'].poll()
                if code is None:continue
                x['stream'].close();running.remove(x)
                require(code==0 and completed(x['task']),'Search failed; inspect '+x['log'])
                done+=1;durations.append(time.monotonic()-x['start'])
            now=time.monotonic()
            if now-last>=20 or not(pending or running):
                avg=sum(durations)/len(durations) if durations else None
                eta=((len(pending)*avg+sum(max(0,avg-(now-x['start'])) for x in running))/workers/3600
                     if avg is not None else None)
                status(root,'standard_searches_36',done=done,total=36,workers=workers,
                    elapsed_seconds=round(now-start,1),estimated_remaining_stage_hours=eta,
                    estimate_scope='Searches only; reevaluation/reporting follow',
                    running=[dict(pid=x['proc'].pid,instance=x['task']['instance'],seed=x['task']['seed'],
                                  seconds=round(now-x['start']),log=x['log']) for x in running])
                last=now
            if running:time.sleep(1)
    finally:
        for x in running:
            p=x['proc']
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGTERM)
                try:p.wait(timeout=10)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
            x['stream'].close()
    require(all(completed(t) for t in tasks),'Incomplete searches')
    freeze(root/'SEARCH_COMPLETE.json',dict(completed=True,new_searches=36,reused_searches=72,
                                          training_updates=0,plan_sha256=plan['sha256']))


def main(a):
    root=a.out.resolve()
    parent=Path(read(root/'PLAN.json')['parent_root']).resolve() if a.worker else a.parent.resolve()
    require(root!=parent and root not in parent.parents and parent not in root.parents,
            'Output must be separate from the source experiment')
    # Reject an unrelated old directory BEFORE writing STATUS or acquiring a log.
    if (root/'PLAN.json').exists():
        require(read(root/'PLAN.json').get('experiment_protocol')==PROTOCOL,'Output belongs to another experiment')
    elif (root/'SOURCE_IDENTITY.json').exists():
        require(read(root/'SOURCE_IDENTITY.json')==dict(protocol=PROTOCOL,parent=str(parent)),
                'Output preparation belongs to another experiment')
    elif root.exists():
        require(all(p.name in ('.lock','logs') for p in root.iterdir()),'Use a new output directory')
    root.mkdir(parents=True,exist_ok=True)
    if a.worker:
        search=load('network_standard_worker',HERE/'worker.py').search
        search(root,plan_for(root),read(a.worker));return
    with (root/'.lock').open('a+') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError('This output already has a running driver; do not launch again')
        a.owns_lock=True
        freeze(root/'SOURCE_IDENTITY.json',dict(protocol=PROTOCOL,parent=str(parent)))
        if os.getpriority(os.PRIO_PROCESS,0)<10:os.nice(10-os.getpriority(os.PRIO_PROCESS,0))
        write(root/'LAUNCH.json',dict(pid=os.getpid(),workers=a.workers))
        status(root,'preflight',new_searches=0)
        p=prepare(root,parent)
        if a.prepare_only:return
        if (root/'COMPLETE.json').exists():
            loc=read(root/'RESULT_LOCATION.json');verify(loc['files'])
            status(root,'complete',completed=True,done=36,total=36,results=loc['directory']);return
        schedule(root,p,a.workers)
        status(root,'starting_standard_final_front_reevaluation',done=36,total=36)
        proc=subprocess.run([sys.executable,'-B','-u',str(HERE/'oos.py'),'--out',str(root)],stdin=subprocess.DEVNULL)
        require(proc.returncode==0,'Reevaluation/report stopped; inspect driver log')
        plan_for(root,True)
        loc=read(root/'RESULT_LOCATION.json');verify(loc['files'])
        freeze(root/'COMPLETE.json',dict(completed=True,alpha=.8,new_searches=36,reused_searches=72,
            total_searches=108,final_hv_records=324,training_updates=0,plan_sha256=p['sha256'],results=loc['directory']))
        status(root,'complete',completed=True,done=36,total=36,results=loc['directory'])


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--parent',type=Path,default=DEFAULT_PARENT)
    ap.add_argument('--out',type=Path,default=DEFAULT_OUT)
    ap.add_argument('--workers',type=int,choices=(1,2),default=1)
    ap.add_argument('--worker',type=Path)
    ap.add_argument('--prepare-only',action='store_true')
    args=ap.parse_args();args.owns_lock=False
    def interrupted(*_):raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM,interrupted)
    try:main(args)
    except (Exception,KeyboardInterrupt) as exc:
        if not args.worker and args.owns_lock:status(args.out,'stopped',error=type(exc).__name__+': '+str(exc))
        raise
