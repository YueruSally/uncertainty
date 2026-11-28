#!/usr/bin/env python3
"""Isolated S0/S7/S10 P80 network panel. No changes to historical defaults."""
import os
import sys
sys.dont_write_bytecode=True
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
from network_common import *
import argparse
import fcntl
import signal
import subprocess


def tasks_for(root,plan):
    from experiment08 import model_job
    tasks=[]
    for e in plan['tables']['Table7']:
        for seed in SEEDS:
            for arm in METHODS:
                tasks.append(model_job(root,plan,e,seed,arm,root/'runs'/e['instance_id']/f'seed_{seed}'/arm,
                    root/'shared_model' if arm==SHARED else None,table='Table7',phase='evaluation',sample=False,record=False))
    require(len(tasks)==72 and len({(t['instance'],t['seed'],t['arm']) for t in tasks})==72,'Panel not 72 unique searches')
    freeze(root/'TASKS.json',tasks);return tasks


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=DIAG/'ccp_alpha08_network_scale_s0_s7_s10_v1')
    parser.add_argument('--parent',type=Path,default=DIAG/'ccp_alpha08_single_full_v1')
    parser.add_argument('--workers',type=int,choices=(1,2),default=2)
    parser.add_argument('--stage',choices=('prepare','search','oos'))
    parser.add_argument('--prepare-only',action='store_true')
    a=parser.parse_args();root=a.out.resolve();parent=a.parent.resolve()
    require(root.parent==DIAG.resolve() and root.name.startswith('ccp_alpha08_network_scale_'),
            'Use a distinct ccp_alpha08_network_scale_* diagnostics directory')
    require(parent!=root,'Parent and output must differ')
    root.mkdir(parents=True,exist_ok=True)
    try:os.nice(max(0,10-os.getpriority(os.PRIO_PROCESS,0)))
    except OSError:pass
    def interrupt(signum,frame):raise KeyboardInterrupt('Signal '+str(signum))
    signal.signal(signal.SIGINT,interrupt);signal.signal(signal.SIGTERM,interrupt)
    c.status=status
    if a.stage:
        if a.stage=='prepare':
            from network_inputs import prepare
            prepare(root,parent)
        elif a.stage=='search':
            plan=plan_for(root);tasks=tasks_for(root,plan)
            c.schedule(root,tasks,a.workers,'searches_72')
            require(all(c.completed(t) for t in tasks),'Incomplete searches')
            freeze(root/'SEARCH_COMPLETE.json',dict(completed=True,runs=72,alpha=.8,plan_sha256=plan['sha256'],
                files={str(Path(t['folder'])/'JOB_COMPLETE.json'):digest(Path(t['folder'])/'JOB_COMPLETE.json') for t in tasks}))
        else:
            plan=plan_for(root);verify(read(root/'SEARCH_COMPLETE.json')['files'])
            from network_oos import execute
            execute(root,plan,read(root/'TASKS.json'))
        return
    # Each stage has a fresh interpreter: frozen modules have legacy generic import names.
    with (root/'.pipeline.lock').open('a+') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('Already running for this output; no second pipeline started')
        proc=None;began=time.monotonic()
        try:
            if (root/'COMPLETE.json').exists():
                plan=plan_for(root);m=read(root/'COMPLETE.json');require(m['plan_sha256']==plan['sha256'],'Completed plan differs')
                verify(read(root/'RESULT_LOCATION.json')['files']);print('Already complete:',read(root/'RESULT_LOCATION.json')['directory']);return
            write(root/'LAUNCH.json',dict(pid=os.getpid(),parent=str(parent),output=str(root),workers=a.workers,
                started_utc=datetime.now(timezone.utc).isoformat(),commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=EXP,text=True).strip()))
            for stage in ('prepare','search','oos'):
                if stage=='search' and a.prepare_only:break
                status(root,stage,workers=a.workers)
                started=time.monotonic()
                proc=subprocess.Popen([sys.executable,'-B','-u',str(HERE/'entry.py'),'--out',str(root),
                    '--parent',str(parent),'--workers',str(a.workers),'--stage',stage],start_new_session=True)
                code=proc.wait();proc=None
                require(code==0,'Stage stopped: '+stage+'; read driver log. All old results are unchanged.')
                with (root/'STAGE_TIMES.jsonl').open('a',encoding='utf-8') as f:
                    import json
                    f.write(json.dumps(dict(stage=stage,seconds=time.monotonic()-started,
                        finished_utc=datetime.now(timezone.utc).isoformat()))+'\n')
            if a.prepare_only:return
            plan=plan_for(root);location=read(root/'RESULT_LOCATION.json');verify(location['files'])
            freeze(root/'COMPLETE.json',dict(completed=True,alpha=.8,searches=72,hv_records=216,
                plan_sha256=plan['sha256'],results=location['directory'],old_results_unchanged=True,training_updates=0))
            status(root,'complete',completed=True,done=72,total=72,results=location['directory'],
                   invocation_seconds=time.monotonic()-began,old_results_unchanged=True)
        except (Exception,KeyboardInterrupt) as exc:
            status(root,'stopped',error=type(exc).__name__+': '+str(exc));raise
        finally:
            if proc is not None and proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=25)
                except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()


if __name__=='__main__':main()
