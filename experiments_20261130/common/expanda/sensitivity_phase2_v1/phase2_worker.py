#!/usr/bin/env python3
import os,sys
sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from phase2_common import *
import argparse

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--task',type=Path,required=True);a=ap.parse_args()
    t=read(a.task);start=time.monotonic();checked_plan(Path(t['root']))
    try:
        if t['kind']=='evaluate':
            from evaluation import evaluate_task
            evaluate_task(t)
        else:
            from adapter import run_task
            run_task(t)
        seal(Path(t['folder']),t,time.monotonic()-start)
    except Exception as exc:
        write(Path(t['folder'])/'STOP.json',dict(error=f'{type(exc).__name__}: {exc}',time=stamp()))
        raise
