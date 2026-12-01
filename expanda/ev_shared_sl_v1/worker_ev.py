#!/usr/bin/env python3
from ev_common import *
import argparse
import time

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--task', type=Path, required=True)
    args = ap.parse_args(); t = read(args.task); root = Path(t['root'])
    p = plan_for(root); out = Path(t['folder'])
    require(root in out.parents, 'Task outside EV directory')
    started = time.monotonic()
    try:
        if t['kind'] == 'evaluate':
            from ev_evaluation import evaluate
            evaluate(root, p, t)
        else:
            from ev_search import collect, fit, search
            {'collection': collect, 'fit': fit, 'search': search}[t['kind']](root, p, t)
        freeze(out / 'TASK_TIMING.json', dict(kind=t['kind'], worker_seconds=time.monotonic() - started,
                                             finished_utc=stamp(), commit=p['commit']))
        seal(out, t, time.monotonic() - started)
    except Exception as exc:
        write(out / 'STOP.json', dict(error=f'{type(exc).__name__}: {exc}', updated_utc=stamp()))
        raise
