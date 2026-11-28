"""New network-size panel; unique module name protects frozen engine imports."""
from pathlib import Path
import sys
import os
import time
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP/'alpha08_main_v1'))
import common08 as c
from common08 import read, write, freeze, require, digest, canonical, verify, load

DIAG = EXP/'transformer_ppo_runs/diagnostics'
CONFIGS = (('S0',20), ('S7',30), ('S10',50))
SEEDS = [993001,993002,993003]
SHARED = c.SHARED
METHODS = ('BASE',SHARED)
SIZES = (100,1000,5000)
PROTOCOL = 'network-scale-p80-s0-s7-s10-v1'


def status(root, stage, **extra):
    value = dict(protocol=PROTOCOL, alpha=.8, completed=False, stage=stage,
                 pid=os.getpid(), updated_utc=datetime.now(timezone.utc).isoformat(),
                 training_updates=0, planned_searches=72)
    value.update(extra)
    write(root/'STATUS.json',value)
    print('[NETWORK-P80]',value,flush=True)


def csv_frozen(path, rows):
    import csv
    import io
    require(bool(rows), 'Empty table: '+str(path))
    stream=io.StringIO(newline='')
    writer=csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader();writer.writerows(rows)
    text=stream.getvalue()
    if Path(path).exists():
        with Path(path).open(encoding='utf-8-sig',newline='') as f:
            require(f.read()==text,'Saved table changed: '+str(path))
    else:
        Path(path).parent.mkdir(parents=True,exist_ok=True)
        with Path(path).open('x',encoding='utf-8-sig',newline='') as f:f.write(text)


def plan_for(root):
    p=c.plan_for(root)
    require(p['experiment_protocol']==PROTOCOL,'Wrong network experiment')
    verify(p['source_files']);verify(p['input_files'])
    return p


def oos_modules():
    sys.path.insert(0,str(EXP/'final_front_oos_hv_v1'))
    import full
    import inventory
    return full,inventory
