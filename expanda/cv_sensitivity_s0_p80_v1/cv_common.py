"""Stage-one-only CV audit utilities; no search or training entry points."""
from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import json
import os
import subprocess
import sys

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
DIAG = EXP/'transformer_ppo_runs/diagnostics'
DATA = EXP/'formal_icm_s0_v1/assets/data/data_expanded.xlsx'
ENGINE = EXP/'formal_icm_s0_v1/src/baseline_uncertainty.py'
PROFILE = ENGINE.parent/'support/transformer_ppo/episode.py'
METHODS = ('BASE', 'ICM_SHARED_SUPERVISED')
SEEDS = (993001, 993002, 993003)
INSTANCES = ('joint-confirm-S0-001', 'joint-confirm-S0-002')
GROUPS = (
    ('travel_road','Road transport',.15,.05,.25),
    ('travel_rail','Rail transport',.10,.05,.20),
    ('travel_water','Sea transport',.20,.10,.30),
    ('border_road','Road border',.50,.30,.70),
    ('border_rail','Rail border',.50,.30,.70),
    ('border_water','Sea border',.50,.30,.70),
)
SETTINGS = [('baseline', None, None)] + [
    (component+'_'+side, component, value)
    for component,lo,hi in [('road',.05,.25),('rail',.05,.20),('water',.10,.30),('border',.30,.70)]
    for side,value in [('low',lo),('high',hi)]]

def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def require(ok,msg):
    if not ok: raise ValueError(msg)
def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def canonical(x): return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_name(p.name+'.writing')
    temp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    temp.replace(p)
def freeze(p,x):
    x=json.loads(json.dumps(x,allow_nan=False))
    if Path(p).exists():require(read(p)==x,'Frozen output differs: '+str(p))
    else:write(p,x)
def verify(files):
    for p,h in files.items():require(digest(p)==h,'Source changed: '+p)
def csv_write(p,rows):
    require(bool(rows),'Empty report: '+str(p))
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def status(root,stage,**kw):
    s=dict(completed=False,stage=stage,pid=os.getpid(),updated_utc=datetime.now(timezone.utc).isoformat(),
           alpha=.8,new_searches=0,training_updates=0)
    s.update(kw)
    write(root/'STATUS.json',s);print('[CV-S0-P80]',json.dumps(s,ensure_ascii=False),flush=True)
def commit():return subprocess.check_output(['git','rev-parse','HEAD'],cwd=EXP,text=True).strip()
def runtime():
    sys.path.insert(0,str(EXP/'final_front_oos_hv_v1'))
    import full, inventory, full_io
    np,ev,hv=full.load_runtime()
    return np,ev,full,inventory,full_io
def profile_check(u):
    require(u['mode_time_cv']==dict(road=.15,rail=.10,water=.20),'Unexpected transport CV')
    require(u['mode_time_max_factor']==dict(road=None,rail=None,water=None),'Unexpected transport caps')
    require(u['border_delay_cv']==dict(road=.5,rail=.5,water=.5) and u['border_delay_max_factor']==3.5,'Unexpected border CV/cap')
    require(u['border_mean_source']=='node_border' and u['border_include_customs'] is False,'Unexpected border means')

def network_audit(base,workbook,u):
    """Distinguish structural crossing arcs from positive-mean delay events."""
    profile_check(u)
    arcs=base.load_network_from_extended(str(workbook))[5]
    border=base.load_border_delay_map_from_workbook(workbook,include_customs=False)
    defs=base.load_border_event_definitions(base.DEFAULT_BORDER_EVENT_DATA_FILE)
    s=base.build_scenario_set(arcs,border,1,0,stochastic=False,border_event_definitions=defs,
        **{k:u[k] for k in ('mode_time_cv','mode_time_max_factor','border_delay_cv','border_delay_max_factor','border_mean_source')})
    rows=[]
    for a in arcs:
        if not (a.is_border_arc and base._regions_differ(a)):continue
        k=(a.from_node,a.to_node,a.mode);event=s.arc_border_event.get(k)
        rows.append(dict(from_node=k[0],to_node=k[1],mode=k[2],
            from_mean_hours=border.get((k[0],k[2]),0.),to_mean_hours=border.get((k[1],k[2]),0.),
            event_mean_hours=s.border_event_mean_h.get(event,0.),active_delay_event=event is not None,
            input_cv=u['border_delay_cv'][k[2]],cap_factor=u['border_delay_max_factor'],
            mean_source='Node_Border per-mode columns; sum of arc endpoints; customs excluded'))
    summary={m:dict(structural_crossing_arcs=sum(r['mode']==m for r in rows),
        positive_mean_nodes=sum(k[1]==m for k in border),
        active_delay_events=sum(k[2]==m for k in s.border_event_mean_h),
        event_means_hours=sorted({v for k,v in s.border_event_mean_h.items() if k[2]==m})) for m in ('road','rail','water')}
    return rows,summary
