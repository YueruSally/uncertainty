"""Isolated output/scheduling utilities for the two authorized phase-two studies."""
from pathlib import Path
from datetime import datetime, timezone
import copy, csv, hashlib, importlib.util, json, os, signal, subprocess, sys, time

HERE=Path(__file__).resolve().parent; EXP=HERE.parent; DIAG=EXP/'transformer_ppo_runs/diagnostics'
SL='ICM_SHARED_SUPERVISED'; CONFIGS=('S2','S0','S7'); SEEDS=[993001,993002,993003]
CV_SETTINGS=[('baseline',None,None)]+[(c+'_'+s,c,v) for c,lo,hi in
    [('road',.05,.25),('rail',.05,.20),('water',.10,.30),('border',.30,.70)] for s,v in [('low',lo),('high',hi)]]
def require(x,msg):
    if not x:raise ValueError(msg)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def canonical(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.writing')
    tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def freeze(p,x):
    if Path(p).exists():require(read(p)==json.loads(json.dumps(x)), 'Frozen output differs: '+str(p))
    else:write(p,x)
def verify(files):
    for p,h in files.items():require(digest(p)==h,'Pinned file changed: '+p)
def csv_write(p,rows):
    rows=list(rows);require(bool(rows),'Empty output '+str(p));Path(p).parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with Path(p).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def stamp():return datetime.now(timezone.utc).isoformat()
def status(root,stage,**kw):
    x=dict(stage=stage,completed=False,pid=os.getpid(),updated_utc=stamp());x.update(kw);write(root/'STATUS.json',x)
    print('[SENSITIVITY-PHASE2]',json.dumps(x,ensure_ascii=False),flush=True)
def code_files(parent):
    p=read(parent/'PLAN.json');verify(p['code_files'])
    files=dict(p['code_files'])
    release_code=EXP.parent
    for f in release_code.rglob('*.py'):
        files[str(f)]=digest(f)
    files[str(HERE/'SOURCE_VERSION.json')]=digest(HERE/'SOURCE_VERSION.json')
    for f in HERE.glob('*.py'):files[str(f)]=digest(f)
    for f in (parent/'PLAN.json',parent/'shared_model/BUNDLE.json',parent/'SL_SELECTION.json',parent/'EVALUATION_TASKS.json',parent/'oos/COMPLETE.json',parent/'COLLECTION_SUMMARY.json'):
        files[str(f)]=digest(f)
    b=read(parent/'shared_model/BUNDLE.json')
    require(digest(parent/'shared_model/BUNDLE.json')==read(parent/'SL_SELECTION.json')['shared_bundle_sha256'],'Selected model changed')
    require(b['settings']['confidence']==.8 and b['settings']['training_seeds']==[991001],'Not P80 single member')
    require(read(parent/'oos/COMPLETE.json')['completed'],'Main reevaluation incomplete')
    for n,h in b['checkpoint_sha256'].items():files[str(parent/'shared_model'/n)]=h
    verify(files);return p,b,files
def checked_plan(root):
    p=read(root/'PLAN.json');require(canonical({k:v for k,v in p.items() if k!='sha256'})==p['sha256'],'Plan digest differs')
    verify(p['files']);return p
def seal(folder,task,seconds):
    files={str(p):digest(p) for p in folder.rglob('*') if p.is_file() and p.name!='TASK_COMPLETE.json'}
    freeze(folder/'TASK_COMPLETE.json',dict(completed=True,task=canonical(task),worker_seconds=seconds,files=files,finished_utc=stamp()))
def completed(t):
    f=Path(t['folder'])/'TASK_COMPLETE.json'
    if not f.exists():return False
    r=read(f);require(r['task']==canonical(t),'Completed task identity differs');verify(r['files']);return True
def schedule(root,tasks,workers,stage):
    from collections import deque
    pending=deque(t for t in tasks if not completed(t));done=len(tasks)-len(pending);running=[];started=time.monotonic();last=0.;observed=[]
    try:
        while pending or running:
            while pending and len(running)<workers:
                t=pending.popleft();folder=Path(t['folder']);require(root==folder or root in folder.parents,'Task output outside study')
                if folder.exists():folder.rename(folder.with_name(folder.name+'.incomplete-'+str(time.time_ns())))
                folder.mkdir(parents=True);tp=root/'tasks'/(canonical(t)+'.json');freeze(tp,t)
                lp=root/'logs'/(stage.replace('/','_')+'_'+canonical(t)+'_'+str(time.time_ns())+'.log');lp.parent.mkdir(exist_ok=True)
                f=lp.open('w');proc=subprocess.Popen([sys.executable,'-B','-u',str(HERE/'phase2_worker.py'),'--task',str(tp)],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
                running.append(dict(proc=proc,f=f,log=str(lp),task=t,start=time.monotonic()))
            for x in list(running):
                code=x['proc'].poll()
                if code is None:continue
                x['f'].close();running.remove(x)
                require(code==0 and completed(x['task']),'Worker stopped: '+x['log'])
                done+=1;observed.append(time.monotonic()-x['start'])
            now=time.monotonic()
            if now-last>15 or not (pending or running):
                avg=sum(observed)/len(observed) if observed else None
                remaining=(len(pending)*avg+sum(max(0,avg-(now-x['start'])) for x in running))/workers/3600 if avg else None
                status(root,stage,done=done,total=len(tasks),workers=workers,estimated_remaining_stage_hours=remaining,
                    estimate_scope='Current stage only; excludes later training/search/reevaluation/reporting',
                    running=[dict(pid=x['proc'].pid,instance=x['task'].get('instance'),log=x['log'],seconds=round(now-x['start'],1)) for x in running]);last=now
            if running:time.sleep(1)
    finally:
        for x in running:
            if x['proc'].poll() is None:
                os.killpg(x['proc'].pid,signal.SIGTERM)
                try:x['proc'].wait(timeout=15)
                except subprocess.TimeoutExpired:os.killpg(x['proc'].pid,signal.SIGKILL);x['proc'].wait()
            x['f'].close()
        with (root/'STAGE_TIMES.jsonl').open('a') as f:f.write(json.dumps(dict(stage=stage,active_driver_seconds=time.monotonic()-started,finished_utc=stamp()))+'\n')
def vector_name(a):return 'a'+('_'.join(str(round(x*100)) for x in a))
def own_selection(np,front,inv):
    z=np.asarray([inv.vector(r) for r in front]);require(len(z)>0 and np.isfinite(z).all(),'Invalid front')
    ids=[inv.exact_id(r) for r in front];d=np.linalg.norm((z-z.min(0))/np.where(z.max(0)>z.min(0),z.max(0)-z.min(0),1.),axis=1)
    return dict(minimum_cost=min(range(len(z)),key=lambda i:(z[i,0],z[i,2],z[i,1],ids[i])),
        compromise=min(range(len(z)),key=lambda i:(d[i],z[i,0],z[i,2],z[i,1],ids[i])))
