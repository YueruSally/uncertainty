"""Add the frozen standard NSGA-II comparator to the completed network panel."""
from pathlib import Path
import sys
import os
import subprocess
from collections import Counter
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP/'network_scale_p80_v1'))
import network_common as nc
from network_common import read, write, freeze, require, verify, digest, canonical, load
from network_common import CONFIGS, SEEDS, SHARED, SIZES, csv_frozen, oos_modules
from common08 import completed, seal_job
sys.path.insert(0, str(EXP/'standard_nsga2_alpha08_v1'))
from addon_common import PROTOCOL as KERNEL_PROTOCOL, METHOD

PROTOCOL = 'standard-nsga2-network-scale-p80-v1'
DEFAULT_PARENT = nc.DIAG/'ccp_alpha08_network_scale_s0_s7_s10_v1'
DEFAULT_OUT = nc.DIAG/'ccp_standard_nsga2_network_scale_p80_v1'
METHODS = (METHOD, 'BASE', SHARED)
TAGS = ('optimization_100', 'fresh_100', 'fresh_1000', 'fresh_5000')
WTL_TOL = .01  # Absolute difference in reported HV, after division by 1.331.


def status(root, stage, **kw):
    value = dict(protocol=PROTOCOL, alpha=.8, completed=False, stage=stage,
                 pid=os.getpid(), updated_utc=datetime.now(timezone.utc).isoformat(),
                 planned_new_searches=36, reused_searches=72, training_updates=0)
    value.update(kw)
    write(root/'STATUS.json', value)
    print('[NETWORK-STANDARD-P80]', value, flush=True)


def plan_for(root, all_sources=False):
    p = read(root/'PLAN.json')
    require(p['sha256'] == canonical({k:v for k,v in p.items() if k!='sha256'}), 'Plan changed')
    require(p['experiment_protocol']==PROTOCOL and p['protocol']==KERNEL_PROTOCOL, 'Wrong protocol')
    verify(p['code_files']); verify(p['input_files'])
    if all_sources: verify(p['source_files'])
    return p


def prepare(root, parent_root):
    require(root!=parent_root and root not in parent_root.parents and parent_root not in root.parents,
            'Output must be separate from the completed network experiment')
    if (root/'PLAN.json').exists():
        p=plan_for(root, True)
        require(p['parent_root']==str(parent_root), 'Resume parent differs')
        return p
    parent=nc.plan_for(parent_root)
    for path in (parent_root/'COMPLETE.json', parent_root/'oos/COMPLETE.json'):
        q=read(path)
        require(q.get('completed') is True and q['alpha']==.8 and q['plan_sha256']==parent['sha256'],
                'Source network experiment not completed: '+str(path))
    require((parent['settings']['population'],parent['settings']['budget'],parent['settings']['scenario_count'],
             parent['settings']['confidence'])==(250,5000,100,.8), 'Source search settings differ')
    require(parent['seeds']['Table7']==SEEDS, 'Source search seeds differ')
    entries=parent['tables']['Table7']
    require(Counter((e['configuration'],e['network']) for e in entries)==
            {(cfg,net):2 for cfg,k in CONFIGS for net in ('small','large')}, 'Wrong network panel')
    require(all(e['K']==dict(CONFIGS)[e['configuration']] and e['deadline_window_alpha']==1. for e in entries),
            'Expected 20/30/50 batches and window 1.0')
    old_tasks=read(parent_root/'TASKS.json')
    require(len(old_tasks)==72 and all(completed(t) for t in old_tasks), 'Incomplete original 72 searches')
    require(Counter((t['instance'],t['arm'],t['seed']) for t in old_tasks)==
            {(e['instance_id'],arm,s):1 for e in entries for arm in ('BASE',SHARED) for s in SEEDS},
            'Original method/instance/seed panel differs')
    manifest=read(parent_root/'oos/PLAN.json')
    require(manifest['sha256']==canonical({k:v for k,v in manifest.items() if k!='sha256'}) and
            manifest['plan_sha256']==parent['sha256'] and manifest['alpha']==.8 and
            manifest['independent'] is True and manifest['nested'] is False, 'Source OOS manifest differs')
    verify(manifest['files'])
    location=read(parent_root/'RESULT_LOCATION.json'); verify(location['files'])
    report=read(Path(location['directory'])/'REPORT.json')
    require(report['completed'] and report['runs']==72 and report['hv_records']==216, 'Source report incomplete')
    sources=dict(manifest['files']); sources.update(location['files'])
    for rel in ('PLAN.json','TASKS.json','COMPLETE.json','RESULT_LOCATION.json','oos/PLAN.json','oos/COMPLETE.json'):
        f=parent_root/rel; sources[str(f)]=digest(f)
    full,inv=oos_modules()
    groups=manifest['groups']
    require(len(groups)==12 and {g['instance'] for g in groups}=={e['instance_id'] for e in entries},
            'Source OOS instances differ')
    expected={}
    for j,g in enumerate(groups):
        status(root,'checking_saved_inputs',done=j,total=12,new_searches=0)
        folder=Path(g['folder']); packet=read(folder/'INPUTS.json')
        require(packet['sha256']==g['inputs_sha256']==canonical({k:v for k,v in packet.items() if k!='sha256'}),
                'Source packet changed')
        entry=next(e for e in entries if e['instance_id']==g['instance'])
        require(packet['instance']==entry and read(folder/'instance.json')==entry, 'Source instance changed')
        require(g['report_bounds_unit']==entry['network']+'/'+entry['configuration'], 'Source bounds scope differs')
        for tag in TAGS:
            full.load_pack(folder,packet,tag)  # Checks every saved chunk and scenario hash.
            require(read(folder/'evaluations'/tag/'COMPLETE.json')['alpha']==.8, 'Source pack not P80')
        require(len(packet['source_runs'])==6 and len({r['scenario_digest'] for r in packet['source_runs']})==1,
                'Source methods used different optimization scenarios')
        expected[g['instance']]=dict(scenario_digest=packet['source_runs'][0]['scenario_digest'],
                                    uncertainty=packet['source_config']['uncertainty'])
        for row in packet['decisions']: inv.validate_decision(row,entry)
        for f in folder.rglob('*'):
            if f.is_file() and f.suffix in ('.json','.npz'): sources[str(f)]=digest(f)
    tasks=[]
    for e in entries:
        freeze(root/'instances'/(e['instance_id']+'.json'),e)
        for seed in SEEDS:
            tasks.append(dict(instance=e['instance_id'],entry=e,seed=seed,arm=METHOD,table='Table7',
                              folder=str(root/'searches'/e['instance_id']/f'seed_{seed}')))
    code=dict(parent['code_files'])
    for folder in (HERE,EXP/'standard_nsga2_alpha08_v1',EXP/'final_front_oos_hv_v1'):
        for f in folder.iterdir():
            if f.is_file() and f.suffix in ('.py','.sh','.md'):code[str(f)]=digest(f)
    inputs=dict(parent['input_files']); inputs.update(parent['source_files'])
    for f in (root/'instances').glob('*.json'):inputs[str(f)]=digest(f)
    inputs[str(parent_root/'PLAN.json')]=digest(parent_root/'PLAN.json')
    p=dict(experiment_protocol=PROTOCOL,protocol=KERNEL_PROTOCOL,alpha=.8,
           commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=EXP,text=True).strip(),
           parent_root=str(parent_root),parent_commit=parent['commit'],parent_plan_sha256=parent['sha256'],
           settings=parent['settings'],network_profile=parent['network_profile'],tasks=tasks,
           expected_optimization=expected,old_results=location['directory'],source_files=sources,
           code_files=code,input_files=inputs,new_searches=36,reused_searches=72,training_updates=0,
           evaluation_scenarios=list(SIZES),quantile_ranks=[80,800,4000],
           normalisation_scope='network x configuration; 3 methods x 2 instances x 3 seeds x 3 fresh groups',
           reference=[1.1]*3,hv_divisor=1.331,wtl_absolute_tolerance=WTL_TOL,
           bootstrap=dict(replicates=50000,unit='instances then paired seeds within each fixed configuration',seed=498800000))
    p['sha256']=canonical(p);freeze(root/'PLAN.json',p)
    status(root,'preflight_complete',new_searches=0,done=12,total=12)
    return p
