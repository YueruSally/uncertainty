"""Process-local objective and uncertainty adapters; no old source files edited."""
from phase2_common import *
import inspect
from contextlib import contextmanager

@contextmanager
def settings_adapter(base,vector,uncertainty=None):
    import transformer_ppo.episode as ep
    vector=tuple(map(float,vector));require(len(vector)==3 and all(0<a<=1 for a in vector),'Invalid confidence vector')
    original=base.aggregate_scenario_objectives;sig=inspect.signature(original)
    resolver=ep.resolve_uncertainty_profile;seen=dict(ccp_calls=0,first_samples=None,vector=list(vector))
    def aggregate(*args,**kwargs):
        b=sig.bind(*args,**kwargs);b.apply_defaults();v=b.arguments
        if v['mode']=='ccp':
            for k,a in zip(('confidence_cost','confidence_emission','confidence_time'),vector):v[k]=a
            seen['ccp_calls']+=1
            if seen['first_samples'] is None:seen['first_samples']=[len(v[k]) for k in ('cost_s','emission_s','makespan_s')]
        return original(*b.args,**b.kwargs)
    def resolve(*args,**kwargs):
        u=resolver(*args,**kwargs)
        if uncertainty:
            for k in ('mode_time_cv','mode_time_max_factor','border_delay_cv','border_delay_max_factor','border_mean_source','border_include_customs'):
                u[k]=copy.deepcopy(uncertainty[k])
        return u
    base.aggregate_scenario_objectives=aggregate;ep.resolve_uncertainty_profile=resolve
    try:yield seen
    finally:base.aggregate_scenario_objectives=original;ep.resolve_uncertainty_profile=resolver

def fit_fixed_gates(root,plan,out):
    sys.path.insert(0,str(EXP/'joint_icm_multiscale_terminal_v1'));import bridge
    from data import load_dataset
    import training
    import collection
    collection.completed_dataset(root,plan['protocol'],plan['training_entries'],plan['sha256'])
    folders=[root/'collection'/e['instance_id']/arm for e in plan['training_entries'] for arm in ('COLLECT_I','COLLECT_CM')]
    rows,norm=load_dataset(folders,50000)
    require({c:{r:len(rows[c][r]) for r in ('training','validation')} for c in 'ICM'}==
        {'I':{'training':2592,'validation':864},'C':{'training':1296,'validation':432},'M':{'training':2592,'validation':864}},'Incomplete collected states')
    def choose(rows,pred,targets,scale,settings):
        return fixed_gate_choice(training,plan['fixed_gates'],rows,pred,targets,scale,settings)
    original=training.choose_gates;training.choose_gates=choose
    try:
        provenance={str(root/'PLAN.json'):digest(root/'PLAN.json')}
        for f in folders:
            for n in ('DATA.json','RUN_COMPLETE.json'):provenance[str(f/n)]=digest(f/n)
        bundle=training.fit(rows,norm,plan['protocol'],out,provenance,dict(full_budget_ready=True,trajectory_budget=50000,
            confidence_vector=plan['confidence_vector'],progress_denominator=50000,old_weights_used=False,fixed_gates=True))
    finally:training.choose_gates=original
    for c in 'ICM':
        for k,v in plan['fixed_gates'][c].items():require(bundle['selected']['gates'][c][k]==v,'Frozen gate changed')
    return bundle

def fixed_gate_choice(training,gates,rows,pred,targets,scale,settings):
    c=rows[0]['component'];g=copy.deepcopy(gates[c]);configs=settings['configurations']
    if g['disabled']:q=dict(mean_gain=0.,switch_fraction=0.,per_configuration={c:0. for c in configs})
    else:q=training.legacy_learning.validation_score(rows,pred,None,g['lambda'],g['threshold_scaled'],targets=targets/scale)
    return dict(q,**g,mean_raw_gain=q['mean_gain']*scale,per_configuration_raw_gain={k:v*scale for k,v in q['per_configuration'].items()})

def run_task(t):
    root=Path(t['root']);plan=read(root/'PLAN.json');verify(plan['files'])
    vector=plan['confidence_vector'];first=vector[0];folder=Path(t['folder'])
    sys.path.insert(0,str(EXP/'alpha08_main_v1'))
    c=load('common08',EXP/'alpha08_main_v1/common08.py');w=load('phase2_old_worker',EXP/'alpha08_main_v1/worker08.py')
    c.ALPHA=w.ALPHA=first
    if t['kind']=='fit':fit_fixed_gates(root,plan,folder);return
    p=w.runtime();p.torch.set_num_threads(1)
    with settings_adapter(p.base,vector,plan.get('uncertainty')) as proof:
        if t['kind']=='collection':
            sys.path.insert(0,str(EXP/'joint_icm_multiscale_v1'));from collection import work
            work(root,plan['protocol'],t['instance'],t['seed'],t['arm'],folder,plan['sha256'])
        else:w.search(root,plan,t)
    require(proof['ccp_calls']>0 and proof['first_samples']==[100]*3,'Vector aggregator not used on 100 samples')
    cfg=read(folder/'configuration.json');r=read(folder/'RUN_COMPLETE.json')
    require(cfg['training_size']==100 and cfg['seeds']['training']==t['entry']['ccp100_seed'],'Optimization sample mismatch')
    if plan.get('uncertainty'):
        for k,v in plan['uncertainty'].items():
            if k in ('mode_time_cv','mode_time_max_factor','border_delay_cv','border_delay_max_factor','border_mean_source','border_include_customs'):
                require(cfg['uncertainty'][k]==v,'Uncertainty override not applied: '+k)
    for x in (cfg,r):x.update(confidence_vector=vector,alpha=first if len(set(vector))==1 else None,objective_confidence_order=['cost','emission','makespan'])
    r['aggregator_audit']=proof
    write(folder/'configuration.json',cfg);write(folder/'RUN_COMPLETE.json',r)
    if (folder/'DATA.json').exists():
        d=read(folder/'DATA.json');d['confidence_vector']=vector;write(folder/'DATA.json',d)
        r['feedback_sha256']=digest(folder/'DATA.json');write(folder/'RUN_COMPLETE.json',r)
