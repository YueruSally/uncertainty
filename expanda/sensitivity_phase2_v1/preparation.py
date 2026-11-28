"""Immutable source checks and explicitly separate new output plans."""
from phase2_common import *
from itertools import product
from collections import Counter

def pin(p,files):
    p=Path(p).resolve();files[str(p)]=digest(p);return p

def uncertainty_parameters(u):
    # episode.py stores realised sample summaries alongside the actual sampler
    # configuration. These summaries depend on each instance's optimisation seed.
    # Remove only this known diagnostic field; all other keys remain checked.
    result=copy.deepcopy(u);result.pop('sampling_diagnostics',None)
    return result

def require_same_profile(actual,expected,label):
    differences={k:dict(expected=expected.get(k),actual=actual.get(k))
        for k in sorted(set(actual)|set(expected)) if k not in actual or k not in expected or actual[k]!=expected[k]}
    require(not differences,label+': '+json.dumps(differences,ensure_ascii=False,sort_keys=True))

def checked_cv_profile(u,baseline,component,value,label):
    actual=uncertainty_parameters(u);expected=uncertainty_parameters(baseline)
    if component=='border':expected['border_delay_cv']={m:value for m in ('road','rail','water')}
    elif component:expected['mode_time_cv'][component]=value
    require_same_profile(actual,expected,label)
    return actual

def source_front(task,parent,files,inv):
    folder=Path(task['folder']);record=read(folder/'RUN_COMPLETE.json');cfg=read(folder/'configuration.json')
    require(record['completed'] and record['alpha']==.8 and record['real_objective_evaluation_count'] in (4999,5000),'Incomplete P80 source')
    require((record['instance'],record['arm'],record['seed'])==(task['instance'],task['arm'],task['seed']),'Source run identity differs')
    require(cfg['alpha']==.8 and cfg['training_size']==100 and cfg['seeds']['training']==task['entry']['ccp100_seed'],'Source sampler differs')
    marker=read(folder/'JOB_COMPLETE.json');require(marker['task_sha256']==canonical(task),'Source task signature differs');verify(marker['files']);files.update(marker['files'])
    pin(folder/'JOB_COMPLETE.json',files)
    front=read(folder/'final_feasible_nondominated.json');require(bool(front),'Empty source front')
    for r in front:inv.validate_decision(r,task['entry'])
    if task['arm']==SL:require(record['model_bundle_sha256']==digest(parent/'shared_model/BUNDLE.json'),'Source is not selected frozen SL')
    return dict(instance=task['instance'],configuration=task['entry']['configuration'],seed=task['seed'],method=task['arm'],
        front_path=str(folder/'final_feasible_nondominated.json'),run_path=str(folder/'RUN_COMPLETE.json'),config_path=str(folder/'configuration.json'))

def prepare(root,study,parent,stage1=None,audit=None):
    if (root/'PLAN.json').exists():
        p=checked_plan(root);require(p['study']==study and p['parent']==str(parent),'Resume identity changed');return p
    require(not [p for p in root.iterdir() if p.name not in ('.lock','STUDY_IDENTITY.json','STATUS.json','logs')],'New output contains unplanned files')
    p,b,files=code_files(parent);worker_files=dict(files)
    sys.path.insert(0,str(EXP/'final_front_oos_hv_v1'));inv=load('phase2_inventory',EXP/'final_front_oos_hv_v1/inventory.py')
    require(p['protocol']['training_seeds']==[991001] and p['protocol']['epochs']==30 and p['protocol']['checkpoint_epochs']==[10,20,30],'P80 training protocol differs')
    require((p['settings']['population'],p['settings']['budget'],p['settings']['scenario_count'])==(250,5000,100),'Search protocol differs')
    gates={c:{k:b['selected']['gates'][c][k] for k in ('lambda','threshold_scaled','disabled')} for c in 'ICM'}
    require(gates=={'I':{'lambda':0.,'threshold_scaled':.02,'disabled':False},'C':{'lambda':0.,'threshold_scaled':.02,'disabled':False},'M':{'lambda':0.,'threshold_scaled':0.,'disabled':True}},'P80 final gates differ from confirmed audit')
    cfgs=['S0'] if study=='cv' else list(CONFIGS)
    entries=[e for e in p['tables']['Table5'] if e['configuration'] in cfgs]
    require(Counter(e['configuration'] for e in entries)=={c:2 for c in cfgs},'Expected two evaluation instances per configuration')
    sizes={'S2':10,'S0':20,'S7':30}
    for e in entries:
        require(len(e['batches'])==sizes[e['configuration']] and e['deadline_window_alpha']==1.,'Not normal-window selected configuration')
    tasks=read(parent/'EVALUATION_TASKS.json')['tasks'];methods=['BASE',SL] if study=='cv' else [SL]
    selected=[t for t in tasks if t.get('table')=='Table5' and t['instance'] in {e['instance_id'] for e in entries} and t['arm'] in methods]
    require(len(selected)==len(entries)*3*len(methods) and {t['seed'] for t in selected}==set(SEEDS),'Incomplete source panel')
    require({(t['instance'],t['seed'],t['arm']) for t in selected}=={(e['instance_id'],s,m) for e in entries for s in SEEDS for m in methods},'Missing/duplicate source run')
    sources=[source_front(t,parent,files,inv) for t in selected]
    scenario_sources={};profiles={};profile_checks=[]
    if study=='cv':
        require(stage1 and read(stage1/'COMPLETE.json')['completed'],'CV stage one incomplete')
        verify(read(stage1/'COMPLETE.json')['files'])
        first=read(pin(stage1/'PLAN.json',files));require(first['parent']==str(parent) and first['alpha']==.8,'Different CV baseline')
        verify(first['files']);files.update(first['files']);pin(stage1/'COMPLETE.json',files)
        require(first['settings']==[list(x) for x in CV_SETTINGS],'CV perturbation grid differs')
        for e in entries:
            n=e['instance_id'];packet=read(pin(stage1/'instances'/n/'INPUTS.json',files))
            require(packet['instance']==e,'CV instance changed')
            baseline=uncertainty_parameters(packet['source_config']['uncertainty'])
            profiles.setdefault('baseline',baseline)
            require_same_profile(baseline,profiles['baseline'],'Baseline uncertainty differs across instances: '+n)
            scenario_sources[n]={}
            normal_hash=None
            for tag,component,value in CV_SETTINGS:
                base=stage1/'instances'/n/'scenarios'/tag
                for ext in ('.json','.npz'):pin(base.with_suffix(ext),files)
                meta=read(base.with_suffix('.json'));require(meta['size']==5000 and meta['seed']!=e['ccp100_seed'],'CV OOS scenarios not independent')
                scenario_sources[n][tag]=str(base)
                proof_path=pin(base.with_name(tag+'_CRN.json'),files);proof=read(proof_path)
                if normal_hash is None:normal_hash=proof['standard_normal_sha256']
                require(normal_hash==proof['standard_normal_sha256'],'CV common normal draws differ')
                parameters=checked_cv_profile(proof['uncertainty'],baseline,component,value,'Incorrect CV perturbation: '+n+'/'+tag)
                profiles.setdefault(tag,parameters)
                require_same_profile(parameters,profiles[tag],'Different perturbation parameters across instances: '+n+'/'+tag)
                profile_checks.append(dict(instance=n,setting=tag,source=str(proof_path),parameters_sha256=canonical(parameters),
                    excluded_from_parameter_comparison=['sampling_diagnostics'],
                    source_diagnostics_sha256=canonical(proof['uncertainty'].get('sampling_diagnostics'))))
        variants=[dict(tag=t,confidence_vector=[.8]*3,uncertainty=profiles[t]) for t,_,_ in CV_SETTINGS]
    else:
        require(audit and read(audit/'COMPLETE.json')['completed'],'Confidence stage one incomplete')
        require(read(audit/'COMPLETE.json')['ready_for_stage2_implementation'],'Stage-one code audit did not pass')
        pin(audit/'COMPLETE.json',files);pin(audit/'STAGE2_PLAN.json',files)
        evidence=read(pin(audit/'PROVENANCE.json',files));verify(evidence['files']);files.update(evidence['files'])
        for e in entries:
            n=e['instance_id'];base=parent/'oos/instances/Table5'/n/'scenarios/fresh_5000'
            packet=read(pin(base.parent.parent/'INPUTS.json',files));require(packet['instance']==e,'Main OOS instance differs')
            for ext in ('.json','.npz'):pin(base.with_suffix(ext),files)
            m=read(base.with_suffix('.json'));require(m['size']==5000 and m['seed']!=e['ccp100_seed'],'Main OOS scenarios invalid')
            scenario_sources[n]={'all_combinations':str(base)}
        order=[(.8,)*3,(.5,)*3,(1.,)*3]+[x for x in product((.5,.8,1.),repeat=3) if len(set(x))>1]
        variants=[dict(tag=vector_name(x),confidence_vector=list(x),uncertainty=None) for x in order]
    version=subprocess.check_output(['git','rev-parse','HEAD'],cwd=EXP,text=True).strip()
    plan=dict(study=study,protocol_name='sensitivity-phase2-v1',commit=version,parent=str(parent),parent_commit=p['commit'],
        authorized_main_method=SL,fixed_gates=gates,entries=entries,sources=sources,scenario_sources=scenario_sources,
        variants=variants,files=files,worker_files=worker_files,profile_checks=profile_checks,settings=p['settings'],training_protocol=p['protocol'],training_entries=p['training_entries'],
        parent_source_runs=p['source_runs'],baseline_model=str(parent/'shared_model'),
        new_formal_searches=96 if study=='cv' else 468,new_collection_full_searches=0 if study=='cv' else 1872,
        new_initialization_only_jobs=0 if study=='cv' else 1872,new_shared_training_runs=0 if study=='cv' else 26,
        baseline_searches_reused=len(sources),evaluation_scenarios=5000,search_seeds=SEEDS,
        raw_objectives_and_arrivals_saved=study=='confidence',bootstrap_repetitions=50000,
        old_files_readonly=True,stage2_authorized=True,stage1=str(stage1) if stage1 else None,audit=str(audit) if audit else None)
    plan['sha256']=canonical(plan);verify(files)
    freeze(root/'PLAN.json',plan)
    for e in entries:freeze(root/'instances'/(e['instance_id']+'.json'),e)
    print('[PREFLIGHT]',study,'PASS',len(sources),'baseline runs;',plan['new_formal_searches'],'new formal searches',flush=True)
    return plan

def unit_plan(root,p,v):
    u=root/'variants'/v['tag'];u.mkdir(parents=True,exist_ok=True)
    if (u/'PLAN.json').exists():return u,checked_plan(u)
    sup=copy.deepcopy(p['training_protocol']);settings=copy.deepcopy(p['settings'])
    for s in (sup,settings):s.update(confidence=v['confidence_vector'][0],confidence_vector=v['confidence_vector'])
    q=dict(protocol=sup,settings=settings,confidence_vector=v['confidence_vector'],uncertainty=v['uncertainty'],
        fixed_gates=p['fixed_gates'],files=p['worker_files'],training_entries=p['training_entries'],
        tables={'Table5':p['entries']},seeds={'Table5':SEEDS},commit=p['commit'],
        source_runs=p['parent_source_runs'] if p['study']=='confidence' else [],parent_plan_sha256=p['sha256'])
    q['sha256']=canonical(q);freeze(u/'PLAN.json',q)
    for e in p['entries']+p['training_entries']:freeze(u/'instances'/(e['instance_id']+'.json'),e)
    freeze(u/'instances/catalog.json',{'instances':p['training_entries']})
    return u,q

def task(u,kind,e,seed,arm,folder,**extra):
    return dict(root=str(u),kind=kind,instance=e['instance_id'],entry=e,seed=seed,arm=arm,folder=str(folder),**extra)
