"""Local numerical and real-interface checks; outputs confined to a temporary test root."""
import os,sys
sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from phase2_common import *
import argparse,itertools,tempfile

def numerical():
    import numpy as np
    from confidence_analysis import nondominated
    from evaluation import quantiles
    rng=np.random.default_rng(784)
    for n in (1,2,10,100,350):
        for _ in range(4):
            z=rng.integers(0,10,(n,3)).astype(float)
            expected=np.array([not any(np.all(a<=b) and np.any(a<b) for a in z) for b in z])
            assert np.array_equal(nondominated(z),expected)
    data=np.tile(np.arange(1,101),(3,1))
    for vector in itertools.product((.5,.8,1.),repeat=3):assert np.array_equal(quantiles(np,data,vector),np.asarray(vector)*100)
    from reporting import bootstrap
    for v in (-3.,0.,4.):assert bootstrap(np,np.full((2,3),v),4)==(v,v,v)
    from phase2 import validate_output
    with tempfile.TemporaryDirectory(prefix='phase2-output-guard-') as folder:
        base=Path(folder);parent=base/'old';parent.mkdir();(parent/'STATUS.json').write_text('preserve me')
        for output in (parent,parent/'inside',base):
            try:validate_output(output,'cv',parent)
            except ValueError:pass
            else:raise AssertionError('Allowed an overlapping output')
        assert (parent/'STATUS.json').read_text()=='preserve me'
        assert validate_output(base/'new','cv',parent)['study']=='cv'
    print('PASS: exact 3-D nondominance including ties; all 27 order-statistic triples; paired bootstrap constants')

def profile_comparisons():
    from preparation import uncertainty_parameters,checked_cv_profile,require_same_profile
    baseline=dict(default_scenario_count=200,scenario_count=100,name='transport_border_saa_v1',distribution='lognormal',
        mode_time_cv=dict(road=.15,rail=.10,water=.20),mode_time_max_factor=dict(road=None,rail=None,water=None),
        border_delay_cv=dict(road=.5,rail=.5,water=.5),border_delay_max_factor=3.5,border_mean_source='node_border',
        border_include_customs=False,transport_arc_independence=True,border_event_independence=True,
        transport_border_independence=True,frozen_saa=True)
    first=dict(copy.deepcopy(baseline),sampling_diagnostics={'mean':.999,'cv':.149,'maximum':1.9})
    second=dict(copy.deepcopy(baseline),sampling_diagnostics={'mean':1.002,'cv':.151,'maximum':2.1})
    frozen=canonical([first,second]);profiles={}
    for u in (first,second):
        for tag,component,value in CV_SETTINGS:
            changed=copy.deepcopy(u)
            if component=='border':changed['border_delay_cv']={m:value for m in ('road','rail','water')}
            elif component:changed['mode_time_cv'][component]=value
            result=checked_cv_profile(changed,u,component,value,'test '+tag)
            profiles.setdefault(tag,result);require_same_profile(result,profiles[tag],'test cross-instance')
    assert canonical([first,second])==frozen
    for field,value in [('mode_time_cv',dict(road=.16,rail=.10,water=.20)),('border_delay_max_factor',3.6),
            ('border_mean_source','directional_csv'),('border_include_customs',True),('distribution','normal'),
            ('transport_arc_independence',False),('scenario_count',1000),('unrecognised_setting',True)]:
        wrong=dict(copy.deepcopy(first),**{field:value})
        try:checked_cv_profile(wrong,first,None,None,'must reject '+field)
        except ValueError as exc:assert field in str(exc)
        else:raise AssertionError('Substantive mismatch was accepted: '+field)
    wrong=copy.deepcopy(first);wrong['mode_time_cv']['road']=.05;wrong['mode_time_cv']['rail']=.20
    try:checked_cv_profile(wrong,first,'road',.05,'must reject simultaneous perturbations')
    except ValueError:pass
    else:raise AssertionError('Accepted an unintended second CV change')
    print('PASS: two instances x nine profiles accept differing diagnostics; actual parameter differences still stop; input dictionaries unchanged')

def interface(out,kind):
    import numpy as np
    from adapter import run_task
    e=read(EXP/'formal_icm_s0_v1/assets/search_instances/prescreen-search-S0-001.json')
    e=dict(e,development_role='training',algorithm_seed=993001)
    e.pop('instance_digest');e['instance_digest']=canonical(e)
    freeze(out/'instances'/(e['instance_id']+'.json'),e)
    sup=read(EXP/'joint_icm_multiscale_v1/protocol.json');sup.update(confidence=.5,training_seeds=[991001])
    vector=[.5,.8,1.] if kind!='cv' else [.8]*3
    settings=copy.deepcopy(sup);settings.update(budget=5000,milestones=[5000],confidence=vector[0])
    u=None
    if kind=='cv':
        u=dict(mode_time_cv=dict(road=.15,rail=.2,water=.2),mode_time_max_factor=dict(road=None,rail=None,water=None),
            border_delay_cv=dict(road=.5,rail=.5,water=.5),border_delay_max_factor=3.5,border_mean_source='node_border',border_include_customs=False)
    plan=dict(files={},training_entries=[e],protocol=sup,settings=settings,confidence_vector=vector,uncertainty=u,source_runs=[],commit='LOCAL_TEST_NOT_EXPERIMENT')
    plan['sha256']=canonical(plan);freeze(out/'PLAN.json',plan)
    folder=out/'result';folder.mkdir();collect=kind in ('collect','cm_collect')
    task=dict(root=str(out),kind='collection' if collect else 'search',entry=e,instance=e['instance_id'],seed=993001,
        arm=('COLLECT_I' if kind=='collect' else 'COLLECT_CM') if collect else 'BASE',folder=str(folder),model=None,normalization=read(EXP/'formal_icm_s0_v1/assets/reward_normalization.json'))
    run_task(task);r=read(folder/'RUN_COMPLETE.json');assert r['aggregator_audit']['vector']==vector
    if collect:
        d=read(folder/'DATA.json');assert len(d['rows'])==(48 if kind=='collect' else 72)
        print('PASS real collection with mixed objective confidences',kind,len(d['rows']))
    else:
        assert r['real_objective_evaluation_count'] in (4999,5000)
        print('PASS real Base search',kind,r['real_objective_evaluation_count'],r['aggregator_audit'])
    freeze(out/'TEST_COMPLETE.json',dict(kind=kind,folder=str(folder),entry=e,vector=vector))

def reevaluate(out,source):
    from evaluation import runtime,evaluate_task
    np,ev,hv,full,inv,io=runtime();t=read(source/'TEST_COMPLETE.json');e=t['entry'];folder=source/'result'
    config=read(folder/'configuration.json');freeze(out/'instances'/(e['instance_id']+'.json'),e)
    er=io.evaluator(ev,out/'instances'/(e['instance_id']+'.json'),config,EXP/'formal_icm_s0_v1/assets/data/data_expanded.xlsx',.8)
    er.scenarios(5000,389999001);stem=out/'scenarios/fresh5000';io.save_scenarios(np,ev,stem,ev.base.ACTIVE_SCENARIO_SET)
    dest=out/'evaluation';dest.mkdir()
    # Actual final front, all solutions, same raw export and numerical round trip as production.
    task=dict(root=str(out),entry=e,folder=str(dest),confidence_vector=t['vector'],workbook=str(EXP/'formal_icm_s0_v1/assets/data/data_expanded.xlsx'),
        scenario_stem=str(stem),cache=str(out/'raw'),save_raw=True,sources=[dict(method='BASE',seed=993001,
            front_path=str(folder/'final_feasible_nondominated.json'),config_path=str(folder/'configuration.json'),run_path=str(folder/'RUN_COMPLETE.json'))])
    evaluate_task(task);r=read(dest/'EVALUATION.json');assert r['raw_saved'];print('PASS full actual final-front reproduction and 5000-scenario raw objectives/arrivals:',len(r['summaries']))

def train_smoke(out,source,cm_source=None):
    # Synthetic small training split copied from actual collected I states: interface test only.
    # The production fit enforces all 72 real instances and is never shortened by this test.
    sys.path.insert(0,str(EXP/'joint_icm_multiscale_terminal_v1'));import bridge
    import training
    from adapter import fixed_gate_choice
    original=read(source/'result/DATA.json')['rows'];rows={c:{'training':[],'validation':[]} for c in 'ICM'}
    for c in 'ICM':
        candidates=[r for r in read(cm_source/'result/DATA.json')['rows'] if r['component']==c] if cm_source and c!='I' else original
        for role,offset in [('training',0),('validation',4)]:
            for r in candidates[offset:offset+4]:
                x=copy.deepcopy(r);x.update(component=c,instance='SYNTHETIC_'+role,configuration='S0')
                if c=='C' and not cm_source:x['labels']=[pair+copy.deepcopy(pair) for pair in x['labels']]
                rows[c][role].append(x)
    s=read(EXP/'joint_icm_multiscale_v1/protocol.json');s.update(configurations=['S0'],training_seeds=[991001],epochs=2,checkpoint_epochs=[1,2],batch_size=4,confidence=.5)
    gates={c:dict(threshold_scaled=.02 if c!='M' else 0.,disabled=c=='M',**{'lambda':0.}) for c in 'ICM'}
    old=training.choose_gates;training.choose_gates=lambda rows,pred,targets,scale,settings:fixed_gate_choice(training,gates,rows,pred,targets,scale,settings)
    try:
        b=training.fit(rows,read(EXP/'formal_icm_s0_v1/assets/reward_normalization.json'),s,out,{},dict(TEST_ONLY=True))
    finally:training.choose_gates=old
    assert {c:{k:b['selected']['gates'][c][k] for k in gates[c]} for c in 'ICM'}==gates
    policy=training.SharedPolicy(out)
    for c in 'ICM':
        row=rows[c]['validation'][0];chosen=policy.select(row);assert row['legal_mask'][chosen]
        if c=='M':assert chosen==0
    print('PASS tiny synthetic shared training/checkpoint selection/weight loading with fixed I/C gates and disabled M')

def reports_smoke(out,source):
    from reporting import cv_report,confidence_report
    from confidence_analysis import robust_efficiency
    real=read(source/'evaluation/EVALUATION.json');small=copy.deepcopy(real)
    allowed={m['decision'] for m in small['memberships'][:6]}
    # Ensure representative IDs belong to this tiny synthetic report fixture.
    allowed.update(small['runs'][0]['selected'].values())
    small['summaries']=[r for r in small['summaries'] if r['decision'] in allowed]
    small['memberships']=[r for r in small['memberships'] if r['decision'] in allowed]
    indexes=[];entries=[]
    for cfg in CONFIGS:
        for i in (1,2):entries.append(dict(instance_id='SYNTHETIC_'+cfg+'_'+str(i),configuration=cfg))
    for vector in itertools.product((.5,.8,1.),repeat=3):
        tag=vector_name(vector);files=[];model=out/'variants'/tag/'shared_model';model.mkdir(parents=True)
        freeze(model/'TASK_COMPLETE.json',dict(worker_seconds=2.))
        freeze(model/'BUNDLE.json',dict(training_seconds_this_invocation=2.))
        for j in range(144):
            cf=model.parent/'collection'/str(j)/'COLLECT_TEST'
            freeze(cf/'TASK_COMPLETE.json',dict(worker_seconds=1.));freeze(cf/'RUN_COMPLETE.json',dict(optimisation_seconds=1.))
        for e in entries:
            x=copy.deepcopy(small);x.update(instance=e['instance_id'],configuration=e['configuration'],confidence_vector=list(vector))
            x['runs']=[dict(small['runs'][0],seed=s,method=SL) for s in SEEDS]
            x['memberships']=[dict(m,seed=s,method=SL) for s in SEEDS for m in small['memberships']]
            f=out/'fixtures'/tag/(e['instance_id']+'.json');freeze(f,x);files.append(str(f))
        indexes.append(dict(tag=tag,confidence_vector=list(vector),baseline=False,model=str(model),evaluations=files))
    p=dict(sha256='SYNTHETIC_REPORT_TEST',entries=entries)
    d=confidence_report(out,p,indexes,partial=True)
    assert len(list(d.glob('*.png')))==2
    # Full robust-efficient calculations over 27 tiny synthetic combination fronts.
    robust_efficiency(out,d,indexes,p)
    cv=[]
    for e in [r for r in entries if r['configuration']=='S0']:
        x=copy.deepcopy(small);x.update(instance=e['instance_id'],configuration='S0')
        x['runs']=[dict(small['runs'][0],seed=s,method=m) for m in ('BASE',SL) for s in SEEDS]
        x['memberships']=[dict(r,seed=s,method=m) for m in ('BASE',SL) for s in SEEDS for r in small['memberships']]
        f=out/'cv_fixture'/(e['instance_id']+'.json');freeze(f,x);cv.append(str(f))
    d=cv_report(out,p,[dict(tag='synthetic',evaluations=cv)],partial=True)
    with (d/'SUMMARY.csv').open(encoding='utf-8-sig') as f:r=next(csv.DictReader(f));assert float(r['shared_vs_BASE_percent'])==0
    print('PASS representative, route, timing, 27-combination robustness, figure and paired HV report interfaces (synthetic fixture only)')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=('numerical','profiles','mixed','cv','collect','cm_collect','reevaluate','train','reports'),default='numerical')
    ap.add_argument('--out',type=Path);ap.add_argument('--source',type=Path);ap.add_argument('--cm-source',type=Path);a=ap.parse_args()
    if a.mode=='numerical':numerical()
    elif a.mode=='profiles':profile_comparisons()
    else:
        require(a.out is not None,'Explicit temporary test output required');require(not a.out.exists(),'Test output must be new');a.out.mkdir(parents=True)
        if a.mode=='reevaluate':reevaluate(a.out,a.source)
        elif a.mode=='train':train_smoke(a.out,a.source,a.cm_source)
        elif a.mode=='reports':reports_smoke(a.out,a.source)
        else:interface(a.out,a.mode)
