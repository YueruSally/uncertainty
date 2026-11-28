#!/usr/bin/env python3
"""Fixed-final-plan S0 P80 sensitivity only. Stage two is not implemented here."""
import argparse
import fcntl
import os
import sys
import time
from statistics import mean
from cv_common import *

sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'

def prepare(parent,out,inv):
    sys.path.insert(0,str(EXP/'alpha08_main_v1'))
    import common08 as c
    plan=c.plan_for(parent)
    require(read(parent/'oos/COMPLETE.json')['completed'] is True,'Main P80 OOS evaluation incomplete')
    files=dict(plan['code_files']);packets=[]
    for path in [parent/'PLAN.json',parent/'oos/PLAN.json',parent/'oos/COMPLETE.json',parent/'EVALUATION_TASKS.json']:
        files[str(path)]=digest(path)
    tasks=read(parent/'EVALUATION_TASKS.json')['tasks']
    selected=[t for t in tasks if t.get('table')=='Table5' and t['instance'] in INSTANCES and t['arm'] in METHODS]
    require(len(selected)==12 and all(c.completed(t) for t in selected),'Expected 12 complete main-experiment runs')
    for index,name in enumerate(INSTANCES):
        source=parent/'oos/instances/Table5'/name/'INPUTS.json';p=read(source)
        require(p['alpha']==.8 and p['sha256']==canonical({k:v for k,v in p.items() if k!='sha256'}),'Wrong/changed P80 input packet')
        require(p['instance']['configuration']=='S0' and len(p['instance']['batches'])==20,'Not main S0 / 20 batches')
        files[str(source)]=digest(source);profile_check(p['source_config']['uncertainty'])
        members=[m for m in p['memberships'] if m['method'] in METHODS]
        require({(m['method'],m['seed']) for m in members}=={(m,s) for m in METHODS for s in SEEDS},'Incomplete method/seed panel')
        ids={m['exact_decision_id'] for m in members}
        decisions=[r for r in p['decisions'] if r['exact_decision_id'] in ids]
        require(len(decisions)==len(ids),'Decision membership missing/duplicated')
        for row in decisions:inv.validate_decision(row,p['instance'])
        runs=[r for r in p['source_runs'] if r['method'] in METHODS]
        require(len(runs)==6 and len({r['scenario_digest'] for r in runs})==1,'Optimization scenarios differ')
        for t in (t for t in selected if t['instance']==name):
            f=Path(t['folder']);r=read(f/'RUN_COMPLETE.json');cfg=read(f/'configuration.json')
            require(r['alpha']==.8 and r['completed'] and r['real_objective_evaluation_count'] in (4999,5000),'Wrong alpha/budget')
            require(cfg['alpha']==.8 and cfg['training_size']==100 and cfg['uncertainty']==p['source_config']['uncertainty'],'Configuration differs')
            require(r['plan_sha256']==plan['sha256'] and r['arm']==t['arm'] and r['seed']==t['seed'],'Record identity mismatch')
            require(cfg['seeds']['training']==p['instance']['ccp100_seed'],'Wrong optimization seed')
            if t['arm']=='BASE':require(all(r['selection'][x]['calls']==0 for x in 'ICM'),'Base called ICM')
            else:require(r['model_bundle_sha256']==digest(parent/'shared_model/BUNDLE.json') and not r['stochastic'],'Wrong shared model')
            raw=read(f/'final_feasible_nondominated.json')
            own=[m for m in members if (m['method'],m['seed'])==(t['arm'],t['seed'])]
            require(sorted(inv.exact_id(x) for x in raw)==sorted(m['exact_decision_id'] for m in own),'Raw final front differs')
            files.update(read(f/'JOB_COMPLETE.json')['files'])
            files[str(f/'JOB_COMPLETE.json')]=digest(f/'JOB_COMPLETE.json')
        workbook=Path(p['workbook']);files[str(workbook)]=digest(workbook)
        seed=386800001+index
        forbidden={e['ccp100_seed'] for es in plan['tables'].values() for e in es}
        forbidden.update(int(v) for v in p['seeds'].values())
        require(seed not in forbidden,'Sensitivity seed overlaps optimization or existing OOS seeds')
        packet=dict(instance=p['instance'],source_config=p['source_config'],source_runs=runs,
            decisions=decisions,memberships=members,workbook=str(workbook),seed=seed,source_packet=str(source))
        packet['sha256']=canonical(packet)
        freeze(out/'instances'/name/'INPUTS.json',packet)
        freeze(out/'instances'/name/'instance.json',p['instance']);packets.append(packet)
    for p in HERE.glob('*.py'):files[str(p)]=digest(p)
    for name in ('plot_cv_shapes_v1.py','cv_current_network_v1.py','plot_cv_literature_v2.py','cv_evidence_audit_v1.py'):
        p=EXP/name;files[str(p)]=digest(p)
    spec=dict(protocol='cv-s0-p80-stage1-v1',parent=str(parent),parent_commit=plan['commit'],commit=commit(),
        alpha=.8,settings=SETTINGS,instances=list(INSTANCES),search_seeds=list(SEEDS),methods=list(METHODS),
        scenario_seeds={p['instance']['instance_id']:p['seed'] for p in packets},evaluation_scenarios=5000,
        files=files,new_searches=0,training_updates=0,
        estimand='Within-plan relative difference, average plans within each run, then seeds within instance, then two instances equally',
        ontime='Unweighted fraction of batch x realization pairs with all positive-share parts arriving by LT',
        stage_two_authorized=False)
    spec['sha256']=canonical(spec);freeze(out/'PLAN.json',spec);verify(files)
    return spec,packets

def evaluate_pack(root,p,tag,scenario,np,ev,er,inv,full,done,total):
    from sampling import evaluate
    folder=root/'instances'/p['instance']['instance_id']/'evaluations'/tag;folder.mkdir(parents=True,exist_ok=True)
    identity=dict(inputs=p['sha256'],tag=tag,scenario=ev.scenario_digest(scenario),alpha=.8)
    full.activate(ev,scenario);results=[];chunks=[];started=time.monotonic();last=started
    for offset in range(0,len(p['decisions']),32):
        decisions=p['decisions'][offset:offset+32];path=folder/(f'{offset:06d}.json')
        expected=dict(identity,offset=offset,ids=[r['exact_decision_id'] for r in decisions])
        if path.exists():
            part=read(path);require(part['identity']==expected and part['sha256']==canonical(part['rows']),'Cached block differs')
        else:
            rows=[]
            for row in decisions:
                q,ontime,values=evaluate(np,ev,er,row)
                if tag=='optimization_100':
                    require(np.allclose(q,inv.vector(row),rtol=full.RTOL,atol=full.ATOL),'Original P80 objectives failed reproduction')
                rows.append(dict(decision=row['exact_decision_id'],cost=float(q[0]),emission=float(q[1]),
                    makespan=float(q[2]),ontime=ontime))
                with (root/'EVALUATION_LEDGER.jsonl').open('a') as log:
                    log.write(json.dumps(dict(instance=p['instance']['instance_id'],setting=tag,decision=row['exact_decision_id'],
                        scenarios=scenario.size,time=time.time()))+'\n')
                if time.monotonic()-last>=20:
                    status(root,'fixed_plan_reevaluation',done=done,total=total,setting=tag,
                        instance=p['instance']['instance_id'],plans_done=offset+len(rows),plans_total=len(p['decisions']))
                    last=time.monotonic()
            part=dict(identity=expected,rows=rows,sha256=canonical(rows),seconds=time.monotonic()-started)
            freeze(path,part)
        chunks.append(dict(path=str(path),sha256=digest(path)));results.extend(part['rows'])
    freeze(folder/'COMPLETE.json',dict(identity=identity,completed=True,chunks=chunks,plans=len(results)))
    return results

def aggregate(out,packets,metrics,usage):
    objective_names=('cost','emission','makespan');perplan=[];perrun=[];rates=[];counts=[]
    for p in packets:
        name=p['instance']['instance_id'];by={tag:{r['decision']:r for r in metrics[name][tag]} for tag,_,_ in SETTINGS}
        for method in METHODS:
            for seed in SEEDS:
                ids=[m['exact_decision_id'] for m in p['memberships'] if (m['method'],m['seed'])==(method,seed)]
                counts.append(dict(instance=name,method=method,seed=seed,final_plans=len(ids)))
                for definition in ('structural_crossing','positive_delay_event'):
                    for mode in ('road','rail','water'):
                        us=[usage[name][key][definition,mode] for key in ids]
                        rates.append(dict(instance=name,method=method,seed=seed,definition=definition,mode=mode,
                            plans=len(ids),plans_using=sum(x['plan_uses'] for x in us),
                            plan_percent=100*mean(x['plan_uses'] for x in us),
                            mean_teu_percent=mean(x['teu_percent'] for x in us)))
                for tag,_,_ in SETTINGS:
                    subset=[]
                    for key in ids:
                        b,x=by['baseline'][key],by[tag][key]
                        require(all(b[obj]>0 for obj in objective_names),'Zero objective denominator')
                        row=dict(instance=name,method=method,seed=seed,setting=tag,decision=key)
                        for obj in objective_names:
                            row['P80_'+obj]=x[obj];row[obj+'_change_percent']=100*(x[obj]-b[obj])/b[obj]
                        row.update(ontime_percent=100*x['ontime'],ontime_change_pp=100*(x['ontime']-b['ontime']))
                        perplan.append(row);subset.append(row)
                    numeric=[k for k in subset[0] if k not in ('instance','method','seed','setting','decision')]
                    perrun.append(dict(instance=name,method=method,seed=seed,setting=tag,plans=len(ids),
                        **{k:mean(r[k] for r in subset) for k in numeric}))
    summary=[]
    for method in METHODS:
        for tag,component,value in SETTINGS:
            rows=[r for r in perrun if (r['method'],r['setting'])==(method,tag)]
            require(len(rows)==6,'Missing paired run')
            summary.append(dict(method=method,setting=tag,changed_component=component or 'none',new_cv=value,runs=6,
                **{k:mean(mean(r[k] for r in rows if r['instance']==name) for name in INSTANCES)
                   for k in numeric}))
    usage_summary=[]
    for method in METHODS:
        for definition in ('structural_crossing','positive_delay_event'):
            for mode in ('road','rail','water'):
                rows=[r for r in rates if (r['method'],r['definition'],r['mode'])==(method,definition,mode)]
                usage_summary.append(dict(method=method,definition=definition,mode=mode,runs=len(rows),
                    total_plan_occurrences=sum(r['plans'] for r in rows),plans_using=sum(r['plans_using'] for r in rows),
                    pooled_plan_percent=100*sum(r['plans_using'] for r in rows)/sum(r['plans'] for r in rows),
                    equal_run_plan_percent=mean(r['plan_percent'] for r in rows),
                    equal_run_teu_percent=mean(r['mean_teu_percent'] for r in rows)))
    dest=out/('reports_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'));dest.mkdir()
    for name,rows in [('SUMMARY.csv',summary),('PER_RUN.csv',perrun),('PER_PLAN.csv',perplan),
                      ('BORDER_USAGE.csv',usage_summary),('BORDER_USAGE_PER_RUN.csv',rates),('FINAL_FRONT_COUNTS.csv',counts)]:
        csv_write(dest/name,rows)
    # Estimate search-only cost from the exact baseline S0 records, with its scope explicit.
    times=[read(r['run_path'])['optimisation_seconds'] for p in packets for r in p['source_runs']]
    estimate=8*sum(times)
    freeze(dest/'STAGE2_PLAN.json',dict(new_searches=96,baseline_runs_reused=12,total_runs_including_baseline=108,
        instances=list(INSTANCES),search_seeds=list(SEEDS),methods=list(METHODS),alpha=.8,
        new_training_updates=0,requires_user_confirmation=True,
        evaluation='All final plans; 5000 independent scenarios with the same component-wise common normals as stage one',
        hv='Per instance and CV setting, common bounds over both methods and all three seeds; reference (1.1,1.1,1.1); divide by 1.331',
        aggregation='Paired by instance and seed, average seeds then instances; paired hierarchical bootstrap with 50000 draws',
        search_only_seconds_at_recorded_baseline_speed_serial=estimate,
        ideal_two_worker_search_hours=estimate/7200,
        caveat='Baseline runtime extrapolation only; excludes reevaluation, load and CV-dependent runtime changes'))
    lines=['S0第一阶段：仅已存最终方案复评，新增搜索0，训练更新0。',
           'α=0.8；9套CV含基线；每套5000场景；相同实例各CV使用完全相同的标准正态抽样。',
           '下表先按方案求变化，再在运行内平均，再对三个种子和两个实例等权平均。准时率变化单位为百分点。',
           '方法 | CV设置 | 成本变化% | 排放变化% | 完工时间变化% | 准时率变化pp']
    for r in summary:lines.append(' | '.join([r['method'],r['setting']]+[f'{r[k]:+.6f}' for k in
        ('cost_change_percent','emission_change_percent','makespan_change_percent','ontime_change_pp')]))
    lines+=['','边境使用率：每份方案每个货物部分同类边境只计一次；不同方案是互斥选择，TEU不作为实际运输量相加。',
            '方法 | 口径 | 方式 | 运行等权TEU% | 运行等权方案% | 全部方案直接计数%']
    for r in usage_summary:lines.append(' | '.join([r['method'],r['definition'],r['mode']]+[
        f'{r[k]:.6f}' for k in ('equal_run_teu_percent','equal_run_plan_percent','pooled_plan_percent')]))
    lines+=['',f'第二阶段新增96次搜索。按本批S0历史时间折算：串行搜索{estimate/3600:.2f}小时，理想双进程{estimate/7200:.2f}小时；不含复评。',
            '第二阶段未启动，等待确认。']
    (dest/'REPORT.txt').write_text('\n'.join(lines)+'\n')
    return dest

def execute(args):
    root=args.out.resolve();parent=args.parent.resolve()
    require(root!=parent and parent not in root.parents,'Output must be outside the existing main experiment')
    root.mkdir(parents=True,exist_ok=True)
    lock=(root/'LOCK').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (root/'PLAN.json').exists():verify(read(root/'PLAN.json')['files'])
    if (root/'COMPLETE.json').exists():
        end=read(root/'COMPLETE.json');verify(end['files']);print('Already complete:',end['reports']);return
    status(root,'preflight')
    np,ev,full,inv,io=runtime()
    plan,packets=prepare(parent,root,inv)
    from sampling import make_scenarios,unchanged_components,evaluate,route_usage
    metrics={};usage={};done=0;total=len(packets)*(1+len(SETTINGS));start=time.monotonic()
    for p in packets:
        name=p['instance']['instance_id'];folder=root/'instances'/name
        er=io.evaluator(ev,folder/'instance.json',p['source_config'],p['workbook'],.8)
        er.scenarios(100,p['instance']['ccp100_seed']);original=ev.base.ACTIVE_SCENARIO_SET
        require(ev.scenario_digest(original)==p['source_runs'][0]['scenario_digest'],'Optimization scenarios failed reproduction')
        # Every selected final decision must reproduce before perturbation.
        evaluate_pack(root,p,'optimization_100',original,np,ev,er,inv,full,done,total);done+=1
        rows,audit=network_audit(ev.base,Path(p['workbook']),er.uncertainty)
        if name==INSTANCES[0]:
            if not (root/'NETWORK_BORDER_ARCS.csv').exists():csv_write(root/'NETWORK_BORDER_ARCS.csv',rows)
            freeze(root/'NETWORK_AUDIT.json',audit)
            figure=root/'figure3'
            if (figure/'COMPLETE.json').exists():
                verify({str(figure/k):v for k,v in read(figure/'COMPLETE.json')['artifacts'].items()})
            else:
                if figure.exists():figure.rename(root/('figure3_incomplete_'+str(time.time_ns())))
                from figure3 import make
                make(figure,ev.base,er.uncertainty,audit)
        else:require(read(root/'NETWORK_AUDIT.json')==audit,'S0 network differs between instances')
        baseline=None;normal_sha=None;metrics[name]={}
        for tag,component,value in SETTINGS:
            scenario,proof=make_scenarios(np,ev,er,p['seed'],component,value,
                folder/'STANDARD_NORMAL_5000.npz' if tag=='baseline' else None)
            if tag=='baseline':
                baseline=scenario;normal_sha=proof['standard_normal_sha256']
                usage[name]={r['exact_decision_id']:route_usage(er,scenario,r,ev.base) for r in p['decisions']}
            else:
                require(proof['standard_normal_sha256']==normal_sha,'Common random normal draws differ')
                unchanged_components(np,baseline,scenario,component)
            freeze(folder/'scenarios'/(tag+'_CRN.json'),proof)
            io.save_scenarios(np,ev,folder/'scenarios'/tag,scenario)
            metrics[name][tag]=evaluate_pack(root,p,tag,scenario,np,ev,er,inv,full,done,total);done+=1
            status(root,'fixed_plan_reevaluation',done=done,total=total,instance=name,setting=tag,
                elapsed_seconds=round(time.monotonic()-start,1))
    verify(plan['files']);dest=aggregate(root,packets,metrics,usage)
    files={str(p):digest(p) for p in root.rglob('*') if p.is_file() and p not in (root/'LOCK',root/'STATUS.json',root/'COMPLETE.json')
           and '.mplconfig' not in p.parts}
    freeze(root/'COMPLETE.json',dict(completed=True,stage_two_started=False,reports=str(dest),files=files))
    write(root/'RESULT_LOCATION.json',dict(directory=str(dest)))
    status(root,'stage1_complete_waiting_for_confirmation',done=total,total=total,completed=True,reports=str(dest))
    print((dest/'REPORT.txt').read_text());print('[CV-S0-P80] COMPLETE',root)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent',type=Path,default=DIAG/'ccp_alpha08_single_full_v1')
    p.add_argument('--out',type=Path,default=DIAG/'ccp_cv_s0_p80_stage1_v1')
    args=p.parse_args()
    try:execute(args)
    except BlockingIOError:
        raise SystemExit('This output directory already has an active process; no status or results changed.')
    except Exception as e:
        if args.out.exists():status(args.out,'stopped',error=type(e).__name__+': '+str(e))
        raise
