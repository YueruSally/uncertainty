"""Reuse final-front evaluator and sampler, without re-searching or fitting."""
from network_common import *


def assemble(root, plan, tasks):
    full,inv=oos_modules()
    dest=root/'oos';dest.mkdir(exist_ok=True)
    if (dest/'PLAN.json').exists():
        m=read(dest/'PLAN.json');require(m['plan_sha256']==plan['sha256'],'OOS plan differs')
        require(m['sha256']==canonical({k:v for k,v in m.items() if k!='sha256'}),'OOS manifest changed')
        verify(m['files']);return m
    np,ev,hv=full.load_runtime()
    files={};groups=[]
    require(len(tasks)==72 and all(c.completed(t) for t in tasks),'Search panel incomplete')
    for entry in plan['tables']['Table7']:
        runs=[];solutions={};members=[];configs=[]
        ts=[t for t in tasks if t['instance']==entry['instance_id']]
        require(len(ts)==6,'Expected two methods x three seeds')
        for task in ts:
            folder=Path(task['folder']);r=read(folder/'RUN_COMPLETE.json');cfg=read(folder/'configuration.json')
            require(r['completed'] and r['alpha']==.8 and r['plan_sha256']==plan['sha256'] and
                    r['arm']==task['arm'] and r['seed']==task['seed'] and not r['stochastic'],'Wrong search record')
            require(r['instance_digest']==entry['instance_digest'] and r['real_objective_evaluation_count'] in (4999,5000),
                    'Instance/evaluation count differs')
            if task['arm']=='BASE':require(all(r['selection'][x]['calls']==0 for x in 'ICM'),'Base used ICM')
            else:require(r['model_bundle_sha256']==plan['model_bundle_sha256'],'Shared policy changed')
            front=read(folder/'final_feasible_nondominated.json')
            require(len(front)>0,'Empty final front')
            for row in front:
                inv.validate_decision(row,entry);key=inv.exact_id(row)
                if key in solutions:
                    require(np.allclose(inv.vector(row),inv.vector(solutions[key]),rtol=full.RTOL,atol=full.ATOL),
                            'Same decision has inconsistent original objectives')
                else:solutions[key]=dict(row,exact_decision_id=key)
                members.append(dict(method=r['arm'],seed=r['seed'],exact_decision_id=key,source_solution_id=row['source_solution_id']))
            runs.append(dict(table='Table7',configuration=entry['configuration'],instance=entry['instance_id'],
                network=entry['network'],method=r['arm'],seed=r['seed'],run_path=str(folder/'RUN_COMPLETE.json'),
                front_path=str(folder/'final_feasible_nondominated.json'),final_solutions=len(front),
                actual_evaluations=r['real_objective_evaluation_count'],scenario_digest=r['scenario_digest']))
            configs.append(cfg);files.update(read(folder/'JOB_COMPLETE.json')['files'])
        require(len({r['scenario_digest'] for r in runs})==1 and
                all(cfg['uncertainty']==configs[0]['uncertainty'] for cfg in configs),'Methods used different scenarios')
        folder=dest/'instances'/entry['instance_id']
        # The legacy evaluator's bounds_unit joins networks ONLY for coupled scenario generation.
        # Reporting below uses a separate network/configuration unit and never these paired units.
        pairing='Table7/'+entry['pair_id'];norm=entry['network']+'/'+entry['configuration']
        packet=dict(table='Table7',instance=entry,source_config=configs[0],source_runs=runs,
            decisions=[solutions[k] for k in sorted(solutions)],memberships=members,seeds=entry['fresh_seeds'],
            bounds_unit=pairing,scenario_coupling_unit=pairing,report_bounds_unit=norm,
            alpha=.8,workbook=entry['workbook'])
        packet['sha256']=canonical(packet)
        freeze(folder/'INPUTS.json',packet);freeze(folder/'instance.json',entry)
        groups.append(dict(table='Table7',instance=entry['instance_id'],network=entry['network'],folder=str(folder),
            bounds_unit=pairing,scenario_coupling_unit=pairing,report_bounds_unit=norm,
            inputs_sha256=packet['sha256'],unique_decisions=len(solutions)))
    m=dict(alpha=.8,plan_sha256=plan['sha256'],groups=groups,files=files,
           sizes=list(SIZES),ranks=[80,800,4000],independent=True,nested=False,
           actual_normalisation_scope=plan['normalisation_scope'],
           legacy_bounds_unit_field='Used ONLY for cross-network scenario coupling; report_bounds_unit selects the six HV bounds')
    m['sha256']=canonical(m);freeze(dest/'PLAN.json',m);return m


def execute(root, plan, tasks):
    full,inv=oos_modules();m=assemble(root,plan,tasks)
    np,ev,hv=full.load_runtime();groups=m['groups'];dest=root/'oos'
    # Large network first, so small-network reevaluation can read and verify its shared draws.
    order=sorted(groups,key=lambda g:(g['bounds_unit'],g['network']=='small'))
    jobs=[(g,'optimization_100') for g in order]
    jobs += [(g,'fresh_'+str(n)) for n in SIZES for g in order]
    missing_weight=sum(g['unique_decisions']*int(tag.rsplit('_',1)[1]) for g,tag in jobs
                       if not (Path(g['folder'])/'evaluations'/tag/'COMPLETE.json').exists())
    physical_weight=0;start=time.monotonic();completed_packs=0
    for index,(g,tag) in enumerate(jobs):
        packet=read(Path(g['folder'])/'INPUTS.json')
        require(packet['sha256']==canonical({k:v for k,v in packet.items() if k!='sha256'})==g['inputs_sha256'],
                'Frozen evaluation input changed')
        cached=(Path(g['folder'])/'evaluations'/tag/'COMPLETE.json').exists()
        def progress(group,tag,done,total,count,physical,elapsed):
            speed=(physical_weight+physical*count)/max(time.monotonic()-start,1e-9)
            remaining=max(0,missing_weight-done*count) if not cached else missing_weight
            status(root,'final_front_reevaluation',done=completed_packs,total=len(jobs),
                searches_done=72,instance=group['instance'],scenario_group=tag,plans_done=done,plans_total=total,
                estimated_remaining_stage_hours=remaining/speed/3600 if speed else None,
                estimate_scope='Reevaluation only; measured realized-plan throughput; excludes reporting')
        progress(g,tag,0,len(packet['decisions']),int(tag.rsplit('_',1)[1]),0,0)
        full.evaluate_pack(np,ev,dest,g,packet,tag,groups,.8,progress)
        weight=g['unique_decisions']*int(tag.rsplit('_',1)[1])
        if not cached:missing_weight-=weight;physical_weight+=weight
        completed_packs+=1
        if index+1==len(order):
            freeze(dest/'OPTIMIZATION_P80_REPRODUCTION.json',dict(passed=True,runs=72,
                check='Every final decision reproduces its saved P80 on the original optimization 100 scenarios',
                tolerance=dict(relative=full.RTOL,absolute=full.ATOL)))
    verify(m['files']);verify(plan['input_files']);verify(plan['source_files']);verify(plan['code_files'])
    freeze(dest/'COMPLETE.json',dict(completed=True,alpha=.8,plan_sha256=plan['sha256'],
                                   packs=len(jobs),new_searches=0,training_updates=0))
    status(root,'reporting',done=len(jobs),total=len(jobs),searches_done=72)
    from network_report import report
    return report(root,plan,m,np,hv,full.load_pack)
