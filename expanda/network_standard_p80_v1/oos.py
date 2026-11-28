"""Reuse old objective packs. Evaluate new standard final decisions on saved draws."""
import argparse
import time
from addon import *


def assemble(root,plan,np,inv):
    parent=Path(plan['parent_root']);oldmanifest=read(parent/'oos/PLAN.json')
    require(all(completed(t) for t in plan['tasks']),'Standard searches incomplete')
    dest=root/'oos';dest.mkdir(exist_ok=True);merged=[]
    for g in oldmanifest['groups']:
        oldfolder=Path(g['folder']);old=read(oldfolder/'INPUTS.json')
        solutions={};members=[];runs=[]
        for t in [t for t in plan['tasks'] if t['instance']==g['instance']]:
            folder=Path(t['folder']);r=read(folder/'RUN_COMPLETE.json');cfg=read(folder/'configuration.json')
            require(r['completed'] and r['arm']==METHOD and r['plan_sha256']==plan['sha256'] and
                    r['seed']==t['seed'] and r['real_objective_evaluation_count']==5000,'Unexpected standard run')
            require(r['scenario_digest']==old['source_config']['scenario_digest'] and
                    cfg['uncertainty']==old['source_config']['uncertainty'],'Optimization inputs differ')
            front=read(folder/'final_feasible_nondominated.json')
            require(r['final_front_size']==len(front),'Final front count differs')
            for row in front:
                inv.validate_decision(row,t['entry']);key=inv.exact_id(row)
                if key in solutions:
                    require(np.allclose(inv.vector(row),inv.vector(solutions[key]),rtol=1e-10,atol=1e-6),
                            'Identical decision has inconsistent saved objectives')
                solutions[key]=dict(row,exact_decision_id=key)
                members.append(dict(method=METHOD,seed=t['seed'],exact_decision_id=key,
                                    source_solution_id=row['source_solution_id']))
            runs.append(dict(table='Table7',configuration=t['entry']['configuration'],network=t['entry']['network'],
                instance=t['instance'],method=METHOD,seed=t['seed'],run_path=str(folder/'RUN_COMPLETE.json'),
                front_path=str(folder/'final_feasible_nondominated.json'),final_solutions=len(front),
                actual_evaluations=5000,scenario_digest=r['scenario_digest']))
        require(len(runs)==3,'Missing standard seed')
        packet={k:old[k] for k in ('table','instance','source_config','seeds','bounds_unit',
                                   'scenario_coupling_unit','report_bounds_unit','alpha','workbook')}
        packet.update(source_runs=runs,decisions=[solutions[k] for k in sorted(solutions)],memberships=members,
                      pilot_scenarios=str(oldfolder/'scenarios'))
        packet['sha256']=canonical(packet)
        folder=dest/'instances'/g['instance']
        freeze(folder/'INPUTS.json',packet);freeze(folder/'instance.json',packet['instance'])
        ng={**g,'folder':str(folder),'unique_decisions':len(solutions),'inputs_sha256':packet['sha256']}
        merged.append(dict(old_group=g,group=ng,old=old,new=packet))
    freeze(dest/'PLAN.json',dict(plan_sha256=plan['sha256'],groups=[x['group'] for x in merged],
        alpha=.8,scenario_source='Exact saved source arrays; no new random draws',
        parent_manifest_sha256=digest(parent/'oos/PLAN.json'),empty_front_hv=0))
    return merged,oldmanifest['groups']


def execute(root):
    plan=plan_for(root,True);full,inv=oos_modules();np,ev,hv=full.load_runtime()
    merged,original_groups=assemble(root,plan,np,inv);dest=root/'oos'
    jobs=[(item,tag) for tag in TAGS for item in merged]
    def cached(item,tag):
        return not item['new']['decisions'] or (Path(item['group']['folder'])/'evaluations'/tag/'COMPLETE.json').exists()
    remaining=sum(len(item['new']['decisions'])*int(tag.rsplit('_',1)[1]) for item,tag in jobs if not cached(item,tag))
    physical_weight=0;start=time.monotonic()
    for j,(item,tag) in enumerate(jobs):
        g,p=item['group'],item['new'];count=int(tag.rsplit('_',1)[1]);was_cached=cached(item,tag)
        def progress(group,tag,done,total,count,physical,elapsed):
            speed=(physical_weight+physical*count)/max(time.monotonic()-start,1e-9)
            left=max(0,remaining-(0 if was_cached else done*count))
            status(root,'standard_final_front_reevaluation',done=j,total=len(jobs),searches_done=36,
                instance=group['instance'],scenario_group=tag,plans_done=done,plans_total=total,
                estimated_remaining_stage_hours=left/speed/3600 if speed else None,
                estimate_scope='Reevaluation only; excludes reporting and changing server load')
        progress(g,tag,0,len(p['decisions']),count,0,0)
        if p['decisions']:
            # For small-network verification, the matching large-network source is
            # the original saved large packet, even if its standard front is empty.
            context=[g]+[x for x in original_groups if x['instance']!=g['instance']]
            meta=full.evaluate_pack(np,ev,dest,g,p,tag,context,.8,progress)
            original=read(Path(item['old_group']['folder'])/'evaluations'/tag/'COMPLETE.json')
            require(meta['scenario_digest']==original['scenario_digest'] and
                    (meta['size'],meta['seed'])==(original['size'],original['seed']),
                    'Original/new evaluation scenarios differ')
        else:
            freeze(Path(g['folder'])/'EMPTY_FINAL_FRONTS.json',dict(all_three_runs_empty=True,hv=0,
                definition='No feasible final decisions; no outcome-dependent search retries or substitution'))
        if not was_cached:
            weight=len(p['decisions'])*count;remaining-=weight;physical_weight+=weight
        if j+1==len(merged):
            freeze(dest/'OPTIMIZATION_P80_REPRODUCTION.json',dict(passed=True,runs=36,
                definition='Every saved standard final decision reproduced on original optimization100; empty fronts counted',
                relative_tolerance=full.RTOL,absolute_tolerance=full.ATOL))
    plan_for(root,True)
    for t in plan['tasks']:require(completed(t),'Search outputs changed')
    freeze(dest/'COMPLETE.json',dict(completed=True,alpha=.8,plan_sha256=plan['sha256'],
                                   no_old_method_reevaluation=True,new_searches=0,training_updates=0))
    status(root,'unified_HV_and_reporting',done=48,total=48)
    report=load('network_standard_report',HERE/'reporting.py').report
    report(root,plan,merged,np,hv,full.load_pack)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True)
    execute(ap.parse_args().out.resolve())
