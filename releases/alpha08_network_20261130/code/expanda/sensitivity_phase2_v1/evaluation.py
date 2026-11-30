"""Exact final decisions, frozen evaluator, saved common OOS arrays, no search."""
from phase2_common import *
import math,shutil

OBJECTIVES=('cost','emission','makespan')
def runtime():
    from runtime import evaluator_runtime
    import numpy as np
    import validation_adapter as inv
    import confidence_io as io
    from types import SimpleNamespace
    ev = evaluator_runtime()
    from transformer_ppo.archive import exact_hv_3d
    def activate(module, scenario):
        module.base.ACTIVE_SCENARIO_SET = scenario
        module.base._PATH_SCENARIO_CACHE = {}
    full = SimpleNamespace(RTOL=1e-10, ATOL=1e-8, activate=activate)
    return np, ev, exact_hv_3d, full, inv, io

def quantiles(np,values,alpha):
    require(values.ndim==2 and values.shape[0]==3,'Expected 3 x n samples')
    return np.asarray([np.partition(values[j],math.ceil(a*values.shape[1])-1)[math.ceil(a*values.shape[1])-1] for j,a in enumerate(alpha)])

def sample_values(np,ev,er,row,arrivals):
    b=ev.base
    if len(b._PATH_SCENARIO_CACHE)>256:b._PATH_SCENARIO_CACHE={}
    ind=er.restore(row)
    b.evaluate_individual(ind,er.batches,er.arcs,er.tt,er.wait_cost,er.wait_emission,node_hold_cost=er.hold,
        node_proc_cost=er.proc,carbon_tax_map=er.carbon,trans_map=er.trans_map,border_delay_map=er.border,
        theta_rm=er.theta,node_trans_cost=er.trans_cost)
    require(ev.decision_signature(ind)==row['decision_fingerprint'] and ind.feasible,'Decision or nominal feasibility changed')
    values=np.stack((ind.cost_s,ind.emission_s,ind.makespan_s));n=b.ACTIVE_SCENARIO_SET.size
    require(values.shape==(3,n) and np.isfinite(values).all(),'Invalid scenario objectives')
    ontime=float(np.mean([ind.batch_on_time_prob[x.batch_id] for x in er.batches]));a=None
    if arrivals:
        a=np.empty((len(er.batches),n))
        for j,bt in enumerate(er.batches):
            allocs=[al for al in ind.od_allocations[(bt.origin,bt.destination,bt.batch_id)] if al.share>1e-12]
            times=np.full(n,bt.ET,dtype=float)
            for al in allocs:
                result=b.simulate_path_over_scenarios(al.path,bt,er.tt,er.trans_map,er.border,b.ACTIVE_SCENARIO_SET)
                require(not result.missing_timetable,'Missing timetable in arrival export');times=np.maximum(times,result.arrival_h)
            a[j]=times
            require(float(np.mean(times<=bt.LT))==ind.batch_on_time_prob[bt.batch_id],'Whole-batch on-time probability mismatch')
        require(np.array_equal(a.max(0),values[2]),'Whole-batch arrivals do not reproduce completion time')
    return values,ontime,a

def routes(np,er,row):
    ind=er.restore(row);modes={m:0. for m in ('road','rail','water')}
    border={(a.mode,n):0. for a in er.arcs if a.is_border_arc for n in (a.from_node,a.to_node)}
    sea={(a.from_node,a.to_node):0. for a in er.arcs if a.mode=='water'};counts=[]
    for b in er.batches:
        allocs=[a for a in ind.od_allocations[(b.origin,b.destination,b.batch_id)] if a.share>1e-12]
        counts.append(len({(tuple(a.path.nodes),tuple(a.path.modes)) for a in allocs}))
        for al in allocs:
            flow=float(b.quantity*al.share);visited=set()
            for a in al.path.arcs:
                modes[a.mode]+=flow*a.distance
                if a.mode=='water':sea[a.from_node,a.to_node]+=flow
                if a.is_border_arc:visited.update(((a.mode,a.from_node),(a.mode,a.to_node)))
            for key in visited:border[key]+=flow
    total=sum(modes.values());require(total>0,'Zero TEU-km')
    return ([dict(metric='mode_TEU_km_share',item=m,value=v/total) for m,v in modes.items()]+
        [dict(metric='border_TEU',item=m+':'+n,value=v) for (m,n),v in sorted(border.items())]+
        [dict(metric='sea_service_TEU',item=x+' -> '+y,value=v) for (x,y),v in sorted(sea.items())]+
        [dict(metric='split_batch_fraction',item='all',value=float(np.mean(np.asarray(counts)>=2))),
         dict(metric='mean_paths_per_batch',item='all',value=float(np.mean(counts)))])

def evaluate_task(t):
    np,ev,hv,full,inv,io=runtime();out=Path(t['folder']);entry=t['entry'];sources=t['sources'];vector=t['confidence_vector']
    config=read(sources[0]['config_path']);er=io.evaluator(ev,Path(t['root'])/'instances'/(entry['instance_id']+'.json'),config,Path(t['workbook']),.8)
    for s in sources:require(read(s['config_path'])['uncertainty']==config['uncertainty'],'Different samplers within CV/instance')
    # Exact numerical round trip on the original 100 optimization draws, before OOS evaluation.
    scenario_digest=er.scenarios(100,entry['ccp100_seed']);decisions={};members=[];runs=[];reproduction=[]
    for s in sources:
        r=read(s['run_path']);require(r['scenario_digest']==scenario_digest,'Optimization scenarios do not reproduce')
        front=read(s['front_path']);require(bool(front),'Empty final front');selected=own_selection(np,front,inv)
        unique={inv.exact_id(x):x for x in front}
        for key,row in unique.items():
            inv.validate_decision(row,entry)
            if key in decisions:require(np.allclose(inv.vector(row),inv.vector(decisions[key]),rtol=full.RTOL,atol=full.ATOL),'Same decision has different own objectives')
            else:decisions[key]=row
            members.append(dict(method=s['method'],seed=s['seed'],decision=key))
        runs.append(dict(method=s['method'],seed=s['seed'],final_plans=len(front),unique_final_plans=len(unique),
            actual_evaluations=r['real_objective_evaluation_count'],search_seconds=r['optimisation_seconds'],
            selected={k:inv.exact_id(front[i]) for k,i in selected.items()},source=s))
    for i,(key,row) in enumerate(sorted(decisions.items())):
        values,_,_=sample_values(np,ev,er,row,False);q=quantiles(np,values,vector);old=np.asarray(inv.vector(row))
        require(np.allclose(q,old,rtol=full.RTOL,atol=full.ATOL),'Original objective reproduction failed: '+key)
        reproduction.append(dict(decision=key,maximum_absolute_difference=float(np.max(np.abs(q-old)))))
        if i%100==0:print('[ROUNDTRIP]',entry['instance_id'],i,'/',len(decisions),flush=True)
    csv_write(out/'OPTIMIZATION_REPRODUCTION.csv',reproduction)
    stem=Path(t['scenario_stem']);sc=io.load_scenarios(np,ev,stem.with_suffix('.json'),stem.with_suffix('.npz'))
    require(sc.size==5000 and sc.seed!=entry['ccp100_seed'],'OOS group is not independent 5000')
    full.activate(ev,sc);raw=t['save_raw'];cache=Path(t['cache']);cache.mkdir(parents=True,exist_ok=True);summaries=[]
    scenario=ev.scenario_digest(sc);start=time.monotonic();last=start
    for i,(key,row) in enumerate(sorted(decisions.items())):
        mp=cache/(key+'.json');npz=cache/(key+'.npz')
        identity=dict(instance=entry['instance_id'],scenario=scenario,decision=key,save_raw=raw)
        if mp.exists():
            meta=read(mp);require(meta['identity']==identity,'Raw cache identity mismatch')
            if raw:require(digest(npz)==meta['npz_sha256'],'Raw array cache changed')
        else:
            require(shutil.disk_usage(cache).free>1024**3,'Less than 1 GiB free; safely stopped before writing raw samples')
            values,ontime,arr=sample_values(np,ev,er,row,raw)
            metrics={'ontime_percent':100*ontime}
            for j,obj in enumerate(OBJECTIVES):
                metrics['mean_'+obj]=float(values[j].mean());metrics['max_'+obj]=float(values[j].max())
            for a,label in ((.8,'P80'),(.9,'P90')):
                metrics.update({label+'_'+k:float(v) for k,v in zip(OBJECTIVES,quantiles(np,values,[a]*3))})
            rt=routes(np,er,row);metrics['split_batch_fraction']=next(r['value'] for r in rt if r['metric']=='split_batch_fraction')
            meta=dict(identity=identity,metrics=metrics,routes=rt,scenario_seed=int(sc.seed),batch_order=[b.batch_id for b in er.batches])
            if raw:
                tmp=npz.with_suffix('.writing')
                with tmp.open('wb') as f:np.savez_compressed(f,objectives=values,batch_arrivals=arr,batch_ids=np.asarray(meta['batch_order']))
                tmp.replace(npz);meta.update(npz_path=str(npz),npz_sha256=digest(npz))
            freeze(mp,meta)
        summaries.append(dict(decision=key,metadata=str(mp),metadata_sha256=digest(mp),**meta['metrics']))
        now=time.monotonic()
        if now-last>=15 or i+1==len(decisions):
            write(out/'PROGRESS.json',dict(stage='saved_final_front_reevaluation',done=i+1,total=len(decisions),
                instance=entry['instance_id'],elapsed_seconds=now-start,
                estimated_remaining_seconds=(now-start)/(i+1)*(len(decisions)-i-1),updated_utc=stamp()))
            print('[REEVALUATION]',entry['instance_id'],i+1,'/',len(decisions),flush=True);last=now
    result=dict(completed=True,configuration=entry['configuration'],instance=entry['instance_id'],confidence_vector=vector,
        scenario_seed=int(sc.seed),scenario_digest=scenario,scenario_source=str(stem),scenario_count=5000,
        runs=runs,memberships=members,summaries=summaries,raw_saved=raw,new_searches=0)
    freeze(out/'EVALUATION.json',result);csv_write(out/'PER_PLAN_SUMMARY.csv',summaries)
