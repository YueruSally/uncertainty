"""Observe the original sampler's normal draws; never replace its outputs."""
import copy
import hashlib
import math
from cv_common import *

def make_scenarios(np,ev,er,seed,component,value,normal_archive=None):
    u=copy.deepcopy(er.uncertainty)
    if component=='border':u['border_delay_cv']={m:value for m in ('road','rail','water')}
    elif component:u['mode_time_cv'][component]=value
    original=ev.base.sample_capped_mean_one_lognormal
    zs=[];calls=[];normal_sha=hashlib.sha256()
    def observed(size,cv,cap_factor,rng):
        clone=copy.deepcopy(rng)
        z=clone.standard_normal(size)
        # Invoke the unchanged implementation with its own original RNG.
        result=original(size,cv,cap_factor,rng)
        require(cv>0,'Unexpected inactive CV in actual sampler call')
        sigma=math.sqrt(math.log1p(cv*cv))
        mu=-.5*sigma*sigma if cap_factor is None else ev.base.calibrated_capped_lognormal_mu(cv,cap_factor)
        expected=np.exp(mu+sigma*z)
        if cap_factor is not None:
            expected=np.minimum(expected,cap_factor)
            require(abs(ev.base.capped_lognormal_mean(mu,sigma,cap_factor)-1)<1e-12,'Capped population mean is not one')
        require(np.allclose(result,expected,rtol=2e-14,atol=0),'Sampler no longer uses the verified normal draws')
        require(canonical(rng.bit_generator.state)==canonical(clone.bit_generator.state),'RNG consumption differs')
        normal_sha.update(z.astype('<f8').tobytes())
        if normal_archive is not None:zs.append(z)
        calls.append(dict(size=size,cv=cv,cap=cap_factor,mu=mu,sigma=sigma))
        return result
    ev.base.sample_capped_mean_one_lognormal=observed
    try:
        scenario=ev.base.build_scenario_set(er.arcs,er.border,5000,seed,stochastic=True,
            border_event_definitions=ev.base.BORDER_EVENT_DEFINITIONS,
            **{k:u[k] for k in ('mode_time_cv','mode_time_max_factor','border_delay_cv','border_delay_max_factor','border_mean_source')})
    finally:ev.base.sample_capped_mean_one_lognormal=original
    keys=[['travel',list(k)] for k in sorted(scenario.travel_multiplier)]+[
        ['border',list(k)] for k in sorted(scenario.border_event_mean_h) if scenario.border_event_mean_h[k]>0]
    require(len(keys)==len(calls),'Random-draw entity mapping differs')
    if normal_archive is not None:
        p=Path(normal_archive);p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists():
            with p.open('xb') as f:np.savez_compressed(f,standard_normal=np.asarray(zs))
        else:
            with np.load(p,allow_pickle=False) as d:require(np.array_equal(d['standard_normal'],np.asarray(zs)),'Saved normal draws differ')
    return scenario,dict(seed=seed,standard_normal_sha256=normal_sha.hexdigest(),calls=len(calls),
        entities=keys,sampler_calls=calls,uncertainty=u,
        calibration='Original population-mean calibration under the fixed cap; no empirical mean rescaling')

def unchanged_components(np,baseline,current,component):
    require(baseline.arc_border_event==current.arc_border_event and baseline.border_event_mean_h==current.border_event_mean_h,
            'CV change modified event topology or means')
    for k,x in baseline.travel_multiplier.items():
        if component=='border' or k[2]!=component:require(np.array_equal(x,current.travel_multiplier[k]),'Unchanged travel component differs')
    if component!='border':
        require(all(np.array_equal(x,current.border_delay_h[k]) for k,x in baseline.border_delay_h.items()),'Unchanged border component differs')

def evaluate(np,ev,er,row):
    """Frozen plan evaluation plus existing whole-batch on-time probabilities."""
    b=ev.base
    if len(b._PATH_SCENARIO_CACHE)>256:b._PATH_SCENARIO_CACHE={}
    ind=er.restore(row)
    b.evaluate_individual(ind,er.batches,er.arcs,er.tt,er.wait_cost,er.wait_emission,
        node_hold_cost=er.hold,node_proc_cost=er.proc,carbon_tax_map=er.carbon,trans_map=er.trans_map,
        border_delay_map=er.border,theta_rm=er.theta,node_trans_cost=er.trans_cost)
    require(ev.decision_signature(ind)==row['decision_fingerprint'] and ind.feasible,'Decision/nominal feasibility changed')
    values=np.stack((ind.cost_s,ind.emission_s,ind.makespan_s))
    require(np.isfinite(values).all() and values.shape==(3,b.ACTIVE_SCENARIO_SET.size),'Invalid objective samples')
    q=np.asarray([b.empirical_ccp_quantile(v,.8) for v in values])
    require(np.allclose(q,ind.objectives,rtol=1e-12,atol=1e-8),'Not the original P80 aggregator')
    ontime=float(np.mean([ind.batch_on_time_prob[x.batch_id] for x in er.batches]))
    require(0<=ontime<=1,'Invalid whole-batch on-time probability')
    return q,ontime,values

def route_usage(er,scenario,row,base):
    quantities={b.batch_id:b.quantity for b in er.batches};total=sum(quantities.values())
    amounts={(definition,m):0. for definition in ('structural_crossing','positive_delay_event') for m in ('road','rail','water')}
    for block in row['decision']:
        for a in block['allocations']:
            if a['share']<=0:continue
            used={key:False for key in amounts}
            for x,y,m in zip(a['nodes'][:-1],a['nodes'][1:],a['modes']):
                k=(x,y,m);arc=er.arcs_lookup[k]
                if arc.is_border_arc and base._regions_differ(arc):used['structural_crossing',m]=True
                event=scenario.arc_border_event.get(k)
                if event is not None and scenario.border_event_mean_h[event]>0:used['positive_delay_event',m]=True
            for key,yes in used.items():
                if yes:amounts[key]+=quantities[int(block['batch_id'])]*float(a['share'])
    return {key:dict(teu=amount,total_teu=total,teu_percent=100*amount/total,plan_uses=amount>0) for key,amount in amounts.items()}
