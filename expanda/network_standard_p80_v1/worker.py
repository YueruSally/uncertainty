"""Unchanged standard kernel, coupled network paths and optimization scenarios."""
from addon import *
from kernel import make_solver, dominates
import platform
import socket
import time


def search(root, plan, task):
    from worker08 import runtime, network_hooks
    p=runtime();p.torch.set_num_threads(1)
    e,out=task['entry'],Path(task['folder'])
    require(task in plan['tasks'] and root in out.parents,'Unscheduled task')
    require(read(root/'instances'/(e['instance_id']+'.json'))==e,'Instance copy changed')
    require((p.base.CROSSOVER_RATE,p.base.MUTATION_RATE)==(.9,.15),'Probability defaults differ')
    stats={}
    def factory(*args,**kwargs):
        return p.BudgetController(*args,settings=plan['settings'],arm='BASE',learned=None,**kwargs)
    priors,counts=network_hooks(p,e,plan['network_profile'])
    priors.update({k:getattr(p.base,k) for k in ('run_nsga2','dominates')})
    normpath=EXP/'formal_icm_s0_v1/assets/reward_normalization.json'
    normalizer=p.legacy_learning.normalizer(read(normpath))
    p.base.run_nsga2=make_solver(p.base,plan['protocol'],stats)
    p.base.dominates=dominates
    begin=time.monotonic()
    try:
        r=p.run_episode(Path(e['workbook']),root/'instances'/(e['instance_id']+'.json'),out,None,normalizer,
            algorithm_seed=task['seed'],evaluation_budget=5000,pop_size=250,generations=1000000,
            evaluation_mode='ccp',component='BASE',scenario_count=100,ccp_confidence=.8,
            uncertainty_profile='transport_border_saa_v1',inference_controller_factories={'BASE':factory},
            method_override=METHOD)
    finally:
        for k,v in priors.items():setattr(p.base,k,v)
    cfg=read(out/'configuration.json');front=read(out/'final_feasible_nondominated.json')
    require(r['completed'] and r['real_objective_evaluation_count']==5000 and
            r['hidden_candidate_objective_evaluations']==0,'Budget/hidden evaluations differ')
    require(counts==dict(paths=1,scenarios=1,options=1),'Saved network inputs not used exactly once')
    require(all(r['selection'][k]['calls']==0 for k in 'ICM'),'ICM unexpectedly active')
    require(cfg['alpha']==.8 and cfg['training_size']==100 and cfg['seeds']['training']==e['ccp100_seed'],
            'Incorrect alpha/scenario seed')
    expected=plan['expected_optimization'][e['instance_id']]
    require(cfg['scenario_digest']==expected['scenario_digest'] and cfg['uncertainty']==expected['uncertainty'],
            'Optimization draws/settings differ from original network panel')
    inv=load('network_standard_front_validation',EXP/'final_front_oos_hv_v1/inventory.py')
    for row in front:inv.validate_decision(row,e)
    points=[inv.vector(row) for row in front]
    r.update(instance=e['instance_id'],configuration=e['configuration'],network=e['network'],
        instance_digest=e['instance_digest'],seed=task['seed'],arm=METHOD,alpha=.8,phase='evaluation',
        stochastic=False,enabled_components=[],model_loaded=False,scenario_digest=cfg['scenario_digest'],
        final_front_raw=points,final_solutions_sha256=digest(out/'final_feasible_nondominated.json'),
        budget_fronts=[dict(evaluation=5000,actual_evaluations=5000,front_raw=points)],
        standard_kernel=stats,network_input_hook_counts=counts,commit=plan['commit'],parent_commit=plan['parent_commit'],
        task_sha256=canonical(task),plan_sha256=plan['sha256'],hostname=socket.gethostname(),
        python=platform.python_version(),numpy=p.np.__version__,worker_wall_seconds=time.monotonic()-begin,
        empty_feasible_front=(not front),diagnostic_normalization_sha256=digest(normpath),diagnostic_hv_not_reported=True,
        environment=dict(cpu_count=os.cpu_count(),nice=os.getpriority(os.PRIO_PROCESS,0),
                         threads={k:os.environ.get(k) for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')}))
    write(out/'RUN_COMPLETE.json',r);seal_job(task)
