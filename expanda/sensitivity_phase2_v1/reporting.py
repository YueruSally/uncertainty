"""Paired CV summaries and confidence representative/front summaries."""
from phase2_common import *
from statistics import mean,stdev
from collections import defaultdict

def destination(root,partial):
    p=root/(('preview_' if partial else 'reports_')+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'));p.mkdir();return p
def mean_sd(x):return mean(x),stdev(x) if len(x)>1 else None
def bootstrap(np,a,seed):
    a=np.asarray(a);require(a.shape==(2,3),'Expected 2 instances x 3 paired seeds')
    rng=np.random.default_rng(seed);ii=rng.integers(2,size=(50000,2));ss=rng.integers(3,size=(50000,2,3))
    draws=a[ii[:,:,None],ss].mean((1,2));return float(a.mean()),*map(float,np.quantile(draws,[.025,.975]))

def load_evaluation(path):
    x=read(path)
    for r in x['summaries']:require(digest(r['metadata'])==r['metadata_sha256'],'Summary cache changed')
    return x

def cv_report(root,p,indexes,partial):
    from evaluation import runtime
    np,ev,hv,full,inv,io=runtime();out=destination(root,partial);summaries=[];perrun=[];boundrows=[];planrows=[]
    for vi,v in enumerate(indexes):
        ownruns=[]
        for path in v['evaluations']:
            x=load_evaluation(path);metrics={r['decision']:r for r in x['summaries']}
            z=np.asarray([[r['P80_'+k] for k in ('cost','emission','makespan')] for r in metrics.values()]);lo=z.min(0);hi=z.max(0);span=np.where(hi>lo,hi-lo,1.)
            boundrows.append(dict(setting=v['tag'],instance=x['instance'],minimum=lo.tolist(),maximum=hi.tolist(),reference=[1.1]*3,divisor=1.331))
            for r in x['runs']:
                ids=[m['decision'] for m in x['memberships'] if (m['method'],m['seed'])==(r['method'],r['seed'])]
                zz=np.asarray([[metrics[k]['P80_'+obj] for obj in ('cost','emission','makespan')] for k in ids])
                h=float(hv(((zz-lo)/span).tolist(),(1.1,1.1,1.1)))/1.331
                row=dict(setting=v['tag'],instance=x['instance'],method=r['method'],seed=r['seed'],final_plans=len(ids),hv=h,
                    search_seconds=r['search_seconds'],actual_evaluations=r['actual_evaluations'],
                    **{k:mean(metrics[i][k] for i in ids) for k in ('P80_cost','P80_emission','P80_makespan','ontime_percent')})
                ownruns.append(row);perrun.append(row)
                for i in ids:planrows.append(dict(setting=v['tag'],instance=x['instance'],method=r['method'],seed=r['seed'],decision=i,
                    **{k:metrics[i][k] for k in ('P80_cost','P80_emission','P80_makespan','ontime_percent')}))
        idx={(r['instance'],r['seed'],r['method']):r for r in ownruns};names=sorted({r['instance'] for r in ownruns})
        ds=[]
        for name in names:
            bb=[idx[name,s,'BASE']['hv'] for s in SEEDS];require(min(bb)>0,'Zero paired baseline HV')
            ds.append([100*(idx[name,s,SL]['hv']-idx[name,s,'BASE']['hv'])/idx[name,s,'BASE']['hv'] for s in SEEDS])
        avg,low,high=bootstrap(np,ds,389600000+vi);r=dict(setting=v['tag'],paired_runs=6,shared_vs_BASE_percent=avg,ci95_low=low,ci95_high=high)
        for method,label in [('BASE','BASE'),(SL,'SL')]:
            rr=[x for x in ownruns if x['method']==method];r[label+'_mean_HV']=mean(x['hv'] for x in rr)
            r[label+'_search_seconds_mean'],r[label+'_search_seconds_sd']=mean_sd([x['search_seconds'] for x in rr])
            if method==SL:
                for k in ('P80_cost','P80_emission','P80_makespan','ontime_percent'):r['SL_'+k]=mean(x[k] for x in rr)
        summaries.append(r)
    csv_write(out/'SUMMARY.csv',summaries);csv_write(out/'PER_RUN.csv',perrun);csv_write(out/'PER_PLAN.csv',planrows);freeze(out/'HV_BOUNDS.json',boundrows)
    lines=['CV 第二阶段；CCP P80；冻结共享监督；仅使用最终解集的5,000独立场景复评。',
        '每行2实例×3种子；目标与准时率先在运行内对最终解等权平均，再对种子、实例等权平均。',
        'HV按每实例×CV设置共同边界，参考点(1.1,1.1,1.1)，除以1.331；不同CV行的HV绝对值不直接作跨CV比较。',
        'setting | SL vs BASE % | 95% CI | BASE HV | SL HV']
    lines += [f"{r['setting']} | {r['shared_vs_BASE_percent']:+.6f} | [{r['ci95_low']:+.6f},{r['ci95_high']:+.6f}] | {r['BASE_mean_HV']:.9f} | {r['SL_mean_HV']:.9f}" for r in summaries]
    if not partial:
        positive=sum(r['shared_vs_BASE_percent']>0 for r in summaries);above=sum(r['ci95_low']>0 for r in summaries)
        lines += [f'9种CV设置中，平均配对提升为正的有{positive}种，95%区间下限高于0的有{above}种。']
        base=summaries[0];largest=max(summaries[1:],key=lambda r:abs(r['shared_vs_BASE_percent']-base['shared_vs_BASE_percent']))
        lines += [f"按HV平均提升相对基准行的变化幅度，最大的是{largest['setting']}，变化{largest['shared_vs_BASE_percent']-base['shared_vs_BASE_percent']:+.6f}个百分点。",
            '该跨行变化同时包含重新搜索与对应CV下复评的差异；固定方案的纯评价变化见第一阶段。']
    (out/'REPORT.txt').write_text('\n'.join(lines)+'\n');freeze(out/'REPORT.json',dict(completed=not partial,partial=partial,settings=len(indexes),plan=p['sha256']))
    write(root/'LATEST_REPORT.json',dict(directory=str(out),partial=partial));print('\n'.join(lines),flush=True);return out

def representative_rows(indexes):
    rows=[];routes=[];times=[]
    for v in indexes:
        for path in v['evaluations']:
            x=load_evaluation(path);metrics={r['decision']:r for r in x['summaries']}
            for run in x['runs']:
                common=dict(combination=v['tag'],confidence_cost=v['confidence_vector'][0],confidence_emission=v['confidence_vector'][1],
                    confidence_time=v['confidence_vector'][2],configuration=x['configuration'],instance=x['instance'],seed=run['seed'])
                times.append(dict(common,search_seconds=run['search_seconds'],actual_evaluations=run['actual_evaluations'],final_plans=run['final_plans'],unique_final_plans=run['unique_final_plans']))
                for kind,key in run['selected'].items():
                    meta=read(metrics[key]['metadata']);rows.append(dict(common,selection=kind,decision=key,**meta['metrics']))
                    if kind=='compromise':routes.extend(dict(common,selection=kind,**r) for r in meta['routes'])
    return rows,routes,times

def grouped(rows,keys,values):
    groups=defaultdict(list)
    for r in rows:groups[tuple(r[k] for k in keys)].append(r)
    return [dict(zip(keys,key),**{'runs':len(rr)},**{k:mean(r[k] for r in rr) for k in values}) for key,rr in groups.items()]

def training_times(root,p,indexes):
    out=[]
    for v in indexes:
        model=read(Path(v['model'])/'BUNDLE.json')
        fit=model['training_seconds_this_invocation'];worker_collection=None;worker_fit=None
        if v['baseline']:
            # Timing sources from the immutable completed P80 protocol. No new training attributed.
            original=read(Path(p['parent'])/'COLLECTION_SUMMARY.json');require(original['trajectories']==144,'P80 collection timing panel differs')
            seconds=original['search_seconds']
        else:
            u=root/'variants'/v['tag'];markers=[read(f) for f in (u/'collection').glob('*/*/TASK_COMPLETE.json')]
            require(len(markers)==144,'New collection timing panel differs')
            runs=[read(f) for f in (u/'collection').glob('*/*/RUN_COMPLETE.json')]
            require(len(runs)==144,'Collection search timing panel differs')
            seconds=sum(r['optimisation_seconds'] for r in runs)
            worker_collection=sum(r['worker_seconds'] for r in markers);worker_fit=read(u/'shared_model/TASK_COMPLETE.json')['worker_seconds']
        out.append(dict(combination=v['tag'],collection_seconds=seconds,shared_fit_seconds=fit,training_total_seconds=seconds+fit,
            collection_worker_seconds=worker_collection,fit_worker_seconds=worker_fit,
            independent_training_repeats=1,training_sd=None,reused_model=v['baseline'],
            timing_definition='Sum of saved collection optimisation_seconds + shared BUNDLE fit time, same fields for baseline/new; excludes independent SL/PPO; parallel elapsed times recorded separately'))
    return out

def confidence_report(root,p,indexes,partial):
    out=destination(root,partial);rows,route,times=representative_rows(indexes);metrics=[k for k in rows[0] if k.startswith(('mean_','max_','P80_','P90_'))]+['ontime_percent','split_batch_fraction']
    summary=grouped(rows,['combination','configuration','selection'],metrics)
    csv_write(out/'REPRESENTATIVES_PER_RUN.csv',rows);csv_write(out/'REPRESENTATIVES_SUMMARY.csv',summary)
    csv_write(out/'ROUTES_PER_RUN.csv',route);csv_write(out/'ROUTES_SUMMARY.csv',grouped(route,['combination','configuration','selection','metric','item'],['value']))
    csv_write(out/'SEARCH_TIMES_PER_RUN.csv',times);csv_write(out/'TRAINING_TIMES.csv',training_times(root,p,indexes))
    grouped_times=[]
    for v in indexes:
        for cfg in CONFIGS:
            tt=[r['search_seconds'] for r in times if r['combination']==v['tag'] and r['configuration']==cfg]
            m,s=mean_sd(tt);grouped_times.append(dict(combination=v['tag'],configuration=cfg,runs=len(tt),mean_seconds=m,sd_seconds=s))
    csv_write(out/'SEARCH_TIMES_SUMMARY.csv',grouped_times)
    from confidence_analysis import plots,robust_efficiency,conditional_effects
    plots(out,indexes,p)
    if not partial:
        robust_efficiency(root,out,indexes,p);effectlines=conditional_effects(out,summary)
    else:effectlines=['部分组合已完成；其余组合仍在运行，不据此推断全网格趋势。']
    lines=[f"置信水平实验：已完成{len(indexes)}/27种组合；主方法共享监督 SL；P80最终门控固定。",
        '每配置2实例×3种子，所有组合共享每实例同一组5,000个独立场景。',
        '代表方案仅按各自优化目标选择；输出均值、P80、P90和整批准时率。训练仅1个随机种子，训练时间标准差留空。']+effectlines
    (out/'REPORT.txt').write_text('\n'.join(lines)+'\n');freeze(out/'REPORT.json',dict(completed=not partial,partial=partial,combinations=len(indexes),plan=p['sha256']))
    write(root/'LATEST_REPORT.json',dict(directory=str(out),partial=partial));print('\n'.join(lines),flush=True);return out
