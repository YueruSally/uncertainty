"""Three-method HV union, with explicit comparator and separate runtime costs."""
from addon import *
import csv
from statistics import mean, stdev
from network_report import bootstrap as paired_bootstrap

LABELS={METHOD:'基础 NSGA-II','BASE':'改进版 NSGA-II',SHARED:'共享监督 ICM'}
COMPARISONS=(('BASE',METHOD),(SHARED,METHOD),(SHARED,'BASE'))


def relative(a,b):return 100*(a-b)/b if b>0 else None


def interval(np,rows,key,seed):
    return [None,None] if any(r[key] is None for r in rows) else paired_bootstrap(np,rows,key,seed)


def fmt(v,digits=2,sign=False):
    return '—' if v is None else format(v,('+' if sign else '')+'.'+str(digits)+'f')


def hv_value(np,hv_fn,points,b):
    if len(points)==0:return 0.
    lo,hi=np.asarray(b['minimum']),np.asarray(b['maximum']);span=np.where(hi>lo,hi-lo,1.)
    z=(points-lo)/span
    require(np.isfinite(z).all() and (z>=-1e-10).all() and (z<=1+1e-10).all(),'Bounds do not cover objectives')
    result=float(hv_fn(z.tolist(),[1.1]*3)/1.331)
    require(0<=result<=1+1e-10,'Invalid HV');return result


def report(root,plan,merged,np,hv_fn,load_pack):
    if (root/'RESULT_LOCATION.json').exists():
        loc=read(root/'RESULT_LOCATION.json');verify(loc['files']);return Path(loc['directory'])
    dest=root/'results';dest.mkdir(exist_ok=True)
    arrays={};bounds={};runs=[];times=[];reproduction=[];changes=[]
    oldroot=Path(plan['old_results']);oldbounds=read(oldroot/'NETWORK_CONFIGURATION_BOUNDS.json')
    with (oldroot/'PER_RUN_HV.csv').open(encoding='utf-8-sig',newline='') as f:
        oldrows=list(csv.DictReader(f))
    key=lambda r:(r['instance'],r['method'],int(r['seed']),int(r['evaluation_scenarios']))
    oldindex={key(r):float(r['hv']) for r in oldrows}
    require(len(oldindex)==len(oldrows)==216,'Original HV panel incomplete')
    for item in merged:
        for kind in ('old','new'):
            g=item['old_group' if kind=='old' else 'group'];p=item[kind]
            arrays[g['instance'],kind]={n:load_pack(Path(g['folder']),p,'fresh_'+str(n)) if p['decisions'] else
                dict(quantiles=np.empty((0,3)),feasible=np.empty(0,dtype=bool)) for n in SIZES}
    for cfg,k in CONFIGS:
        for net in ('small','large'):
            unit=net+'/'+cfg;selected=[x for x in merged if x['group']['report_bounds_unit']==unit]
            require(len(selected)==2,'Expected two instances per bounds unit')
            vectors=np.concatenate([arrays[x['group']['instance'],kind][n]['quantiles']
                for x in selected for kind in ('old','new') for n in SIZES],axis=0)
            require(len(vectors)>0 and np.isfinite(vectors).all(),'No finite objectives for bounds')
            bounds[unit]=dict(minimum=vectors.min(axis=0).tolist(),maximum=vectors.max(axis=0).tolist(),
                reference=[1.1]*3,hv_divisor=1.331,methods=list(METHODS),
                instances=[x['group']['instance'] for x in selected],
                scope='All 3 methods, 2 instances, 3 seeds and fresh100/1000/5000 P80 objectives')
    for item in merged:
        group=item['group'];unit=group['report_bounds_unit']
        for kind in ('old','new'):
            p=item[kind];idx={d['exact_decision_id']:i for i,d in enumerate(p['decisions'])}
            for run in p['source_runs']:
                ids=[idx[m['exact_decision_id']] for m in p['memberships'] if
                     (m['method'],m['seed'])==(run['method'],run['seed'])]
                require(len(ids)==run['final_solutions'],'Final membership count differs')
                saved=read(run['run_path'])
                common=dict(configuration=run['configuration'],network=run['network'],instance=run['instance'],
                    pair_instance=p['instance']['pair_id'],method=run['method'],method_label=LABELS[run['method']],
                    seed=run['seed'],final_solutions=len(ids),actual_search_evaluations=run['actual_evaluations'],
                    search_seconds=float(saved['optimisation_seconds']))
                times.append(common)
                for n in SIZES:
                    a=arrays[group['instance'],kind][n];points=a['quantiles'][ids]
                    row=dict(**common,evaluation_scenarios=n,scenario_group='fresh_'+str(n),
                        hv=hv_value(np,hv_fn,points,bounds[unit]),bounds_unit=unit,
                        reevaluated_infeasible=int((~a['feasible'][ids]).sum()))
                    runs.append(row)
                    if kind=='old':
                        reproduced=hv_value(np,hv_fn,points,oldbounds[unit]);old=oldindex[key(row)]
                        error=abs(reproduced-old)
                        require(error<=1e-10,'Original HV not reproduced: '+str(key(row)))
                        reproduction.append(dict(instance=row['instance'],method=row['method'],seed=row['seed'],
                            evaluation_scenarios=n,original_hv=old,reproduced_hv=reproduced,absolute_error=error))
                        changes.append(dict(**row,old_bounds_hv=old,new_union_hv=row['hv'],
                                            hv_change_from_bounds_only=row['hv']-old))
    require(len(times)==108 and len(runs)==324 and len(reproduction)==216,'Incomplete merged panel')
    index={key(r):r for r in runs};require(len(index)==324,'Duplicate run key')
    pairs=[];summaries=[];wide=[]
    for ci,(cfg,k) in enumerate(CONFIGS):
        for ni,net in enumerate(('small','large')):
            part=[r for r in runs if (r['configuration'],r['network'])==(cfg,net)]
            runtime={m:[r['search_seconds'] for r in times if
                         (r['configuration'],r['network'],r['method'])==(cfg,net,m)] for m in METHODS}
            require(all(len(ts)==6 for ts in runtime.values()),'Incomplete timing panel')
            for si,n in enumerate(SIZES):
                row=dict(configuration=cfg,batches=k,window_multiplier=1.,network=net,evaluation_scenarios=n,
                         runs_per_method=6)
                for m,prefix in ((METHOD,'standard'),('BASE','adapted'),(SHARED,'shared')):
                    a=[r for r in part if r['method']==m and r['evaluation_scenarios']==n]
                    require(len(a)==6,'Expected six HVs per method')
                    row.update({prefix+'_mean_hv':mean(r['hv'] for r in a),prefix+'_runtime_mean_s':mean(runtime[m]),
                                prefix+'_runtime_sd_s':stdev(runtime[m])})
                for di,(method,ref) in enumerate(COMPARISONS):
                    a=[r for r in part if r['method']==method and r['evaluation_scenarios']==n];pp=[]
                    for r in a:
                        b=index[r['instance'],ref,r['seed'],n];d=r['hv']-b['hv']
                        pp.append(dict(configuration=cfg,network=net,pair_instance=r['pair_instance'],
                            instance=r['instance'],seed=r['seed'],evaluation_scenarios=n,
                            method=method,reference_method=ref,hv=r['hv'],reference_hv=b['hv'],
                            relative_percent=relative(r['hv'],b['hv']),hv_difference=d,
                            wtl='W' if d>WTL_TOL else 'L' if d< -WTL_TOL else 'T'))
                    seed=plan['bootstrap']['seed']+ci*1000+ni*100+si*10+di
                    low,high=interval(np,pp,'relative_percent',seed)
                    dlo,dhi=interval(np,pp,'hv_difference',seed)
                    value=None if any(r['relative_percent'] is None for r in pp) else mean(r['relative_percent'] for r in pp)
                    summary=dict(configuration=cfg,batches=k,network=net,evaluation_scenarios=n,
                        method=method,method_label=LABELS[method],reference_method=ref,reference_label=LABELS[ref],pairs=6,
                        mean_hv=mean(r['hv'] for r in pp),reference_mean_hv=mean(r['reference_hv'] for r in pp),
                        mean_relative_percent=value,ci95_low=low,ci95_high=high,
                        mean_hv_difference=mean(r['hv_difference'] for r in pp),hv_difference_ci95_low=dlo,hv_difference_ci95_high=dhi,
                        undefined_relative_pairs=sum(r['relative_percent'] is None for r in pp),
                        W=sum(r['wtl']=='W' for r in pp),T=sum(r['wtl']=='T' for r in pp),L=sum(r['wtl']=='L' for r in pp),
                        wtl_absolute_tolerance=WTL_TOL,runtime_mean_s=mean(runtime[method]),runtime_sd_s=stdev(runtime[method]),
                        reference_runtime_mean_s=mean(runtime[ref]),reference_runtime_sd_s=stdev(runtime[ref]),
                        runtime_ratio=mean(runtime[method])/mean(runtime[ref]),bootstrap_seed=seed)
                    pairs.extend(pp);summaries.append(summary)
                    prefix=('adapted_vs_standard','shared_vs_standard','shared_vs_adapted')[di]
                    for field in ('mean_relative_percent','ci95_low','ci95_high','W','T','L','runtime_ratio','undefined_relative_pairs'):
                        row[prefix+'_'+field]=summary[field]
                wide.append(row)
    freeze(dest/'NETWORK_CONFIGURATION_BOUNDS.json',bounds)
    csv_frozen(dest/'PER_RUN_HV.csv',runs);csv_frozen(dest/'SEARCH_COUNTS_AND_TIME.csv',times)
    csv_frozen(dest/'SOURCE_HV_REPRODUCTION.csv',reproduction);csv_frozen(dest/'OLD_NEW_HV.csv',changes)
    csv_frozen(dest/'PAIRED_COMPARISONS.csv',pairs);csv_frozen(dest/'ALL_COMPARISONS.csv',summaries)
    csv_frozen(dest/'SUMMARY.csv',wide)
    for ref,name in ((METHOD,'VERSUS_STANDARD.csv'),('BASE','VERSUS_ADAPTED.csv')):
        csv_frozen(dest/name,[r for r in summaries if r['reference_method']==ref])
    for n in SIZES:csv_frozen(dest/f'RESULTS_{n}.csv',[r for r in summaries if r['evaluation_scenarios']==n])
    lines=['α=0.8；S0/S7/S10=20/30/50批，窗口1.0；每网络每方法每配置2实例×3种子。',
        '仅新增基础NSGA-II的36次搜索；改进版与共享监督的72次搜索和旧复评目标值复用。',
        '100/1000/5000为独立复评场景数；使用同一次完整搜索的最终解集、原样保存的公共场景。',
        '三方法共同边界按网络×配置设置；两网络绝对HV不可直接比较。参考点(1.1,1.1,1.1)，HV已除以1.331。',
        '提升=先算每对相对变化，再对种子和实例平均；不是平均HV之比。',
        '95%区间：重抽实例，再实例内重抽配对种子，50000次；W/T/L按归一化HV绝对差±0.01。',
        '时间为完整搜索秒数（均值±样本标准差），不含输入准备和独立复评；复用方法时间保持原值。',
        '若参照HV=0，相对提升和区间留空，不删除运行；另报绝对HV差区间和W/T/L。',
        '配置 | 网络 | 场景数 | 基础HV | 改进HV | SL HV | 基础秒 | 改进秒 | SL秒']
    for r in wide:
        lines.append(' | '.join([r['configuration'],r['network'],str(r['evaluation_scenarios'])]+
            [fmt(r[m+'_mean_hv'],6) for m in ('standard','adapted','shared')]+
            [fmt(r[m+'_runtime_mean_s'])+' ± '+fmt(r[m+'_runtime_sd_s']) for m in ('standard','adapted','shared')]))
    lines+=['','配置 | 网络 | 场景数 | 方法 − 参照 | 配对提升% [95%区间] | W/T/L | 时间比']
    for r in summaries:
        lines.append(' | '.join([r['configuration'],r['network'],str(r['evaluation_scenarios']),
            r['method_label']+' − '+r['reference_label'],
            f"{fmt(r['mean_relative_percent'],sign=True)} [{fmt(r['ci95_low'],sign=True)}, {fmt(r['ci95_high'],sign=True)}]",
            f"{r['W']}/{r['T']}/{r['L']}",fmt(r['runtime_ratio'])]))
    text='\n'.join(lines)+'\n';rp=dest/'REPORT.txt'
    if rp.exists():require(rp.read_text()==text,'Report changed')
    else:rp.write_text(text,encoding='utf-8')
    freeze(dest/'REPORT.json',dict(completed=True,alpha=.8,commit=plan['commit'],parent_commit=plan['parent_commit'],
        plan_sha256=plan['sha256'],new_searches=36,reused_searches=72,searches=108,hv_records=324,
        old_hv_reproduction_max_error=max(r['absolute_error'] for r in reproduction),
        wtl_absolute_tolerance=WTL_TOL,bootstrap=plan['bootstrap'],normalisation=plan['normalisation_scope'],
        all_old_results_unchanged=True,training_updates=0))
    freeze(root/'RESULT_LOCATION.json',dict(directory=str(dest),files={str(f):digest(f) for f in dest.iterdir() if f.is_file()}))
    print(text,flush=True);return dest
