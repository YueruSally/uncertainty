"""Six-row results, independent bounds per network/configuration, paired intervals."""
from network_common import *
from statistics import mean,stdev


def bootstrap(np, rows, key, seed):
    """Same 50,000 instance-then-paired-seed bootstrap as the P80 main report."""
    instances=sorted({r['pair_instance'] for r in rows})
    require(len(instances)==2,'Expected two instances')
    values=np.asarray([[r[key] for r in sorted(rows,key=lambda x:x['seed']) if r['pair_instance']==i] for i in instances])
    require(values.shape==(2,3) and np.isfinite(values).all(),'Incomplete paired panel')
    rng=np.random.default_rng(seed)
    ii=rng.integers(0,2,size=(50000,2));ss=rng.integers(0,3,size=(50000,2,3))
    estimates=values[ii[:,:,None],ss].mean(axis=(1,2))
    return np.quantile(estimates,[.025,.975]).tolist()


def report(root,plan,manifest,np,hv_fn,load_pack):
    dest=root/'results';dest.mkdir(exist_ok=True)
    groups=manifest['groups'];packets={};packs={};bounds={};per_run=[];counts=[];pairs=[];summaries=[]
    for g in groups:
        folder=Path(g['folder']);packet=read(folder/'INPUTS.json');packets[g['instance']]=packet
        packs[g['instance']]={n:load_pack(folder,packet,'fresh_'+str(n)) for n in SIZES}
    for cfg,k in CONFIGS:
        for net in ('small','large'):
            selected=[g for g in groups if g['report_bounds_unit']==net+'/'+cfg]
            require(len(selected)==2,'Wrong network/configuration group')
            vectors=np.concatenate([packs[g['instance']][n]['quantiles'] for g in selected for n in SIZES],axis=0)
            require(np.isfinite(vectors).all(),'Nonfinite objective values')
            bounds[net+'/'+cfg]=dict(minimum=vectors.min(axis=0).tolist(),maximum=vectors.max(axis=0).tolist(),
                reference=[1.1]*3,hv_divisor=1.331,instances=[g['instance'] for g in selected],
                scope='Both methods, both instances, all three search seeds, all final decisions, fresh 100/1000/5000')
    freeze(dest/'NETWORK_CONFIGURATION_BOUNDS.json',bounds)
    for g in groups:
        packet=packets[g['instance']];bnd=bounds[g['report_bounds_unit']]
        lo,hi=np.asarray(bnd['minimum']),np.asarray(bnd['maximum']);span=np.where(hi>lo,hi-lo,1.)
        byid={r['exact_decision_id']:i for i,r in enumerate(packet['decisions'])}
        for r in packet['source_runs']:
            ids=[byid[v['exact_decision_id']] for v in packet['memberships'] if (v['method'],v['seed'])==(r['method'],r['seed'])]
            require(len(ids)==r['final_solutions'],'Final front membership count differs')
            saved=read(r['run_path']);seconds=float(saved['optimisation_seconds'])
            common=dict(configuration=r['configuration'],network=r['network'],instance=r['instance'],
                pair_instance=packet['instance']['pair_id'],method=r['method'],seed=r['seed'],
                actual_evaluations=r['actual_evaluations'],final_solutions=len(ids),search_seconds=seconds)
            counts.append(common)
            for n in SIZES:
                a=packs[g['instance']][n];z=(a['quantiles'][ids]-lo)/span
                require(np.isfinite(z).all() and (z>=-1e-10).all() and (z<=1+1e-10).all(),'Bounds do not cover all fresh objectives')
                value=float(hv_fn(z.tolist(),[1.1]*3)/1.331)
                require(0<=value<=1+1e-10,'Invalid HV')
                per_run.append(dict(**common,evaluation_scenarios=n,hv=value,bounds_unit=g['report_bounds_unit'],
                                    reevaluated_infeasible=int((~a['feasible'][ids]).sum())))
    require(len(per_run)==216 and len(counts)==72,'Incomplete final report')
    csv_frozen(dest/'PER_RUN_HV.csv',per_run);csv_frozen(dest/'SEARCH_COUNTS_AND_TIME.csv',counts)
    for ci,(cfg,k) in enumerate(CONFIGS):
        for ni,net in enumerate(('small','large')):
            part=[r for r in per_run if (r['configuration'],r['network'])==(cfg,net)]
            timebase=[r['search_seconds'] for r in counts if (r['configuration'],r['network'],r['method'])==(cfg,net,'BASE')]
            timeshared=[r['search_seconds'] for r in counts if (r['configuration'],r['network'],r['method'])==(cfg,net,SHARED)]
            row=dict(configuration=cfg,batches=k,window_multiplier=1.,network=net,instances=2,seeds_per_instance=3,runs_per_method=6)
            for n in SIZES:
                b={(r['pair_instance'],r['seed']):r for r in part if r['evaluation_scenarios']==n and r['method']=='BASE'}
                a={(r['pair_instance'],r['seed']):r for r in part if r['evaluation_scenarios']==n and r['method']==SHARED}
                require(set(a)==set(b) and len(a)==6,'Missing comparison pair')
                pp=[]
                for key in sorted(a):
                    require(b[key]['hv']>0,'Zero Base HV; cannot report relative improvement')
                    pp.append(dict(configuration=cfg,network=net,pair_instance=key[0],seed=key[1],
                        evaluation_scenarios=n,base_hv=b[key]['hv'],shared_hv=a[key]['hv'],
                        improvement_percent=100*(a[key]['hv']-b[key]['hv'])/b[key]['hv']))
                # With exactly 2 instances x 3 seeds this equals seed -> instance averaging.
                low,high=bootstrap(np,pp,'improvement_percent',486800000+ci*100+ni*10+SIZES.index(n))
                row.update({f'base_hv_{n}':mean(x['base_hv'] for x in pp),f'shared_hv_{n}':mean(x['shared_hv'] for x in pp),
                    f'improvement_percent_{n}':mean(x['improvement_percent'] for x in pp),
                    f'ci95_low_{n}':low,f'ci95_high_{n}':high})
                pairs.extend(pp)
            row.update(base_search_mean_s=mean(timebase),base_search_sd_s=stdev(timebase),
                       shared_search_mean_s=mean(timeshared),shared_search_sd_s=stdev(timeshared),
                       time_ratio_shared_to_base=mean(timeshared)/mean(timebase))
            summaries.append(row)
    csv_frozen(dest/'PAIRED_IMPROVEMENTS.csv',pairs);csv_frozen(dest/'SUMMARY.csv',summaries)
    lines=['α=0.8 网络规模实验；每配置2实例×3种子；每方法每网络6次搜索。',
           '100/1000/5000是独立复评场景数，三列均使用同一次完整搜索的最终解集。',
           '每个网络×配置单独定界；两网络绝对HV不可直接比较。参考点(1.1,1.1,1.1)，HV已除以1.331。',
           '95%区间：配置内重抽实例，再实例内重抽配对种子，共50000次；搜索时间不含一次性准备/独立复评。',
           '配置 | 网络 | 场景数 | Base HV | Shared HV | 配对提升% [95%区间] | Base秒 | Shared秒 | 时间比']
    for r in summaries:
        for n in SIZES:
            lines.append(f"{r['configuration']} | {r['network']} | {n} | {r[f'base_hv_{n}']:.6f} | {r[f'shared_hv_{n}']:.6f} | "
                f"{r[f'improvement_percent_{n}']:+.2f} [{r[f'ci95_low_{n}']:+.2f}, {r[f'ci95_high_{n}']:+.2f}] | "
                f"{r['base_search_mean_s']:.2f} ± {r['base_search_sd_s']:.2f} | {r['shared_search_mean_s']:.2f} ± {r['shared_search_sd_s']:.2f} | {r['time_ratio_shared_to_base']:.2f}")
    text='\n'.join(lines)+'\n';rp=dest/'REPORT.txt'
    if rp.exists():require(rp.read_text()==text,'Report changed')
    else:rp.write_text(text,encoding='utf-8')
    notes=[]
    small=[r for r in summaries if r['network']=='small'];large=[r for r in summaries if r['network']=='large']
    notes.append('5,000个独立场景下，小网络共享监督相对改进版NSGA-II：'+
        '；'.join(f"{r['configuration']} {r['improvement_percent_5000']:+.2f}%（95%区间[{r['ci95_low_5000']:+.2f}, {r['ci95_high_5000']:+.2f}]）" for r in small)+'。')
    notes.append('小网络中区间下界高于零的配置为'+('、'.join(r['configuration'] for r in small if r['ci95_low_5000']>0) or '无')+'；区间包含零的配置不据此宣称确定的正收益。')
    notes.append('按20、30、50批顺序，大网络对应提升为'+ '、'.join(f"{r['improvement_percent_5000']:+.2f}%" for r in large)+'，规模变化以这三组实际值报告。')
    notes.append('共享监督与基准的平均搜索时间比分别为：'+ '；'.join(f"{r['configuration']}/{r['network']} {r['time_ratio_shared_to_base']:.2f}倍" for r in summaries)+'。')
    freeze(dest/'SUMMARY_CN.json',dict(sentences=notes))
    freeze(dest/'REPORT.json',dict(completed=True,alpha=.8,plan_sha256=plan['sha256'],commit=plan['commit'],
        runs=72,hv_records=216,normalisation=plan['normalisation_scope'],
        source_files_unchanged=True,bootstrap=plan['confidence_intervals'],training_updates=0))
    freeze(root/'RESULT_LOCATION.json',dict(directory=str(dest),files={str(p):digest(p) for p in dest.iterdir() if p.is_file()}))
    print(text,flush=True)
    for note in notes:print(note,flush=True)
    return dest
