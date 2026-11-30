"""Cross-combination sample-wise nondominance and requested equal-level figures."""
from phase2_common import *
from collections import defaultdict
from statistics import mean
import numpy as np
import shutil

def sweep(order,ranks,points,nranks):
    tree=np.full(nranks+1,np.inf);keep=np.zeros(len(order),dtype=np.bool_);i=0
    while i<len(order):
        a=order[i];j=i+1
        while j<len(order) and points[order[j],0]==points[a,0] and points[order[j],1]==points[a,1] and points[order[j],2]==points[a,2]:j+=1
        r=ranks[a]+1;k=r;best=np.inf
        while k>0:
            best=min(best,tree[k]);k-=k&-k
        if best>points[a,2]:
            for q in range(i,j):keep[order[q]]=True
        while r<=nranks:
            tree[r]=min(tree[r],points[a,2]);r+=r&-r
        i=j
    return keep

def nondominated(points,kernel=sweep):
    require(points.ndim==2 and points.shape[1]==3 and np.isfinite(points).all(),'Invalid ND input')
    order=np.lexsort((points[:,2],points[:,1],points[:,0]));ys=np.unique(points[:,1]);ranks=np.searchsorted(ys,points[:,1])
    return kernel(order,ranks,points,len(ys))

def robust_efficiency(root,out,indexes,p):
    require(len(indexes)==27,'Robust-efficiency comparison requires all 27 combinations')
    kernel=sweep;accelerator='python_exact_fenwick'
    accelerator_note=None
    try:
        from numba import njit
        compiled=njit(cache=False)(sweep)
        probe=np.array([[1.,2.,3.],[1.,2.,3.],[2.,3.,4.],[.5,4.,2.]])
        compiled_probe=nondominated(probe,compiled)
    except Exception as exc:
        accelerator_note=type(exc).__name__+': '+str(exc)
    else:
        require(np.array_equal(nondominated(probe),compiled_probe),'Compiled ND mismatch')
        kernel=compiled;accelerator='numba_exact_fenwick'
    packets={v['tag']:{read(f)['instance']:read(f) for f in v['evaluations']} for v in indexes};results=[]
    work=root/'robust_efficiency';work.mkdir(exist_ok=True)
    for e in p['entries']:
        name=e['instance_id']
        for seed in SEEDS:
            path=work/(name+f'_{seed}.json');identity=dict(plan=p['sha256'],instance=name,seed=seed,combinations=[v['tag'] for v in indexes])
            if path.exists():
                r=read(path);require(r['identity']==identity,'Cached robustness identity differs');results.extend(r['rows']);continue
            ids={};own={};scenario_ids=set()
            for v in indexes:
                x=packets[v['tag']][name];scenario_ids.add(x['scenario_digest'])
                metas={r['decision']:r for r in x['summaries']}
                own[v['tag']]=sorted({m['decision'] for m in x['memberships'] if m['seed']==seed})
                for key in own[v['tag']]:ids[key]=metas[key]
            require(len(scenario_ids)==1,'Combinations do not use common scenarios')
            keys=sorted(ids);positions={k:i for i,k in enumerate(keys)}
            require(shutil.disk_usage(work).free>len(keys)*3*5000*8+1024**3,'Insufficient space for temporary robustness array')
            mmap=work/(name+f'_{seed}.working.npy');samples=np.lib.format.open_memmap(mmap,mode='w+',dtype='float64',shape=(len(keys),3,5000))
            for i,key in enumerate(keys):
                meta=read(ids[key]['metadata']);require(digest(meta['npz_path'])==meta['npz_sha256'],'Raw objectives changed')
                with np.load(meta['npz_path'],allow_pickle=False) as d:samples[i]=d['objectives']
            samples.flush();ever=np.zeros(len(keys),dtype=bool);start=time.monotonic();last=start
            for j in range(5000):
                ever |= nondominated(samples[:,:,j],kernel)
                now=time.monotonic()
                if now-last>15 or j==4999:
                    status(root,'robust_efficiency_27_combinations',instance=name,seed=seed,done=j+1,total=5000,
                        unique_union_plans=len(keys),accelerator=accelerator,
                        estimated_remaining_stage_hours=(now-start)/(j+1)*(4999-j)/3600);last=now
            rows=[dict(combination=v['tag'],configuration=e['configuration'],instance=name,seed=seed,
                unique_plans=len(own[v['tag']]),robust_efficient_count=sum(bool(ever[positions[k]]) for k in own[v['tag']]),
                robust_efficient_fraction=float(np.mean([ever[positions[k]] for k in own[v['tag']]]))) for v in indexes]
            freeze(path,dict(identity=identity,rows=rows,scenario_count=5000,union_plans=len(keys),
                robust_decision_ids=[k for k,i in positions.items() if ever[i]],accelerator=accelerator,accelerator_note=accelerator_note))
            results.extend(rows);del samples;mmap.unlink() # Only this task's disposable mmap; permanent raw arrays remain.
    csv_write(out/'ROBUST_EFFICIENCY_PER_RUN.csv',results)
    grouped=[]
    for v in indexes:
        for cfg in CONFIGS:
            rr=[r for r in results if r['combination']==v['tag'] and r['configuration']==cfg]
            grouped.append(dict(combination=v['tag'],configuration=cfg,runs=len(rr),
                mean_robust_efficient_count=mean(r['robust_efficient_count'] for r in rr),
                mean_fraction=mean(r['robust_efficient_fraction'] for r in rr),
                total_count=sum(r['robust_efficient_count'] for r in rr),total_unique_plan_occurrences=sum(r['unique_plans'] for r in rr)))
    csv_write(out/'ROBUST_EFFICIENCY_SUMMARY.csv',grouped)

def plots(out,indexes,p):
    required=['a50_50_50','a80_80_80','a100_100_100'];vv={v['tag']:v for v in indexes}
    if not all(k in vv for k in required):return
    os.environ.setdefault('MPLCONFIGDIR',str(out.parent/'.mplconfig'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    name=min(e['instance_id'] for e in p['entries'] if e['configuration']=='S0');seed=SEEDS[0]
    colors=['#2a73b8','#df8f21','#32975b'];labels=['(0.5, 0.5, 0.5)','(0.8, 0.8, 0.8)','(1, 1, 1)'];fronts=[];boxes=[];evidence=[]
    for k in required:
        x=next(read(f) for f in vv[k]['evaluations'] if read(f)['instance']==name);metas={r['decision']:r for r in x['summaries']}
        ids=sorted({m['decision'] for m in x['memberships'] if m['seed']==seed})
        fronts.append(np.array([[metas[key]['mean_'+o] for o in ('cost','emission','makespan')] for key in ids]))
        run=next(r for r in x['runs'] if r['seed']==seed);key=run['selected']['compromise'];meta=read(metas[key]['metadata'])
        require(digest(meta['npz_path'])==meta['npz_sha256'],'Plot raw samples changed')
        with np.load(meta['npz_path'],allow_pickle=False) as d:boxes.append(d['objectives'].copy())
        evidence.append(dict(combination=k,instance=name,seed=seed,compromise_decision=key,raw_source=meta['npz_path']))
    plt.rcParams.update({'font.size':10,'savefig.dpi':300,'pdf.fonttype':42})
    fig,axs=plt.subplots(1,2,figsize=(10,3.9),layout='constrained')
    for ax,(j,yl) in zip(axs,[(2,'Mean completion time (h)'),(1,'Mean emissions (g CO$_2$)')]):
        for z,c,l in zip(fronts,colors,labels):ax.scatter(z[:,0],z[:,j],s=16,alpha=.7,c=c,label=l)
        ax.set(xlabel='Mean cost (USD)',ylabel=yl);ax.ticklabel_format(axis='x',style='sci',scilimits=(0,0));ax.legend(fontsize=8)
    for ext in ('png','pdf','svg'):fig.savefig(out/('S0_MEAN_FRONT_PROJECTIONS.'+ext))
    plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    for j,ax in enumerate(axs):
        b=ax.boxplot([z[j] for z in boxes],patch_artist=True,showfliers=True)
        for patch,c in zip(b['boxes'],colors):patch.set_facecolor(c);patch.set_alpha(.6)
        ax.set_xticks([1,2,3],['0.5 / 0.5 / 0.5','0.8 / 0.8 / 0.8','1 / 1 / 1'],rotation=15)
        ax.set_ylabel(['Cost (USD)','Emissions (g CO$_2$)','Completion time (h)'][j])
    for ext in ('png','pdf','svg'):fig.savefig(out/('S0_COMPROMISE_OBJECTIVE_BOXPLOTS.'+ext))
    plt.close(fig);freeze(out/'PLOT_PROVENANCE.json',evidence)

def conditional_effects(out,summary):
    # Marginal equal weighting over the other two confidence coordinates; no monotonicity assumed.
    rows=[];lines=[]
    for axis,name in enumerate(('cost','emission','time')):
        for level in (50,80,100):
            selected=[r for r in summary if int(r['combination'][1:].split('_')[axis])==level and r['selection']=='compromise']
            require(len(selected)==27,'Incomplete factorial marginal average')
            row=dict(varied_confidence=name,level=level/100.,averaged_combinations=9,configurations=3,
                **{k:mean(r[k] for r in selected) for k in ('mean_cost','mean_emission','mean_makespan','P80_cost','P80_emission','P80_makespan','ontime_percent','split_batch_fraction')})
            rows.append(row)
        a,b=rows[-3],rows[-1]
        lines.append(f"其余两维等权平均后，{name}置信水平0.5→1：均值成本{100*(b['mean_cost']/a['mean_cost']-1):+.4f}%，均值排放{100*(b['mean_emission']/a['mean_emission']-1):+.4f}%，均值完工时间{100*(b['mean_makespan']/a['mean_makespan']-1):+.4f}%，准时率{b['ontime_percent']-a['ontime_percent']:+.4f}个百分点，拆分批次比例{100*(b['split_batch_fraction']-a['split_batch_fraction']):+.4f}个百分点。")
    csv_write(out/'FACTORIAL_MARGINAL_EFFECTS.csv',rows)
    return lines
