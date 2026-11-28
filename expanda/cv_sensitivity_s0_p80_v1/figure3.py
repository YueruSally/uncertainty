"""Six-panel Figure 3, preserving the zero sea-border mean in the real model."""
import argparse
import math
import os
import sys
from pathlib import Path
from cv_common import *

sys.dont_write_bytecode=True
os.environ['MPLBACKEND']='Agg'
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
sys.path.insert(0,str(EXP))
import numpy as np
import plot_cv_shapes_v1 as old
from cv_evidence_audit_v1 import read_profile, distribution
from cv_current_network_v1 import literature, OLD_SOURCES, SOURCES

def make(out,base,u,audit):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    require(not (out/'COMPLETE.json').exists(),'Figure directory already complete; use a new directory')
    os.environ['MPLCONFIGDIR']=str(out/'.mplconfig')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    groups={f'border_{m}':list(range(audit[m]['positive_mean_nodes'])) for m in ('road','rail','water')}
    cases=old.reference_cases(literature(u,groups),{**OLD_SOURCES,**SOURCES})
    csv_write(out/'REFERENCE_CASES.csv',cases)
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'axes.linewidth':.8,
                         'pdf.fonttype':42,'svg.fonttype':'none'})
    red,gray,blue='#c93639','#777777','#86bada'
    fig,axes=plt.subplots(2,3,figsize=(13.5,8.3))
    fig.subplots_adjust(left=.065,right=.985,top=.975,bottom=.20,hspace=.57,wspace=.30)
    stats=[];bounds=[];arrays={};curves=[]
    for i,(group,name,cv,lo,hi) in enumerate(GROUPS):
        ax=axes.flat[i];border=group.startswith('border_');cap=3.5 if border else None
        active=not border or audit[group.split('_')[1]]['active_delay_events']>0
        bounds.append(dict(source=group,baseline_cv=cv,lower_cv=lo,upper_cv=hi,cap_factor=cap,
                           active_in_network=active))
        if not active:
            # T/E[T] is undefined for E[T]=0; no fictional positive-mean density.
            ax.vlines(0,0,1,color=gray,lw=4,linestyle='--',alpha=.8)
            ax.vlines(0,0,1,color=red,lw=1.7)
            ax.plot(0,1,'o',color=red,markersize=5)
            ax.set(xlim=(-.2,1),ylim=(0,1.12),xlabel='Border processing time (h)',ylabel='Probability mass')
            ax.text(.34,.65,'Inactive: mean = 0 h\nAll CV settings coincide\nTime / mean is undefined',
                    transform=ax.transAxes,ha='left',va='center',fontsize=9)
            for role,c in [('baseline',cv),('lower',lo),('upper',hi)]:
                arrays[group+'_'+role]=np.zeros(1)
                stats.append(dict(source=group,role=role,input_cv=c,draws=0,active=False,
                    sample_mean=0.,sample_cv=None,cap_hit_fraction=0.,population_mean=0.,
                    normalization='Actual time; deterministic zero, not a sampled multiplier'))
        else:
            refs=[r for r in cases if r['source_group']==group and r['plotted']]
            xs={};densities={}
            for role,c in [('baseline',cv),('lower',lo),('upper',hi)]:
                samples=base.sample_capped_mean_one_lognormal(10000,c,cap,np.random.default_rng(20261121+i))
                xs[role]=samples;arrays[group+'_'+role]=samples
                density,h,hits=old.density_estimator(samples,cap);densities[role]=density
                stats.append(dict(source=group,role=role,input_cv=c,draws=10000,active=True,
                    sample_mean=float(samples.mean()),sample_cv=float(samples.std(ddof=1)/samples.mean()),
                    cap_hit_fraction=hits/10000,population_mean=1.,
                    normalization='Time / population mean; original mean-calibrated capped sampler'))
            xmax=max([old.lognormal_quantile(.99,r['cv']) for r in refs]+
                     [float(np.quantile(v,.995)) for v in xs.values()]+([3.5] if border else []))
            xmax=math.ceil(xmax*1.04*5)/5;x=np.linspace(.0001,xmax,1000)
            for r in refs:ax.plot(x,old.lognormal_pdf(x,r['cv']),color=blue,lw=1.1,alpha=.85)
            for role in ('lower','upper','baseline'):
                grid=x if cap is None else x[x<cap];y=densities[role](grid)
                ax.plot(grid,y,color=red if role=='baseline' else gray,lw=2.5 if role=='baseline' else 1.5,
                        ls='-' if role=='baseline' else '--')
                curves.extend(dict(source=group,role=role,x=float(a),density=float(b)) for a,b in zip(grid,y))
            ax.set(xlim=(0,xmax),ylim=(0,None),xlabel='Time / mean',ylabel='Density')
        ax.tick_params(direction='in',top=True,right=True,labelsize=9)
        ax.text(.5,-.27,f'({chr(97+i)}) {name}',transform=ax.transAxes,ha='center',va='top',fontsize=12)
    handles=[Line2D([],[],color=red,lw=2.5,label='Current model'),
             Line2D([],[],color=gray,lw=1.5,ls='--',label='Sensitivity bounds'),
             Line2D([],[],color=blue,lw=1.1,label='Literature-based lognormal references'),
             Line2D([],[],color='none',label='No literature reference is available for sea border times')]
    fig.legend(handles=handles[:3],loc='lower center',bbox_to_anchor=(.5,.06),ncol=3,frameon=False)
    fig.legend(handles=handles[3:],loc='lower center',bbox_to_anchor=(.5,.015),frameon=False,handlelength=0)
    for ext in ('png','pdf','svg'):fig.savefig(out/('FIGURE3_SIX_PANELS.'+ext),dpi=260)
    plt.close(fig)
    np.savez_compressed(out/'PLOTTED_SAMPLES.npz',**arrays)
    csv_write(out/'SENSITIVITY_BOUNDS.csv',bounds);csv_write(out/'MODEL_SAMPLE_STATS.csv',stats)
    csv_write(out/'PLOT_CURVES.csv',curves)
    (out/'CAPTION_CN.txt').write_text(
        '图3：现有主实验采样器及CV上下界的分布形状。前五个面板横轴为时间/总体均值；'
        '红线为现有设置，灰虚线为敏感性上下界，蓝线为文献统计量下的对数正态重建或形状示意，并非原始观测拟合。'
        '各活动来源各抽10000次；沿用原封顶和总体均值校准，不按抽样均值事后缩放。'
        '封顶处离散质量不计入连续密度曲线，另存统计表。'
        '(f)海运边境处理均值为0且未启用，不存在可归一化的非零时间分布；该面板改用实际小时及概率质量，'
        '基线和两种CV边界均在0重合。没有为作图添加处理时间，也没有改变原模型。'
        '图例中的无文献参照表示本模型此项未建立可用的文献参照曲线，并非声称世界上没有相关文献。\n')
    freeze(out/'COMPLETE.json',dict(completed=True,commit=commit(),new_searches=0,training_updates=0,
        source_files={str(p):digest(p) for p in (ENGINE,PROFILE,DATA,EXP/'plot_cv_shapes_v1.py')},
        sea_border_active=audit['water']['active_delay_events']>0,
        artifacts={p.name:digest(p) for p in out.iterdir() if p.is_file()}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    require(not a.out.exists(),'Use a new output directory')
    base=old.load_engine(ENGINE);u=read_profile(PROFILE)
    rows,audit=network_audit(base,DATA,u)
    a.out.mkdir(parents=True);csv_write(a.out/'NETWORK_BORDER_ARCS.csv',rows)
    freeze(a.out/'NETWORK_AUDIT.json',audit);make(a.out,base,u,audit)
    print('[FIGURE3] COMPLETE',a.out)
