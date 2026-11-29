"""Re-render original Figure 3(a-e) from saved curves, removing only (f)/its legend."""
import csv
import math
import os
from pathlib import Path
import sys


def make_five(source, out, files):
    from cv_common import read, require, digest, freeze, csv_write, DATA, ENGINE, PROFILE
    import plot_cv_shapes_v1 as shapes
    def pin(path, files):
        path = Path(path).resolve()
        files[str(path)] = digest(path)
        return path
    import numpy as np
    os.environ['MPLBACKEND'] = 'Agg'
    require(not out.exists(), 'New figure output only')
    out.mkdir()
    os.environ['MPLCONFIGDIR'] = str(out/'.mplconfig')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    manifest = read(pin(source/'COMPLETE.json', files))
    require(manifest['completed'] and not manifest['sea_border_active'], 'Source figure is not the inactive-sea version')
    for path, expected in manifest['source_files'].items():
        matches = [p for p in (DATA, ENGINE, PROFILE) if Path(path).name == p.name]
        for p in matches:
            require(digest(p) == expected, 'Figure/model source differs: '+str(p))
    for name in ('REFERENCE_CASES.csv','PLOT_CURVES.csv','PLOTTED_SAMPLES.npz'):
        p = pin(source/name, files)
        require(digest(p) == manifest['artifacts'][name], 'Source figure data changed: '+name)
    def rows(name):
        with (source/name).open(encoding='utf-8-sig',newline='') as f:
            return list(csv.DictReader(f))
    cases, curves = rows('REFERENCE_CASES.csv'), rows('PLOT_CURVES.csv')
    groups = [('travel_road','Road transport'),('travel_rail','Rail transport'),('travel_water','Sea transport'),
              ('border_road','Road border'),('border_rail','Rail border')]
    require({r['source'] for r in curves} == {g for g,_ in groups}, 'Unexpected source panels')
    with np.load(source/'PLOTTED_SAMPLES.npz',allow_pickle=False) as z:
        samples = {k:z[k] for k in z.files if not k.startswith('border_water_')}
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'axes.linewidth':.8,
                         'pdf.fonttype':42,'svg.fonttype':'none'})
    red, gray, blue = '#c93639','#777777','#86bada'
    fig, axes = plt.subplots(2,3,figsize=(13.5,8.3))
    fig.subplots_adjust(left=.065,right=.985,top=.975,bottom=.20,hspace=.57,wspace=.30)
    for i,(group,name) in enumerate(groups):
        ax=axes.flat[i]; border=group.startswith('border_')
        refs=[r for r in cases if r['source_group']==group and r['plotted']=='True']
        xmax=max([shapes.lognormal_quantile(.99,float(r['cv'])) for r in refs]+
            [float(np.quantile(samples[group+'_'+role],.995)) for role in ('baseline','lower','upper')]+
            ([3.5] if border else []))
        xmax=math.ceil(xmax*1.04*5)/5
        x=np.linspace(.0001,xmax,1000)
        for r in refs:
            ax.plot(x,shapes.lognormal_pdf(x,float(r['cv'])),color=blue,lw=1.1,alpha=.85)
        for role in ('lower','upper','baseline'):
            rr=[r for r in curves if r['source']==group and r['role']==role]
            require(bool(rr), 'Missing original curve')
            xx=[float(r['x']) for r in rr]; yy=[float(r['density']) for r in rr]
            ax.plot(xx,yy,color=red if role=='baseline' else gray,lw=2.5 if role=='baseline' else 1.5,
                    ls='-' if role=='baseline' else '--')
        ax.set(xlim=(0,xmax),ylim=(0,None),xlabel='Time / mean',ylabel='Density')
        ax.tick_params(direction='in',top=True,right=True,labelsize=9)
        ax.text(.5,-.27,f'({chr(97+i)}) {name}',transform=ax.transAxes,ha='center',va='top',fontsize=12)
    fig.delaxes(axes.flat[5])
    handles=[Line2D([],[],color=red,lw=2.5,label='Current model'),
             Line2D([],[],color=gray,lw=1.5,ls='--',label='Sensitivity bounds'),
             Line2D([],[],color=blue,lw=1.1,label='Literature-based lognormal references')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.06),ncol=3,frameon=False)
    for ext in ('png','pdf','svg'):
        fig.savefig(out/('FIGURE3_FIVE_PANELS.'+ext),dpi=260)
    plt.close(fig)
    # Retain exact source numerical data for reproducibility; do not redraw samples.
    csv_write(out/'PLOT_CURVES.csv',curves)
    csv_write(out/'REFERENCE_CASES.csv',cases)
    np.savez_compressed(out/'PLOTTED_SAMPLES.npz',**samples)
    with (out/'PLOT_CURVES.csv').open(encoding='utf-8-sig',newline='') as f:
        require(list(csv.DictReader(f))==curves,'Curve values changed')
    (out/'CAPTION_CN.txt').write_text(
        '图3：五类启用的不确定性来源的时间分布形状。红线为当前设置，灰色虚线为敏感性边界，'
        '蓝线沿用文献统计量重建的对数正态参照，不是原始数据拟合。横轴为时间/总体均值。'
        '沿用原图(a)-(e)全部样本、密度值、坐标范围和样式；仅删除未启用的海运边境面板及其图例说明。'
        '边境封顶处的离散质量仍不计入连续密度。未重新抽样、搜索或评价方案。\n',encoding='utf-8')
    freeze(out/'COMPLETE.json',dict(completed=True,source=str(source),panels=5,
        source_curve_sha256=digest(source/'PLOT_CURVES.csv'),curve_values_unchanged=True,
        new_samples=0,new_searches=0,new_objective_evaluations=0))
