#!/usr/bin/env python3
"""Read saved 5000-scenario outcomes; pooled paired effects and bound ties."""
import argparse
import csv
import hashlib
import io
import itertools
import json
import sys
import time
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from analyze import (Inputs, require, canonical, exact_id, quartiles, write_csv,
                     write_json, DEFAULT_ROOT, SERVER_EXP, PLAN_SHA, CONFIGS, SEEDS, OBJECTIVES)

sys.dont_write_bytecode = True
LEVELS = (50,80,100)
AXES = ('C','E','T')
METRICS = ('cost_coverage','makespan_coverage','emission_coverage','ontime')
SELECTORS = ('front_median','minimum_makespan_bound','minimum_cost_bound')
LABELS = ('Cost coverage','Makespan coverage','Emission coverage','On-time rate')


def tag(v):return 'a'+'_'.join(map(str,v))
def vector(t):return [int(x)/100 for x in t[1:].split('_')]
def read_csv(raw):return list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
def key(r):return r['combination'],r['instance'],int(r['seed'])
def twice_median(values):
    v=sorted(int(x) for x in values);require(bool(v),'Empty median')
    return v[(len(v)-1)//2]+v[len(v)//2]


def select(rows,objective):
    return min(rows,key=lambda r:(r[objective+'_bound'],r['decision_id'],r['source_solution_id'],r['front_row']))


def run_metric_rows(meta,rows):
    result=[]
    for selector in SELECTORS:
        picked=rows if selector=='front_median' else [select(rows,'makespan' if selector=='minimum_makespan_bound' else 'cost')]
        r=dict(meta,selection=selector,front_rows=len(rows),selected_decision='' if selector=='front_median' else picked[0]['decision_id'])
        for m in METRICS:
            den={x[m+'_den'] for x in picked};require(len(den)==1,'Inconsistent rate denominators')
            d=den.pop();n2=twice_median([x[m+'_count'] for x in picked])
            r.update({m+'_n2':n2,m+'_den':d,m+'_percent':100*n2/(2*d)})
        result.append(r)
    return result


def bound_counts(meta,front):
    if vector(meta['combination'])[2] not in (.8,1.):return None,[]
    vals=[float(r['optimisation_objectives']['makespan']) for r in front]
    require(vals and np.isfinite(vals).all(),'Invalid saved time bounds')
    counts=Counter(vals);n=len(vals);ids=[exact_id(r) for r in front]
    tied=sum(c for c in counts.values() if c>1);u=len(counts)
    row=dict(meta,alpha_T=vector(meta['combination'])[2],front_rows=n,unique_time_bounds=u,
        unique_time_bound_percent=100*u/n,tied_plan_count=tied,tied_plan_percent=100*tied/n,
        redundant_value_count=n-u,redundant_value_percent=100*(n-u)/n,
        largest_tie_count=max(counts.values()),largest_tie_percent=100*max(counts.values())/n,
        minimum_bound=min(vals),minimum_tie_count=counts[min(vals)],minimum_tie_percent=100*counts[min(vals)]/n,
        unique_decisions=len(set(ids)),duplicate_decision_rows=n-len(set(ids)))
    groups=[]
    for value,count in sorted(counts.items()):
        ii=[i for i,x in enumerate(vals) if x==value]
        groups.append(dict(meta,alpha_T=row['alpha_T'],time_bound_h=value,plan_count=count,
            percent=100*count/n,unique_decisions=len({ids[i] for i in ii}),front_rows=json.dumps(ii)))
    return row,groups


def grouped_stats(rows,keys,fields,count):
    groups=defaultdict(list)
    for r in rows:groups[tuple(r[k] for k in keys)].append(r)
    output=[]
    for k,rr in sorted(groups.items()):
        require(len(rr)==count,'Incomplete summary '+str(k))
        r=dict(zip(keys,k));r['runs']=len(rr)
        for f in fields:r.update({f+'_'+s:v for s,v in quartiles([x[f] for x in rr]).items()})
        output.append(r)
    return output


def md_table(headers,rows):
    return ['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+[
        '| '+' | '.join(str(x) for x in r)+' |' for r in rows]


def latex_table(path,caption,headers,rows):
    def escape(v):
        return str(v).replace('\\',r'\textbackslash{}').replace('_',r'\_').replace('%',r'\%').replace('&',r'\&').replace('−','-')
    lines=[r'% Requires \usepackage{booktabs,longtable}.',r'\begingroup',r'\scriptsize',
        r'\setlength{\tabcolsep}{3pt}',r'\begin{longtable}{'+'l'*len(headers)+'}',
        r'\caption{'+escape(caption)+r'}\\',r'\toprule',
        ' & '.join(map(escape,headers))+r' \\',r'\midrule',r'\endfirsthead',r'\toprule',
        ' & '.join(map(escape,headers))+r' \\',r'\midrule',r'\endhead']
    lines+=[' & '.join(map(escape,r))+r' \\' for r in rows]
    lines += [r'\bottomrule',r'\end{longtable}',r'\endgroup']
    with path.open('x',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')


def format_stat(r,f,places=2):
    return f"{r[f+'_median']:.{places}f} [{r[f+'_q25']:.{places}f}, {r[f+'_q75']:.{places}f}]"


def output_bound_stats(out,rows,groups):
    require(len(rows)==324,'Expected 324 fronts at alpha_T .8 or 1')
    fields=('front_rows','unique_time_bounds','unique_time_bound_percent','tied_plan_percent',
            'redundant_value_percent','largest_tie_percent','minimum_tie_percent','unique_decisions')
    summary=grouped_stats(rows,('configuration','alpha_T'),fields,54)
    combination=grouped_stats(rows,('configuration','combination'),fields,6)
    summary.sort(key=lambda r:(CONFIGS.index(r['configuration']),r['alpha_T']))
    combination.sort(key=lambda r:(CONFIGS.index(r['configuration']),vector(r['combination'])))
    lookup={key(r):r for r in rows};paired=[]
    for cfg,c,e,i,seed in itertools.product(CONFIGS,LEVELS,LEVELS,(1,2),SEEDS):
        name=f'joint-confirm-{cfg}-{i:03d}';b=lookup[tag((c,e,80)),name,seed];a=lookup[tag((c,e,100)),name,seed]
        r=dict(configuration=cfg,alpha_C=c/100,alpha_E=e/100,instance=name,seed=seed,
               reference_combination=b['combination'],target_combination=a['combination'])
        for f in fields:r.update({f+'_080':b[f],f+'_100':a[f],f+'_delta':a[f]-b[f]})
        paired.append(r)
    paired_summary=grouped_stats(paired,('configuration',),[f+'_delta' for f in fields],54)
    for name,rr in [('TIME_BOUND_PER_RUN',rows),('TIME_BOUND_VALUE_GROUPS',groups),('TIME_BOUND_SUMMARY',summary),
                    ('TIME_BOUND_COMBINATION_SUMMARY',combination),('TIME_BOUND_PAIRED',paired),('TIME_BOUND_PAIRED_SUMMARY',paired_summary)]:
        write_csv(out/(name+'.csv'),rr)
    headers=['Configuration','alpha T','N plans','Distinct bounds','Tied plans (%)','Largest tie (%)']
    displayed=[[r['configuration'],r['alpha_T']]+[format_stat(r,f) for f in ('front_rows','unique_time_bounds','tied_plan_percent','largest_tie_percent')] for r in summary]
    latex_table(out/'TABLE_TIME_BOUND_DISCRIMINATION.tex','Time-bound discrimination: median [Q1,Q3] over 54 runs.',headers,displayed)
    write_csv(out/'TABLE_TIME_BOUND_DISCRIMINATION.csv',[dict(zip(headers,r)) for r in displayed])
    combheaders=['Configuration','Combination','N plans','Distinct bounds','Tied plans (%)','Largest tie (%)']
    combrows=[[r['configuration'],r['combination']]+[format_stat(r,f) for f in ('front_rows','unique_time_bounds','tied_plan_percent','largest_tie_percent')] for r in combination]
    latex_table(out/'TABLE_TIME_BOUND_COMBINATIONS.tex','Time bounds by combination: median [Q1,Q3] over six runs.',combheaders,combrows)
    lines=['## 3. 时间最大值的区分力','',
        '这里的bound是已存最终方案在原100优化情景下、各自alpha_T对应的界值；fresh_5000只用于前两项覆盖率和准时率。比较alpha_T=0.8与1时，其他两alpha、实例和种子配对。',
        '不同取值数U按原始浮点数精确相等计算，不先四舍五入、不合并近似值。N为保存前沿条目数。并列方案占比为落在出现次数>=2的bound组中的方案数/N；冗余取值比例(N-U)/N另存，不将两者混用。还报告最大并列组、最小bound并列组及重复决策数。','']
    lines+=md_table(headers,displayed)
    lines+=['','上表为每配置、每alpha_T的54份前沿逐运行指标的中位数[IQR]。不是先合并不同前沿的bound再计数；不同前沿的重复值不会相互计入。逐运行324行及每个不同bound的频数见TIME_BOUND_PER_RUN和TIME_BOUND_VALUE_GROUPS。',
        f"324份前沿中，包含完全重复决策条目的前沿有{sum(r['duplicate_decision_rows']>0 for r in rows)}份，重复条目合计{sum(r['duplicate_decision_rows'] for r in rows)}条。该项按路径、方式、份额的精确决策哈希识别，原结果条目未删除。",'',
        '更少的时间bound取值和更高的并列比例表示该时间目标在这些最终前沿上区分方案的粒度更粗；不能据此证明代码设置了时间上限，也不表示并列方案的成本、排放、路径或样本外表现相同。']
    return lines,summary


def effect_stats(rr,m):
    ds={r[m+'_den'] for r in rr};require(len(ds)==1,'Pair denominators differ')
    den=ds.pop();s=quartiles([r[m+'_dnum2'] for r in rr])
    return {k:100*v/(2*den) for k,v in s.items()}


def pooled_statistics(runrows,out):
    lookup={(r['combination'],r['instance'],r['seed'],r['selection']):r for r in runrows}
    require(len(lookup)==len(runrows)==1458,'Expected 486 runs x three selectors')
    paired=[];summary=[];instances=[];nine=[];baseline_checks=[]
    for selector,cfg,axis,level in itertools.product(SELECTORS,CONFIGS,range(3),(50,100)):
        meta=dict(selection=selector,configuration=cfg,varied_alpha=AXES[axis],level=level/100)
        others=[j for j in range(3) if j!=axis];obs=[];pairgroups=[]
        for other in itertools.product(LEVELS,repeat=2):
            ref=[80]*3
            for j,v in zip(others,other):ref[j]=v
            target=ref.copy();target[axis]=level;bt,tt=tag(ref),tag(target);rr=[]
            for i,seed in itertools.product((1,2),SEEDS):
                name=f'joint-confirm-{cfg}-{i:03d}';b=lookup[bt,name,seed,selector];a=lookup[tt,name,seed,selector]
                r=dict(meta,reference_combination=bt,target_combination=tt,original_baseline_pair=bt=='a80_80_80',instance=name,seed=seed)
                for m in METRICS:
                    require(a[m+'_den']==b[m+'_den'],'Paired rate denominators differ')
                    den=b[m+'_den'];diff=a[m+'_n2']-b[m+'_n2']
                    r.update({m+'_reference':b[m+'_percent'],m+'_target':a[m+'_percent'],
                        m+'_den':den,m+'_dnum2':diff,m+'_delta_pp':100*diff/(2*den)})
                r['ontime_declined']=r['ontime_dnum2']<0
                rr.append(r);obs.append(r);paired.append(r)
            require(len(rr)==6,'Incomplete six-run pair')
            pg=dict(meta,reference_combination=bt,target_combination=tt,original_baseline_pair=bt=='a80_80_80',runs=6,
                ontime_declines=sum(r['ontime_declined'] for r in rr))
            for m in METRICS:
                pg.update({m+'_'+k:v for k,v in effect_stats(rr,m).items()})
                pg[m+'_median_dnum2']=quartiles([r[m+'_dnum2'] for r in rr])['median']
            pairgroups.append(pg);nine.append(pg)
        require(len(obs)==54 and len({(r['reference_combination'],r['instance'],r['seed']) for r in obs})==54,'Wrong 54-pair panel')
        sr=dict(meta,pairs=54,pair_groups=9,ontime_declines=sum(r['ontime_declined'] for r in obs),ontime_ties=sum(r['ontime_dnum2']==0 for r in obs))
        for m in METRICS:sr.update({m+'_'+k:v for k,v in effect_stats(obs,m).items()})
        summary.append(sr)
        for i in (1,2):
            name=f'joint-confirm-{cfg}-{i:03d}';rr=[r for r in obs if r['instance']==name];require(len(rr)==27,'Wrong per-instance panel')
            ir=dict(meta,instance=name,pairs=27,ontime_declines=sum(r['ontime_declined'] for r in rr))
            for m in METRICS:ir.update({m+'_'+k:v for k,v in effect_stats(rr,m).items()})
            instances.append(ir)
        base=next(r for r in pairgroups if r['original_baseline_pair']);other=[r for r in pairgroups if not r['original_baseline_pair']]
        require(len(other)==8,'Wrong eight-pair baseline comparison')
        for m in METRICS:
            v=base[m+'_median_dnum2'];lo=min(r[m+'_median_dnum2'] for r in other);hi=max(r[m+'_median_dnum2'] for r in other)
            pos='below' if v<lo else 'above' if v>hi else 'within'
            baseline_checks.append(dict(meta,metric=m,baseline_pair_median_pp=base[m+'_median'],
                other_eight_min_pp=min(r[m+'_median'] for r in other),other_eight_max_pp=max(r[m+'_median'] for r in other),
                position=pos,outside=pos!='within',pooled_median_pp=sr[m+'_median'],
                baseline_reference=base['reference_combination'],baseline_target=base['target_combination']))
    require((len(paired),len(summary),len(instances),len(nine),len(baseline_checks))==(2916,54,108,486,216),'Unexpected output counts')
    for name,rr in [('PAIRED_CHANGES_2916',paired),('POOLED_SUMMARY',summary),('INSTANCE_SUMMARY',instances),
                    ('NINE_PAIR_SUMMARIES',nine),('BASELINE_PAIR_CHECKS',baseline_checks)]:write_csv(out/(name+'.csv'),rr)
    lines=['## 1. 九对合并的配对变化','',
        '每格9组组合对×2实例×3种子=54个变化。只改变一个alpha，参照取该alpha=0.8且其他两个alpha相同的组合；并非全部对比全0.8。先运行内取前沿中位数或选择极值方案，再同实例同种子相减，合并54个差取中位数[IQR]。单位为百分点，不除以参照值。',
        'IQR采用Hyndman–Fan type 7线性插值。每实例单独汇总27个配对差。54个差共享实例、种子与部分参照，不是54个独立实例；IQR为离散程度，不是置信区间。','']
    for selector in SELECTORS:
        rr=[r for r in summary if r['selection']==selector]
        headers=['Configuration','Varied alpha','Level']+list(LABELS)+['On-time declines/54']
        display=[[r['configuration'],'alpha_'+r['varied_alpha'],r['level']]+[format_stat(r,m) for m in METRICS]+[r['ontime_declines']] for r in rr]
        write_csv(out/('TABLE_POOLED_'+selector+'.csv'),[dict(zip(headers,r)) for r in display])
        latex_table(out/('TABLE_POOLED_'+selector+'.tex'),'Pooled paired changes in percentage points: '+selector+'.',headers,display)
        lines+=['### '+selector,'']+md_table(headers,display)+['']
        ir=[r for r in instances if r['selection']==selector]
        ih=['Configuration','Instance','Varied alpha','Level']+list(LABELS)+['Declines/27']
        iv=[[r['configuration'],r['instance'][-3:],'alpha_'+r['varied_alpha'],r['level']]+[f"{r[m+'_median']:.4f}" for m in METRICS]+[r['ontime_declines']] for r in ir]
        latex_table(out/('TABLE_INSTANCES_'+selector+'.tex'),'Per-instance medians of 27 paired changes (percentage points): '+selector+'.',ih,iv)
    lines+=['每实例中位数和IQR见INSTANCE_SUMMARY.csv，三份TABLE_INSTANCES_*.tex另列实例001/002中位数。所有CSV保留完整计算精度；论文展示表四舍五入不参与统计。','',
        '## 2. 原全0.8基准那一对是否特殊','',
        '每个格子分别求9组组合对各自6个配对差的中位数；取含原全0.8的那一对，与其余8个中位数的[min,max]比较。低于/高于范围才标为outside，恰在边界算within。这不是显著性检验。','']
    for selector in SELECTORS:
        rr=[r for r in baseline_checks if r['selection']==selector];outside=[r for r in rr if r['outside']]
        lines.append(f"- {selector}：{len(outside)}/{len(rr)}个指标格子的原基准对中位数落在其余8对范围之外。")
        headers=['Configuration','Varied alpha','Level','Metric','Baseline pair','Other min','Other max','Position']
        display=[[r['configuration'],'alpha_'+r['varied_alpha'],r['level'],r['metric'],f"{r['baseline_pair_median_pp']:.4f}",
            f"{r['other_eight_min_pp']:.4f}",f"{r['other_eight_max_pp']:.4f}",r['position']] for r in rr]
        latex_table(out/('TABLE_BASELINE_CHECKS_'+selector+'.tex'),'Original baseline pair versus the other eight pair medians (percentage points): '+selector+'.',headers,display)
    lines+=['','BASELINE_PAIR_CHECKS.csv和三份TABLE_BASELINE_CHECKS_*.tex列出全部216个指标格子；NINE_PAIR_SUMMARIES.csv保存每个格子9对的逐对结果。','',
        '覆盖率比较每个方案自己的计划bound，准时率比较固定批次交货期限。全0.8沿用原主实验结果；其余组合重新训练并固定原最终门控。合并9对减少对单一全0.8比较的依赖，但不消除原训练选择流程差异，也不构成因果或显著性证明。']
    return lines,summary,baseline_checks


def archive_mode(archive,out):
    inputs=Inputs();raw=inputs.bytes(archive);manifest=[];boundrows=[];boundgroups=[];seen=set()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        plan=json.loads(z.read('metadata/PLAN.json'))
        require(plan['sha256']==PLAN_SHA==canonical({k:v for k,v in plan.items() if k!='sha256'}),'Wrong archived plan')
        index=read_csv(z.read('RUN_INDEX.csv'));require(len(index)==486,'Expected 486 original fronts')
        for r in index:
            k=key(r);require(k not in seen,'Duplicate run');seen.add(k)
            fr=z.read(r['front_member']);ru=z.read(r['run_member']);cf=z.read(r['config_member'])
            front=json.loads(fr);run=json.loads(ru);config=json.loads(cf)
            require(hashlib.sha256(fr).hexdigest()==run['final_solutions_sha256'] and run['completed']
                and run['seed']==int(r['seed']) and len(front)==int(r['final_plans']) and all(f['training_feasible'] for f in front),'Archived front verification failed')
            require(config.get('confidence_vector',[config['alpha']]*3)==vector(r['combination']),'Wrong archived confidence')
            meta=dict(combination=r['combination'],configuration=r['configuration'],instance=r['instance'],seed=int(r['seed']),
                source_front=r['original_front'],front_sha256=hashlib.sha256(fr).hexdigest(),archive_member=r['front_member'])
            br,bg=bound_counts(meta,front)
            if br:boundrows.append(br);boundgroups+=bg
            manifest.append(dict(combination=r['combination'],configuration=r['configuration'],instance=r['instance'],seed=int(r['seed']),
                final_plans=len(front),front_path=r['original_front'],run_path=r['original_run'],config_path=r['original_config'],
                front_sha256=hashlib.sha256(fr).hexdigest(),run_sha256=hashlib.sha256(ru).hexdigest(),config_sha256=hashlib.sha256(cf).hexdigest()))
    write_csv(out/'EXPECTED_POOLED_FRONTS.csv',manifest)
    lines,_=output_bound_stats(out,boundrows,boundgroups)
    (out/'report.md').write_text('\n'.join(['# 已有数据检查：时间bound区分力','',
        '第3项已使用用户下载的486前沿归档计算完成。第1、2项需要服务器已有fresh_5000目标及到达数组，本机附件不含27组的这些数组；没有据单因素汇总表补数。',
        '原始文件未修改，新增评价、优化、训练均为0。','']+lines)+'\n',encoding='utf-8')
    write_csv(out/'SOURCE_MANIFEST.csv',list(inputs.files.values()));inputs.final_check()
    write_json(out/'STATUS.json',dict(completed=False,completed_items=[3],pending_items=[1,2],verified_fronts=486,
        time_bound_fronts=324,new_evaluations=0,new_optimisations=0,new_training=0))


def server_mode(root,out):
    inputs=Inputs();plan=inputs.json(root/'PLAN.json');complete=inputs.json(root/'COMPLETE.json')
    require(plan['sha256']==PLAN_SHA==canonical({k:v for k,v in plan.items() if k!='sha256'})
        and complete['completed'] and complete['variants']==27 and complete['plan_sha256']==PLAN_SHA,'Wrong or incomplete study')
    require(plan['evaluation_scenarios']==5000 and plan['raw_objectives_and_arrivals_saved'],'Wrong existing evaluation protocol')
    expected={key(r):r for r in read_csv(inputs.bytes(Path(__file__).with_name('EXPECTED_POOLED_FRONTS.csv')))}
    require(len(expected)==486,'Expected all 486 source fronts')
    entries={e['instance_id']:e for e in plan['entries']}
    require(Counter(e['configuration'] for e in entries.values())==dict.fromkeys(CONFIGS,2),'Wrong instance scope')
    perplan=[];runrows=[];boundrows=[];boundgroups=[];inventory=[];scenario_ids={};opt_ids={};profile={};seen=set()
    profilekeys=('mode_time_cv','mode_time_max_factor','border_delay_cv','border_delay_max_factor','border_mean_source','border_include_customs')
    for v in itertools.product(LEVELS,repeat=3):
        t=tag(v);idx=inputs.json(root/'variants'/t/'VARIANT_COMPLETE.json')
        require(idx['tag']==t and idx['confidence_vector']==vector(t) and len(idx['sources'])==18 and len(idx['evaluations'])==6,'Wrong variant')
        sources={(s['instance'],s['seed']):s for s in idx['sources']};packnames=set()
        for ep in idx['evaluations']:
            pack=inputs.json(ep);name=pack['instance'];entry=entries[name]
            require(name not in packnames and pack['completed'] and pack['scenario_count']==5000 and pack['raw_saved']
                and pack['confidence_vector']==vector(t) and pack['configuration']==entry['configuration'],'Wrong/duplicate evaluation pack');packnames.add(name)
            sid=(pack['scenario_seed'],pack['scenario_digest'],pack['scenario_source'])
            require(scenario_ids.setdefault(name,sid)==sid and sid[0]!=entry['ccp100_seed']
                and sid[2]==plan['scenario_sources'][name]['all_combinations'] and Path(sid[2]).name=='fresh_5000','Wrong common scenarios')
            for suffix in ('.json','.npz'):
                sp=Path(sid[2]).with_suffix(suffix)
                if str(sp.resolve()) not in inputs.files:inputs.bytes(sp,plan['files'][str(sp)])
            require(sorted(r['seed'] for r in pack['runs'])==list(SEEDS) and all(r['method']=='ICM_SHARED_SUPERVISED' for r in pack['runs']),'Wrong evaluation runs')
            members=defaultdict(list);rowlists={seed:[] for seed in SEEDS};metas={}
            for seed in SEEDS:
                s=sources[name,seed];ex=expected[t,name,seed];k=t,name,seed;require(k not in seen,'Repeated source');seen.add(k)
                require(all(s[f]==ex[f] for f in ('front_path','run_path','config_path')),'Archived source paths differ')
                front=inputs.json(s['front_path'],ex['front_sha256']);run=inputs.json(s['run_path'],ex['run_sha256']);cfg=inputs.json(s['config_path'],ex['config_sha256'])
                require(run['completed'] and run['seed']==seed and run['final_solutions_sha256']==ex['front_sha256']
                    and len(front)==int(ex['final_plans']) and all(f['training_feasible'] for f in front),'Front verification failed')
                require(cfg.get('confidence_vector',[cfg['alpha']]*3)==vector(t) and cfg['training_size']==100
                    and cfg['seeds']['training']==entry['ccp100_seed'] and cfg['scenario_digest']==run['scenario_digest']
                    and opt_ids.setdefault(name,run['scenario_digest'])==run['scenario_digest'],'Optimisation scenarios differ')
                pp={f:cfg['uncertainty'][f] for f in profilekeys};require(profile.setdefault(name,pp)==pp,'Underlying distributions differ')
                meta=dict(combination=t,configuration=entry['configuration'],instance=name,seed=seed,source_front=s['front_path'],front_sha256=ex['front_sha256'])
                metas[seed]=meta; br,bg=bound_counts(meta,front)
                if br:boundrows.append(br);boundgroups+=bg
                ids=[]
                for i,f in enumerate(front):
                    d=exact_id(f);ids.append(d);members[d].append((seed,i,f))
                old=[m['decision'] for m in pack['memberships'] if m['seed']==seed and m['method']=='ICM_SHARED_SUPERVISED']
                require(sorted(old)==sorted(set(ids)),'Pack membership does not match front')
            summaries={m['decision']:m for m in pack['summaries']}
            require(len(summaries)==len(pack['summaries']) and set(summaries)==set(members),'Saved raw panel differs')
            batches={int(b['batch_id']):b for b in entry['batches']};B=len(batches)
            last_progress=time.monotonic()
            for decision_index,(d,refs) in enumerate(members.items(),1):
                sm=summaries[d];md=inputs.json(sm['metadata'],sm['metadata_sha256'])
                require(md['identity']==dict(instance=name,scenario=pack['scenario_digest'],decision=d,save_raw=True),'Raw identity differs')
                with np.load(io.BytesIO(inputs.bytes(md['npz_path'],md['npz_sha256'])),allow_pickle=False) as z:
                    values=z['objectives'].copy();arr=z['batch_arrivals'].copy();ids=[int(x) for x in z['batch_ids']]
                require(values.shape==(3,5000) and arr.shape==(B,5000) and np.isfinite(values).all() and np.isfinite(arr).all()
                    and set(ids)==set(batches) and ids==list(map(int,md['batch_order'])),'Invalid saved arrays')
                require(np.array_equal(arr.max(0),values[2]),'Arrival maximum differs from makespan')
                ontime=int(np.count_nonzero(arr<=np.asarray([batches[i]['LT'] for i in ids])[:,None]))
                require(abs(100*ontime/(B*5000)-md['metrics']['ontime_percent'])<1e-9
                    and sm['ontime_percent']==md['metrics']['ontime_percent'],'Saved on-time statistic does not reproduce')
                for seed,i,f in refs:
                    bounds=[float(f['optimisation_objectives'][o]) for o in OBJECTIVES];require(np.isfinite(bounds).all(),'Invalid original bound')
                    counts=np.count_nonzero(values<=np.asarray(bounds)[:,None],axis=1)
                    r=dict(metas[seed],front_row=i,decision_id=d,source_solution_id=f['source_solution_id'],
                        **{o+'_bound':bounds[j] for j,o in enumerate(OBJECTIVES)},source_metadata=sm['metadata'],source_raw=md['npz_path'],
                        source_evaluation=ep,scenario_digest=pack['scenario_digest'],ontime_count=ontime,ontime_den=B*5000)
                    for j,o in enumerate(OBJECTIVES):r.update({o+'_coverage_count':int(counts[j]),o+'_coverage_den':5000})
                    rowlists[seed].append(r);perplan.append(r)
                if time.monotonic()-last_progress>=15:
                    print('[POOLED-READONLY]',t,name,'saved arrays read',decision_index,'/',len(members),flush=True)
                    last_progress=time.monotonic()
            for seed in SEEDS:runrows+=run_metric_rows(metas[seed],rowlists[seed])
            print('[POOLED-READONLY]',t,name,'fronts',len(seen),'/486; saved plans',sum(map(len,rowlists.values())),flush=True)
        inventory.append(dict(combination=t,completed=True,instances=len(packnames),fronts=18,scenario_count=5000,same_scenarios=True))
    require(seen==set(expected),'Incomplete 486-front panel')
    write_csv(out/'PER_PLAN_COUNTS.csv',perplan);write_csv(out/'PER_RUN_METRICS.csv',runrows);write_csv(out/'EVALUATED_VARIANTS_27.csv',inventory)
    effects,_,_=pooled_statistics(runrows,out);bounds,_=output_bound_stats(out,boundrows,boundgroups)
    lines=['# fresh_5000：9对合并的覆盖率/准时率变化及时间bound区分力','',
        f'输入：`{root}`。全部27组、486份前沿已核对；所有统计仅读取已有目标数组、批次到达数组和原计划bound。新增评价、优化、训练均为0。','',
        '准时率按已有batch_arrivals与期限直接计数，并核对原metadata；三项覆盖率直接计数actual≤own bound。运行内中位数和配对差保留整数计数/共同分母，避免浮点舍入微差被误计为准时率下降。没有修改统计对象、期限或原bound。',
        '整批准时率为准时的批次–情景对占全部批次–情景对的比例；每批以所有正份额货物最晚到达时间判断，不是所有批次同时准时的情景比例。',
        '极值方案使用原100优化情景的计划bound选择；并列时依次按精确决策哈希、source_solution_id和原前沿行号确定，与此前覆盖率报告相同。前沿中位数保留所有已存条目，不按目标值去重。',
        '同一实例的27组共用已存fresh_5000；它与优化的100情景及第6.9节的1000情景不同。','']+effects+['']+bounds+['',
        '## 来源与完整性','',
        'PER_PLAN_COUNTS.csv保存每方案的原bound、覆盖与准时计数及源文件；PER_RUN_METRICS.csv含1458行（486运行×3选择）。PAIRED_CHANGES_2916.csv保存2916行配对，每行4个指标，全部来自相同实例、种子及其余alpha一致的组合。',
        'POOLED_SUMMARY有54行，INSTANCE_SUMMARY有108行，NINE_PAIR_SUMMARIES有486行，BASELINE_PAIR_CHECKS有216行。每指标54对、每实例27对，含原基准的一组6对、其余8组各6对。',
        'SOURCE_MANIFEST.csv记录读入文件路径、大小和SHA-256；所有输出为新目录。已有结果和论文均未修改。']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    inputs.final_check();write_csv(out/'SOURCE_MANIFEST.csv',list(inputs.files.values()));inputs.final_check()
    write_json(out/'COMPLETE.json',dict(completed=True,fronts=486,run_selection_rows=len(runrows),paired_rows=2916,
        time_bound_fronts=len(boundrows),new_evaluations=0,new_optimisations=0,new_training=0,finished_utc=datetime.now(timezone.utc).isoformat()))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    ap.add_argument('--archive',type=Path,help='Local front archive: item 3 only; no raw OOS arrays in this archive')
    ap.add_argument('--out',type=Path);a=ap.parse_args()
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out=(a.out or SERVER_EXP/'analysis_check/pooled'/('coverage_pooled54_'+stamp)).resolve()
    require(not out.exists() and not out.with_suffix('.zip').exists(),'Refusing to overwrite existing output')
    require(a.root.resolve() not in out.parents and out not in a.root.resolve().parents,'Output overlaps original inputs')
    out.mkdir(parents=True)
    try:
        for name in ('analyze.py','pooled_coverage.py'):(out/name).write_bytes(Path(__file__).with_name(name).read_bytes())
        if a.archive:archive_mode(a.archive,out)
        else:
            (out/'EXPECTED_POOLED_FRONTS.csv').write_bytes(Path(__file__).with_name('EXPECTED_POOLED_FRONTS.csv').read_bytes())
            server_mode(a.root.resolve(),out)
        with zipfile.ZipFile(out.with_suffix('.zip'),'x',zipfile.ZIP_DEFLATED) as z:
            for p in sorted(out.iterdir()):
                if p.is_file():z.write(p,out.name+'/'+p.name)
        print((out/'report.md').read_text(),flush=True)
        print('[POOLED-READONLY]','ITEM 3 COMPLETE; ITEMS 1-2 REQUIRE SERVER DATA' if a.archive else 'COMPLETE',out,flush=True)
        print('ZIP:',out.with_suffix('.zip'),flush=True)
    except Exception as exc:
        write_json(out/'FAILED.json',dict(completed=False,error=type(exc).__name__+': '+str(exc),new_evaluations=0,new_optimisations=0,new_training=0))
        raise


if __name__=='__main__':main()
