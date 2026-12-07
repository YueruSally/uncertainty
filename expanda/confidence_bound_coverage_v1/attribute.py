#!/usr/bin/env python3
"""Read saved outcomes only: single-factor coverage and optimisation/OOS maxima."""
import argparse
import csv
import io
import itertools
import json
import math
import sys
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from analyze import (Inputs, require, canonical, exact_id, quartiles, coverage,
                     write_csv, write_json, DEFAULT_ROOT, SERVER_EXP, PLAN_SHA,
                     CONFIGS, SEEDS, OBJECTIVES)

sys.dont_write_bytecode = True
BASE = 'a80_80_80'
TIME = 'a80_80_100'
COST = 'a100_80_80'
WORST = 'a100_100_100'
TAGS = (BASE, TIME, COST, WORST)
SELECTORS = ('front_median', 'minimum_makespan_bound', 'minimum_cost_bound')
METRICS = ('cost_coverage_percent', 'makespan_coverage_percent',
           'emission_coverage_percent', 'ontime_percent')
PROFILE_KEYS = ('mode_time_cv', 'mode_time_max_factor', 'border_delay_cv',
                'border_delay_max_factor', 'border_mean_source', 'border_include_customs')


def tag_vector(tag):
    return [int(x)/100 for x in tag[1:].split('_')]


def selected(rows, objective):
    return min(rows, key=lambda r: (r[objective+'_bound'], r['decision_id'],
                                    r['source_solution_id'], r['front_row']))


def row_summary(rows, selector):
    picked = rows if selector == 'front_median' else [selected(
        rows, 'makespan' if selector == 'minimum_makespan_bound' else 'cost')]
    return {m: quartiles([r[m] for r in picked])['median'] for m in METRICS}


def configuration_summary(rows, fields, group_fields, expected=6):
    grouped = defaultdict(list)
    for r in rows:
        grouped[tuple(r[f] for f in group_fields)].append(r)
    result = []
    for key, rr in sorted(grouped.items()):
        require(len(rr) == expected, 'Incomplete paired summary: '+str(key))
        r = dict(zip(group_fields, key)); r['runs'] = len(rr)
        for f in fields:
            r.update({f+'_'+k: v for k, v in quartiles([x[f] for x in rr]).items()})
        result.append(r)
    return result


def original_maxima(inputs, parent, entry, requested, scenario_digest):
    """Read the old main-experiment optimisation_100 chunks; never evaluate."""
    folder = parent/'oos/instances/Table5'/entry['instance_id']
    complete_path = folder/'evaluations/optimization_100/COMPLETE.json'
    if not complete_path.exists():
        return {}, 'Missing existing file: '+str(complete_path)
    packet = inputs.json(folder/'INPUTS.json')
    require(packet['sha256'] == canonical({k:v for k,v in packet.items() if k != 'sha256'}),
            'Original main INPUTS digest differs')
    meta = inputs.json(complete_path)
    require(meta['completed'] and meta['tag'] == 'optimization_100' and meta['size'] == 100
            and meta['seed'] == entry['ccp100_seed'] and meta['alpha'] == .8
            and meta['inputs_sha256'] == packet['sha256']
            and meta['scenario_digest'] == scenario_digest, 'Original optimisation pack identity differs')
    for ext, sha in meta['scenario_files'].items():
        inputs.bytes(folder/'scenarios'/('optimization_100'+ext), sha)
    results = {}; all_ids = []
    for chunk in meta['chunks']:
        path = complete_path.parent/chunk['name']
        with np.load(io.BytesIO(inputs.bytes(path, chunk['sha256'])), allow_pickle=False) as z:
            ids = z['decision_ids'].tolist()
            maxima = z['maxima']; q = z['quantiles']; means = z['means']; feasible = z['feasible']
            require(maxima.shape == q.shape == means.shape == (len(ids), 3)
                    and np.isfinite(maxima).all(), 'Invalid existing optimisation arrays')
            all_ids.extend(ids)
            for j, d in enumerate(ids):
                if d not in requested:
                    continue
                original = requested[d]
                require(bool(feasible[j]) and np.allclose(q[j], [original[o+'_bound'] for o in OBJECTIVES],
                        rtol=1e-10, atol=1e-8), 'Stored optimisation P80 does not match baseline decision')
                results[d] = dict(max100=float(maxima[j,2]), mean100=float(means[j,2]),
                                  source=str(path), row=j, completion=str(complete_path))
    require(all_ids == [r['exact_decision_id'] for r in packet['decisions']], 'Original optimisation decision order differs')
    missing = set(requested)-set(results)
    return results, ('Missing decision IDs in original optimisation pack: '+','.join(sorted(missing))) if missing else ''


def run(root, out):
    inputs = Inputs()
    plan = inputs.json(root/'PLAN.json'); complete = inputs.json(root/'COMPLETE.json')
    require(plan['sha256'] == PLAN_SHA == canonical({k:v for k,v in plan.items() if k != 'sha256'}), 'Study plan differs')
    require(complete['completed'] and complete['variants'] == 27 and complete['plan_sha256'] == PLAN_SHA, 'Study incomplete')
    manifest = list(csv.DictReader(io.StringIO(inputs.bytes(Path(__file__).with_name(
        'EXPECTED_ATTRIBUTION_FRONTS.csv')).decode('utf-8-sig'))))
    expected = {(r['combination'],r['instance'],int(r['seed'])):r for r in manifest}
    require(len(expected) == len(manifest) == 72, 'Expected 72 archived fronts')
    entries = {e['instance_id']:e for e in plan['entries']}
    require(len(entries) == 6 and plan['evaluation_scenarios'] == 5000, 'Wrong study scope')

    # Inspect all 27 complete evaluation manifests; no missing packs are regenerated.
    indices = {}; packs = {}; scenario_ids = {}; inventory = []
    for a in itertools.product((50,80,100), repeat=3):
        tag = 'a'+'_'.join(map(str,a)); index_path = root/'variants'/tag/'VARIANT_COMPLETE.json'
        if not index_path.exists():
            inventory.append(dict(combination=tag,completed=False,packets=0,fronts=0,reason='Missing '+str(index_path)))
            continue
        idx = inputs.json(index_path); indices[tag] = idx
        require(idx['tag'] == tag and idx['confidence_vector'] == tag_vector(tag), 'Variant identity differs')
        count = 0; runs = 0; issues = []; names = set()
        for ep in idx['evaluations']:
            if not Path(ep).exists():
                issues.append('Missing '+ep); continue
            p = inputs.json(ep); name = p['instance']
            require(name in entries and name not in names, 'Duplicate/unknown instance evaluation')
            names.add(name)
            require(p['completed'] and p['scenario_count'] == 5000 and p['raw_saved']
                    and p['confidence_vector'] == tag_vector(tag), 'Wrong evaluation protocol')
            identity = (p['scenario_seed'], p['scenario_digest'], p['scenario_source'])
            require(scenario_ids.setdefault(name,identity) == identity, 'Combinations use different OOS scenarios')
            require(identity[0] != entries[name]['ccp100_seed'] and Path(identity[2]).name == 'fresh_5000'
                    and identity[2] == plan['scenario_sources'][name]['all_combinations'], 'Wrong independent scenario source')
            require(sorted(r['seed'] for r in p['runs']) == list(SEEDS)
                    and all(r['method']=='ICM_SHARED_SUPERVISED' for r in p['runs']), 'Wrong run panel')
            count += 1; runs += len(p['runs']); packs[tag,name] = (ep,p)
        ok = count == 6 and runs == 18 and len(idx['sources']) == 18 and not issues
        inventory.append(dict(combination=tag,completed=ok,packets=count,fronts=runs,scenario_count=5000,
            same_scenarios=True,source=str(index_path),evaluation_paths=json.dumps(idx['evaluations']),reason='; '.join(issues)))
    require(all(next(r for r in inventory if r['combination']==t)['completed'] for t in TAGS),
            'Requested variants lack completed existing evaluations; no new evaluation performed')

    fronts = {}; configs = {}; runs = {}; optim_digest = {}; profiles = {}
    for tag in TAGS:
        for s in indices[tag]['sources']:
            name, seed = s['instance'], int(s['seed']); k = tag,name,seed; ex = expected[k]
            require(all(s[f] == ex[f] for f in ('front_path','run_path','config_path')), 'Archived source paths differ')
            front = inputs.json(s['front_path'], ex['front_sha256'])
            record = inputs.json(s['run_path'], ex['run_sha256'])
            cfg = inputs.json(s['config_path'], ex['config_sha256'])
            require(len(front)==int(ex['final_plans']) and record['completed'] and record['seed']==seed,
                    'Front/run metadata differs')
            require(record['scenario_digest']==cfg['scenario_digest']
                    and optim_digest.setdefault(name, record['scenario_digest']) == record['scenario_digest'],
                    'Optimisation scenarios differ between combinations/seeds')
            require(cfg['training_size']==100 and cfg['seeds']['training']==entries[name]['ccp100_seed'], 'Wrong optimisation sample')
            vector = cfg.get('confidence_vector', [cfg['alpha']]*3)
            require(vector == tag_vector(tag), 'Config confidence differs')
            profile = {x:cfg['uncertainty'][x] for x in PROFILE_KEYS}
            require(profiles.setdefault(name,profile)==profile, 'Uncertainty distribution differs')
            require(all(r['training_feasible'] for r in front), 'Saved front contains infeasible solutions')
            fronts[k] = front; configs[k] = cfg; runs[k] = (s,record)
    require(set(fronts)==set(expected), 'Incomplete source panel')

    perplan=[]; perrun=[]; selected_rows={}; cache={}
    for tag in TAGS:
        for name in sorted(entries):
            ep,pack = packs[tag,name]
            metas = {m['decision']:m for m in pack['summaries']}
            require(len(metas)==len(pack['summaries']), 'Duplicate metadata IDs')
            for seed in SEEDS:
                k = tag,name,seed; source,record = runs[k]; rr=[]
                membership=[m['decision'] for m in pack['memberships'] if m['seed']==seed and m['method']=='ICM_SHARED_SUPERVISED']
                front_ids=[exact_id(f) for f in fronts[k]]
                require(sorted(membership)==sorted(set(front_ids)), 'Evaluation membership differs')
                for i,f in enumerate(fronts[k]):
                    d=front_ids[i]; md=metas[d]; cachekey=name,d
                    if cachekey not in cache:
                        meta=inputs.json(md['metadata'],md['metadata_sha256'])
                        require(meta['identity']==dict(instance=name,scenario=pack['scenario_digest'],decision=d,save_raw=True), 'Raw identity differs')
                        raw=inputs.bytes(meta['npz_path'],meta['npz_sha256'])
                        with np.load(io.BytesIO(raw),allow_pickle=False) as z:
                            values=z['objectives'].copy()
                        require(values.shape==(3,5000) and np.isfinite(values).all(), 'Invalid existing sample array')
                        metrics=meta['metrics']
                        for j,o in enumerate(OBJECTIVES):
                            require(np.isclose(values[j].mean(),metrics['mean_'+o],rtol=1e-12,atol=1e-8)
                                    and values[j].max()==metrics['max_'+o], 'Saved metrics do not reproduce')
                        require(np.partition(values[2],3999)[3999]==metrics['P80_makespan'], 'P80 rank mismatch')
                        require(0<=metrics['ontime_percent']<=100, 'Invalid on-time rate')
                        # Sorting each existing row once allows exact coverage counts without retaining large arrays.
                        cache[cachekey]=(meta,np.sort(values,axis=1))
                    meta,ordered=cache[cachekey]
                    require(md['ontime_percent']==meta['metrics']['ontime_percent'], 'On-time metadata differs')
                    bounds=[float(f['optimisation_objectives'][o]) for o in OBJECTIVES]
                    require(np.isfinite(bounds).all(), 'Invalid original planned bound')
                    row=dict(combination=tag,configuration=entries[name]['configuration'],instance=name,seed=seed,
                        front_row=i,decision_id=d,source_solution_id=f['source_solution_id'],
                        **{o+'_bound':bounds[j] for j,o in enumerate(OBJECTIVES)},
                        **{o+'_coverage_percent':float(100*np.searchsorted(ordered[j],bounds[j],side='right')/5000) for j,o in enumerate(OBJECTIVES)},
                        ontime_percent=float(meta['metrics']['ontime_percent']),
                        mean5000=float(meta['metrics']['mean_makespan']),P80_5000=float(meta['metrics']['P80_makespan']),max5000=float(meta['metrics']['max_makespan']),
                        source_front=source['front_path'],source_metadata=md['metadata'],source_raw=meta['npz_path'],
                        source_evaluation=ep,scenario_digest=pack['scenario_digest'],optimisation_scenario_digest=record['scenario_digest'])
                    rr.append(row)
                perplan.extend(rr)
                selected_rows[k]=selected(rr,'makespan')
                if tag != WORST:
                    for selector in SELECTORS:
                        perrun.append(dict(combination=tag,configuration=entries[name]['configuration'],instance=name,
                            seed=seed,selection=selector,front_rows=len(rr),**row_summary(rr,selector)))
                print('[ATTRIBUTION-READONLY]',tag,name,seed,'saved plans',len(rr),flush=True)
            cache.clear()

    summary=configuration_summary(perrun,METRICS,('selection','configuration','combination'))
    runlookup={(r['combination'],r['instance'],r['seed'],r['selection']):r for r in perrun}
    pairs=[]; contrasts=[]
    for name in entries:
        for seed in SEEDS:
            for selector in SELECTORS:
                b=runlookup[BASE,name,seed,selector]
                for tag in (TIME,COST):
                    a=runlookup[tag,name,seed,selector]
                    pairs.append(dict(configuration=b['configuration'],instance=name,seed=seed,selection=selector,combination=tag,
                        **{m+'_delta_pp':a[m]-b[m] for m in METRICS}))
                t=runlookup[TIME,name,seed,selector];c=runlookup[COST,name,seed,selector]
                contrasts.append(dict(configuration=b['configuration'],instance=name,seed=seed,selection=selector,
                    time_delta_pp=t['ontime_percent']-b['ontime_percent'],cost_delta_pp=c['ontime_percent']-b['ontime_percent'],
                    time_minus_cost_pp=t['ontime_percent']-c['ontime_percent']))
    pair_summary=configuration_summary(pairs,[m+'_delta_pp' for m in METRICS],('selection','configuration','combination'))
    attribution=configuration_summary(contrasts,('time_delta_pp','cost_delta_pp','time_minus_cost_pp'),('selection','configuration'))
    for r in attribution:
        rr=[x for x in contrasts if (x['selection'],x['configuration'])==(r['selection'],r['configuration'])]
        r.update(time_declines=sum(x['time_delta_pp']<0 for x in rr),cost_declines=sum(x['cost_delta_pp']<0 for x in rr),
                 time_below_cost=sum(x['time_minus_cost_pp']<0 for x in rr))

    max_records={};missing=[]
    for name,entry in entries.items():
        wanted={selected_rows[BASE,name,s]['decision_id']:selected_rows[BASE,name,s] for s in SEEDS}
        try:
            saved,reason=original_maxima(inputs,Path(plan['parent']),entry,wanted,optim_digest[name])
        except FileNotFoundError as exc:
            saved,reason={},'Missing existing optimisation file: '+str(exc.filename)
        max_records.update({(name,k):v for k,v in saved.items()})
        if reason:missing.append(dict(instance=name,item='baseline optimisation maximum',reason=reason))
    time_pairs=[]
    for name in entries:
        for seed in SEEDS:
            base=selected_rows[BASE,name,seed]; bm=max_records.get((name,base['decision_id']))
            for tag in (WORST,TIME):
                new=selected_rows[tag,name,seed]
                r=dict(configuration=base['configuration'],instance=name,seed=seed,comparison=tag,
                    base_decision=base['decision_id'],new_decision=new['decision_id'],
                    base_max100=bm['max100'] if bm else '',new_max100=new['makespan_bound'],
                    base_max100_source=bm['source'] if bm else '',base_max100_row=bm['row'] if bm else '',
                    new_max100_source=new['source_front'],new_max100_row=new['front_row'],
                    base_source_raw=base['source_raw'],new_source_raw=new['source_raw'],
                    optimisation_scenario_digest=optim_digest[name],fresh5000_digest=base['scenario_digest'],
                    **{'base_'+f:base[f] for f in ('mean5000','P80_5000','max5000')},
                    **{'new_'+f:new[f] for f in ('mean5000','P80_5000','max5000')})
                if bm:
                    d=new['makespan_bound']-bm['max100']
                    r.update(optimisation_max_delta_h=d,base_optimisation_max_lower=d>0,
                        near_equal_optimisation_max=math.isclose(new['makespan_bound'],bm['max100'],rel_tol=1e-10,abs_tol=1e-8),
                        new_better_in100_worse_max5000=d<0 and new['max5000']>base['max5000'],
                        base_better_in100_and_max5000=d>0 and base['max5000']<new['max5000'])
                time_pairs.append(r)

    inputs.final_check()
    outputs={'PER_PLAN':perplan,'PER_RUN':perrun,'COVERAGE_SUMMARY':summary,'PAIRED_CHANGES':pairs,
             'PAIRED_SUMMARY':pair_summary,'TIME_VS_COST_PAIRED':contrasts,'ATTRIBUTION_SUMMARY':attribution,
             'OPTIMISATION_OOS_PAIRED':time_pairs,'EVALUATED_VARIANTS_27':inventory}
    if missing:outputs['MISSING_DATA']=missing
    for name,rr in outputs.items():write_csv(out/(name+'.csv'),rr)
    (out/'report.md').write_text('\n'.join(report(root,summary,pair_summary,attribution,time_pairs,inventory,missing))+'\n',encoding='utf-8')
    write_csv(out/'SOURCE_MANIFEST.csv',list(inputs.files.values()))
    inputs.final_check()
    write_json(out/'COMPLETE.json',dict(completed=not missing,statistics_finished=True,missing_items=missing,
        fronts=72,paired_time_comparisons=len(time_pairs),new_evaluations=0,new_optimisations=0,new_training=0,
        finished_utc=datetime.now(timezone.utc).isoformat()))
    with zipfile.ZipFile(out.with_suffix('.zip'),'x',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p.is_file():z.write(p,out.name+'/'+p.name)
    print((out/'report.md').read_text(),flush=True)
    print('[ATTRIBUTION-READONLY]','COMPLETE' if not missing else 'PARTIAL: missing data listed',out,flush=True)
    print('ZIP:',out.with_suffix('.zip'),flush=True)


def table(headers,rows):
    return ['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+[
        '| '+' | '.join(str(v) for v in r)+' |' for r in rows]


def fmt(r,f):
    return f"{r[f+'_median']:.4f} [{r[f+'_q25']:.4f}, {r[f+'_q75']:.4f}]"


def report(root,summary,pair_summary,attribution,time_pairs,inventory,missing):
    lines=['# 置信水平单因素归因与优化/独立情景比较','',
        f'数据源：`{root}`。只读取原final front、metadata、目标数组和旧optimization_100块；新增评价、优化、训练均为0。',
        '三种选择：front_median为每运行先取整个保存前沿的中位数；两种极值方案分别按原100情景的最小makespan bound和最小cost bound选择，并列按决策哈希、方案ID、原行号。汇总为配置内6运行的中位数[25%,75%]，IQR用Hyndman–Fan type 7线性插值。',
        '覆盖率按各方案自身的原计划bound计算actual≤bound；整批准时率为batch–scenario对中整批准时的比例，批次等权。配对变化统一为百分点（新组合减全0.8），先同实例同种子相减，再汇总。','',
        '## 1. 两个单因素组合的覆盖率与准时率','']
    for selector in SELECTORS:
        lines+=['### '+selector,'']
        rr=[r for r in summary if r['selection']==selector]
        lines+=table(['配置','组合','成本覆盖率%','完工时间覆盖率%','排放覆盖率%','整批准时率%'],
            [[r['configuration'],r['combination']]+[fmt(r,m) for m in METRICS] for r in rr])+['']
        pp=[r for r in pair_summary if r['selection']==selector]
        lines+=table(['配置','新组合','成本覆盖Δ百分点','时间覆盖Δ百分点','排放覆盖Δ百分点','准时率Δ百分点'],
            [[r['configuration'],r['combination']]+[fmt(r,m+'_delta_pp') for m in METRICS] for r in pp])+['']
    lines+=['### αT与αC的比较','',
        '以下T=仅αT升至1，C=仅αC升至1；T−C由相同实例、种子的两个单因素结果直接相减。负值表示T组准时率较低。三个汇总对象分别解释，不把一类代表方案的结论推广到整个前沿。','']
    lines+=table(['选择','配置','T对基准Δ百分点','C对基准Δ百分点','T−C百分点','T下降/6','C下降/6','T低于C/6'],
        [[r['selection'],r['configuration'],fmt(r,'time_delta_pp'),fmt(r,'cost_delta_pp'),fmt(r,'time_minus_cost_pp'),
          r['time_declines'],r['cost_declines'],r['time_below_cost']] for r in attribution])
    for selector in SELECTORS:
        lines+=['',f'- {selector}：']
        for r in (r for r in attribution if r['selection']==selector):
            t,c=r['time_delta_pp_median'],r['cost_delta_pp_median']
            if t>=0 and c>=0: conclusion='两个单因素的配对变化中位数均未下降'
            elif t<c: conclusion='单因素结果中，提高αT对应的准时率下降更大（或αC未下降）'
            elif c<t: conclusion='单因素结果中，提高αC对应的准时率下降更大（或αT未下降）'
            else: conclusion='两个单因素的配对变化中位数相同'
            lines.append(f"  - {r['configuration']}：{conclusion}；T {t:+.4f}，C {c:+.4f}个百分点。")
    lines+=['','这是观察到的单因素对比，不能将全1的总变化分摊为两个相加的贡献：全1还改变αE，且可能有交互作用。全0.8沿用主实验模型，而其余组合重训并固定原最终门控，原已记录的选择流程差异也没有被本次统计消除。','',
        '## 2. 最小完工时间方案：原100情景最大值与fresh_5000','',
        '全0.8的100情景最大值来自主实验既有optimization_100块的maxima列，经决策ID、情景摘要、P80复现和文件哈希核对；绝不把P80当成最大值。全1和(0.8,0.8,1)的原time bound已是100情景最大值。两方案的优化情景摘要完全相同。','']
    for tag in (WORST,TIME):
        rr=[r for r in time_pairs if r['comparison']==tag]
        lines+=['### 全0.8 → '+tag,'']
        vals=[]
        for r in rr:
            pair=lambda f:f"{r['base_'+f]:.4f} → {r['new_'+f]:.4f}"
            opt=(f"{r['base_max100']:.4f}" if r['base_max100']!='' else '缺失')+f" → {r['new_max100']:.4f}"
            low='缺失' if 'base_optimisation_max_lower' not in r else ('是' if r['base_optimisation_max_lower'] else '否')
            vals.append([r['instance']+'/'+str(r['seed']),opt,pair('mean5000'),pair('P80_5000'),pair('max5000'),low])
        lines+=table(['实例/种子','原100最大值h','fresh均值h','fresh P80 h','fresh最大值h','全0.8原100最大值更低'],vals)+['']
        usable=[r for r in rr if 'base_optimisation_max_lower' in r]
        lines.append(f"完整可判定配对{len(usable)}/18；全0.8原100最大值更低{sum(r['base_optimisation_max_lower'] for r in usable)}对；新方案原100最大值更低、但fresh_5000最大值更高{sum(r['new_better_in100_worse_max5000'] for r in usable)}对。")
    lines+=['','判读规则：如果全0.8方案在相同100情景下的最大值更低，则它是已知更好的时间端点候选，说明新搜索的最小时间端点没有达到这个已知候选；这不意味着三个目标上都被支配。如果新方案在100情景下最大值较低、在fresh_5000下反而较高，则出现样本内优势未泛化的反转；符合样本依赖的表现，但单凭此比较不能把所有差异唯一归为过拟合。两类现象可以并存。',
        '原始比较不添加容差；CSV另标记是否在原复现容差rtol=1e-10、atol=1e-8以内接近，极小数值差异不宜作机制结论。','',
        '## 3. 27组的已有fresh_5000复评','']
    lines+=table(['组合','已有完整复评','实例包数','运行前沿数'],
        [[r['combination'],'是' if r['completed'] else '否',r['packets'],r['fronts']] for r in inventory])
    lines+=['',f"完整复评组合 {sum(r['completed'] for r in inventory)}/27。全清单来自VARIANT_COMPLETE和EVALUATION元数据；本次仅对所需4组合读取逐方案原始数组，未重读其余23组合全部原始数组。",'',
        '## 缺失与来源','']
    if missing:
        lines+=['仍有以下缺失，相关比较留空，不能宣称三项全部完成：']+[f"- {r['instance']}：{r['reason']}" for r in missing]
    else:lines.append('上述所需字段均已从原文件读取。')
    lines+=['','PER_PLAN逐方案保存原bound、覆盖率、准时率及具体来源；PER_RUN为三种选择的逐运行结果；PAIRED_CHANGES和TIME_VS_COST_PAIRED为配对变化；OPTIMISATION_OOS_PAIRED记录每个最大值的文件和行号。SOURCE_MANIFEST列出所有读入文件及SHA-256。全部输出为新目录，不修改旧文件。']
    return lines


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=DEFAULT_ROOT);ap.add_argument('--out',type=Path)
    a=ap.parse_args(); stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out=(a.out or SERVER_EXP/'analysis_check/pooled'/('confidence_attribution_5000_'+stamp)).resolve()
    require(not out.exists() and not out.with_suffix('.zip').exists(),'Refusing to overwrite output')
    require(a.root.resolve() not in out.parents and out not in a.root.resolve().parents,'Output overlaps inputs')
    out.mkdir(parents=True)
    try:
        for name in ('analyze.py','attribute.py','EXPECTED_ATTRIBUTION_FRONTS.csv'):
            (out/name).write_bytes(Path(__file__).with_name(name).read_bytes())
        run(a.root.resolve(),out)
    except Exception as exc:
        write_json(out/'FAILED.json',dict(completed=False,error=type(exc).__name__+': '+str(exc),new_evaluations=0,new_optimisations=0,new_training=0))
        raise


if __name__=='__main__':main()
