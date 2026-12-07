#!/usr/bin/env python3
"""Diagnose saved coverage/arrivals/routes only; never evaluate or optimise plans."""
import argparse
import csv
import io
import json
import math
import sys
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from analyze import (Inputs, require, canonical, exact_id, quartiles, write_csv, write_json,
                     DEFAULT_ROOT, SERVER_EXP, PLAN_SHA, TAGS, CONFIGS, SEEDS, OBJECTIVES)

sys.dont_write_bytecode = True
PREVIOUS = SERVER_EXP / 'analysis_check/pooled/bound_coverage_5000_20261207T115642630347Z'
EXTRA_TAGS = ('a80_80_100', 'a100_80_80')
BOUND_FIELDS = ('cost_bound_USD', 'emission_bound_g', 'makespan_bound_h')
COMPARE = ('mean_makespan_h', 'P80_makespan_h', 'max_makespan_h', 'ontime_percent',
           'mean_positive_lateness_per_batch_h', 'mean_late_batches', 'all_batches_ontime_percent')


def read_csv(inputs, path):
    return list(csv.DictReader(io.StringIO(inputs.bytes(path).decode('utf-8-sig'))))


def key(row):
    return row['combination'], row['instance'], int(row['seed'])


def selected_minimum(rows, field):
    low = min(float(r[field]) for r in rows)
    ties = [r for r in rows if float(r[field]) == low]
    return min(ties, key=lambda r: (r['decision_id'], r['source_solution_id'], int(r['front_row'])))


def order_stat(a, q):
    a = np.asarray(a)
    return float(np.partition(a, math.ceil(len(a)*q)-1)[math.ceil(len(a)*q)-1])


def array_statistics(values, arrivals, deadlines):
    require(values.shape == (3, 5000) and np.isfinite(values).all(), 'Bad 5000-scenario objectives')
    require(arrivals.shape == (len(deadlines), 5000) and np.isfinite(arrivals).all(), 'Bad batch arrivals')
    require(np.array_equal(arrivals.max(axis=0), values[2]), 'Batch last arrivals do not reproduce makespan')
    residual = arrivals - np.asarray(deadlines)[:, None]
    late = np.maximum(residual, 0.)
    indicator = residual > 0
    result = dict(mean_makespan_h=float(values[2].mean()), P80_makespan_h=order_stat(values[2], .8),
                  max_makespan_h=float(values[2].max()), ontime_percent=float(100*(~indicator).mean()),
                  all_batches_ontime_percent=float(100*np.all(~indicator, axis=0).mean()),
                  mean_positive_lateness_per_batch_h=float(late.mean()),
                  mean_total_positive_lateness_h=float(late.sum(axis=0).mean()),
                  mean_late_batches=float(indicator.sum(axis=0).mean()),
                  mean_batch_arrival_h=float(arrivals.mean()))
    require(abs(result['mean_late_batches']-len(deadlines)*(1-result['ontime_percent']/100)) < 1e-10,
            'Late-batch count/on-time identity failed')
    return result, residual, late, indicator


def equality_statistics(values, bounds):
    rows = []
    for j, objective in enumerate(OBJECTIVES):
        a = values[j]; bound = bounds[j]
        lt = int(np.count_nonzero(a < bound)); eq = int(np.count_nonzero(a == bound))
        le = int(np.count_nonzero(a <= bound))
        require(lt+eq == le, 'Strict/equal/inclusive identity failed')
        unique, counts = np.unique(a, return_counts=True)
        rows.append(dict(objective=objective, bound=bound, less_count=lt, equal_count=eq, le_count=le,
            less_percent=100*lt/len(a), equal_percent=100*eq/len(a), le_percent=100*le/len(a),
            unique_outcomes=len(unique), largest_atom_percent=float(100*counts.max()/len(a))))
    return rows


def route_allocations(front_row, entry):
    batches = {int(b['batch_id']): b for b in entry['batches']}
    out = {}
    for block in front_row['decision']:
        bid = int(block['batch_id']); bt = batches[bid]; by_path = {}
        for a in block['allocations']:
            if float(a['share']) <= 1e-12:
                continue
            identity = json.dumps([a['nodes'], a['modes']], ensure_ascii=False, separators=(',', ':'))
            r = by_path.setdefault(identity, dict(nodes=a['nodes'], modes=a['modes'], share=0.))
            r['share'] += float(a['share'])
        require(abs(sum(r['share'] for r in by_path.values())-1) < 1e-6, 'Route shares do not sum to one')
        for identity, r in by_path.items():
            out[bid, identity] = dict(r, quantity=float(bt['quantity']), flow_teu=float(bt['quantity'])*r['share'])
    require({k[0] for k in out} == set(batches), 'Missing batch route')
    return out


def mode_shares(meta):
    rows = [r for r in meta['routes'] if r['metric'] == 'mode_TEU_km_share']
    d = {r['item']: 100*float(r['value']) for r in rows}
    require(len(rows) == 3 and set(d) == {'road', 'rail', 'water'} and abs(sum(d.values())-100) < 1e-6,
            'Missing/inconsistent saved mode TEU-km shares')
    return d


def markdown_table(headers, rows):
    return ['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |'] + [
        '| '+' | '.join(str(x) for x in row)+' |' for row in rows]


def pretty(value):
    q = quartiles(value)
    return f"{q['median']:.4f} [{q['q25']:.4f}, {q['q75']:.4f}]"


def analyze(root, previous, out):
    inputs = Inputs()
    complete = inputs.json(previous/'COMPLETE.json')
    require(complete['completed'] and complete['runs']==54 and complete['evaluation_scenarios']==5000,
            'Previous coverage computation incomplete or different scope')
    plan = inputs.json(root/'PLAN.json')
    require(plan['sha256']==PLAN_SHA==canonical({k:v for k,v in plan.items() if k!='sha256'}), 'Study plan changed')
    entries = {e['instance_id']: e for e in plan['entries']}
    expected = {key(r):r for r in read_csv(inputs, Path(__file__).with_name('EXPECTED_FRONTS.csv'))}
    perplan = read_csv(inputs, previous/'PER_PLAN.csv')
    groups = defaultdict(list)
    for r in perplan: groups[key(r)].append(r)
    require(set(groups)==set(expected) and len(groups)==54 and len(perplan)==3507, 'Coverage panel differs from verified archive')
    all_fronts = {}; scenario_ids = {}; source_packets = {}
    for rk, rr in groups.items():
        ex = expected[rk]; sample = rr[0]; name = rk[1]
        front = inputs.json(sample['source_front'], ex['front_sha256'])
        require(len(rr)==len(front)==int(ex['final_plans']), 'Saved front count mismatch')
        seen = set()
        for row in rr:
            fi = int(row['front_row']); f = front[fi]
            require(fi not in seen and exact_id(f)==row['decision_id'] and f['source_solution_id']==row['source_solution_id'], 'Coverage row/source decision mismatch')
            seen.add(fi)
            require([float(row[k]) for k in BOUND_FIELDS]==[f['optimisation_objectives'][k] for k in OBJECTIVES], 'Original planned bound changed')
        ep = sample['source_evaluation']
        if ep not in source_packets: source_packets[ep] = inputs.json(ep)
        pack = source_packets[ep]
        require(pack['completed'] and pack['scenario_count']==5000 and pack['raw_saved'], 'Wrong evaluation packet')
        identity = (pack['scenario_seed'], pack['scenario_digest'], pack['scenario_source'])
        require(scenario_ids.setdefault(name,identity)==identity and pack['scenario_seed']!=entries[name]['ccp100_seed'], 'Nonshared/nonindependent scenarios')
        require(Path(pack['scenario_source']).name=='fresh_5000', 'Not fresh_5000')
        require(all(r['scenario_digest']==pack['scenario_digest'] for r in rr), 'Coverage/scenario packet identity differs')
        require(all([float(r[f]) for f in ('alpha_cost','alpha_emission','alpha_makespan')]
                    == [int(x)/100 for x in rk[0][1:].split('_')] for r in rr), 'Coverage confidence identity differs')
        all_fronts[rk] = front

    def raw(row, arrival=False):
        mp = inputs.json(row['source_metrics'], row['source_metrics_sha256'])
        require(mp['identity']==dict(instance=row['instance'], scenario=row['scenario_digest'], decision=row['decision_id'], save_raw=True), 'Raw identity mismatch')
        require(mp['npz_sha256']==row['source_raw_sha256'] and mp['npz_path']==row['source_raw'], 'Raw provenance differs')
        data = inputs.bytes(row['source_raw'], row['source_raw_sha256'])
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            values = z['objectives'].copy()
            arrivals = z['batch_arrivals'].copy() if arrival else None
            ids = [int(x) for x in z['batch_ids'].tolist()] if arrival else None
        require(values.shape==(3,5000) and np.isfinite(values).all(), 'Invalid objective array')
        if arrival: require(ids==[int(x) for x in mp['batch_order']], 'Batch order differs')
        require(abs(float(row['ontime_percent'])-float(mp['metrics']['ontime_percent']))<1e-10, 'Saved on-time value changed')
        return values, arrivals, ids, mp

    selected = {}; individual = []; batch_rows = []; allocation_rows = []
    for rk in sorted(groups):
        if rk[0] not in ('a80_80_80','a100_100_100'): continue
        rr = groups[rk]; row = selected_minimum(rr,'makespan_bound_h')
        values, arrivals, ids, meta = raw(row, True)
        e = entries[row['instance']]; batches = {int(b['batch_id']):b for b in e['batches']}
        require(set(ids)==set(batches), 'Arrival array missing batches')
        deadlines = [float(batches[i]['LT']) for i in ids]
        stats, residual, late, indicator = array_statistics(values,arrivals,deadlines)
        require(abs(stats['ontime_percent']-float(row['ontime_percent']))<1e-9, 'Arrival-based on-time rate does not reproduce saved rate')
        for field, saved in [('mean_makespan_h','mean_makespan'),('P80_makespan_h','P80_makespan'),('max_makespan_h','max_makespan')]:
            require(abs(stats[field]-float(meta['metrics'][saved]))<1e-8, 'Makespan summaries do not reproduce metadata')
        common = dict(combination=rk[0], configuration=row['configuration'], instance=rk[1], seed=rk[2],
                      decision_id=row['decision_id'], planned_makespan_bound_h=float(row['makespan_bound_h']),
                      source_front=row['source_front'], source_raw=row['source_raw'], source_metadata=row['source_metrics'])
        modes = mode_shares(meta)
        record = dict(common, **stats, **{m+'_TEU_km_percent':v for m,v in modes.items()})
        individual.append(record)
        front_row = all_fronts[rk][int(row['front_row'])]
        allocation = route_allocations(front_row,e)
        selected[rk] = dict(row=record, allocation=allocation, batches={}, front=front_row)
        for j,bid in enumerate(ids):
            bt = batches[bid]; count = int(indicator[j].sum())
            b = dict(common, batch_id=bid, quantity_teu=float(bt['quantity']), deadline_h=deadlines[j],
                     mean_arrival_h=float(arrivals[j].mean()), P80_arrival_h=order_stat(arrivals[j],.8),
                     max_arrival_h=float(arrivals[j].max()), mean_signed_arrival_minus_deadline_h=float(residual[j].mean()),
                     mean_positive_lateness_h=float(late[j].mean()), late_scenarios=count,
                     late_probability_percent=100*count/5000,
                     mean_lateness_given_late_h=float(late[j][indicator[j]].mean()) if count else '')
            batch_rows.append(b);selected[rk]['batches'][bid]=b
        for (bid,path_id),a in allocation.items():
            allocation_rows.append(dict(common,batch_id=bid,route_key=path_id,nodes=json.dumps(a['nodes'],ensure_ascii=False),
                modes=json.dumps(a['modes']),share=a['share'],flow_teu=a['flow_teu']))
        print('[ARRIVAL-READONLY]',len(individual),'/36',rk,flush=True)

    pairs=[]; batch_pairs=[]; route_diffs=[]; route_summary=[]
    for cfg in CONFIGS:
        for i in (1,2):
            name=f'joint-confirm-{cfg}-{i:03d}'
            for seed in SEEDS:
                lo=selected['a80_80_80',name,seed];hi=selected['a100_100_100',name,seed]
                base=dict(configuration=cfg,instance=name,seed=seed,decision_080=lo['row']['decision_id'],decision_100=hi['row']['decision_id'])
                row=dict(base)
                for field in COMPARE:
                    a,b=lo['row'][field],hi['row'][field]
                    row.update({field+'_080':a,field+'_100':b,field+'_delta':b-a})
                row.update(sample_max_lower=row['max_makespan_h_delta']<0,
                    max_lower_mean_higher=row['max_makespan_h_delta']<0 and row['mean_makespan_h_delta']>0,
                    max_lower_P80_higher=row['max_makespan_h_delta']<0 and row['P80_makespan_h_delta']>0,
                    ontime_lower=row['ontime_percent_delta']<0)
                pairs.append(row)
                for bid,a in lo['batches'].items():
                    b=hi['batches'][bid];r=dict(base,batch_id=bid,deadline_h=a['deadline_h'],quantity_teu=a['quantity_teu'])
                    require((a['deadline_h'],a['quantity_teu'])==(b['deadline_h'],b['quantity_teu']), 'Paired cargo/deadline differs')
                    for field in ('mean_arrival_h','P80_arrival_h','max_arrival_h','mean_positive_lateness_h','late_probability_percent'):
                        r.update({field+'_080':a[field],field+'_100':b[field],field+'_delta':b[field]-a[field]})
                    batch_pairs.append(r)
                total_teu=sum(float(b['quantity']) for b in entries[name]['batches']);moved=0.
                for route in sorted(set(lo['allocation'])|set(hi['allocation'])):
                    a=lo['allocation'].get(route);b=hi['allocation'].get(route);desc=a or b
                    f0=a['flow_teu'] if a else 0.;f1=b['flow_teu'] if b else 0.;moved+=abs(f1-f0)/2
                    route_diffs.append(dict(base,batch_id=route[0],nodes=json.dumps(desc['nodes'],ensure_ascii=False),
                        modes=json.dumps(desc['modes']),share_080=a['share'] if a else 0.,share_100=b['share'] if b else 0.,
                        flow_teu_080=f0,flow_teu_100=f1,flow_teu_delta=f1-f0))
                r=dict(base,reallocated_teu=moved,reallocated_teu_percent=100*moved/total_teu)
                for m in ('road','rail','water'):
                    f=m+'_TEU_km_percent';r.update({f+'_080':lo['row'][f],f+'_100':hi['row'][f],f+'_delta_pp':hi['row'][f]-lo['row'][f]})
                route_summary.append(r)

    # Exact equality for every saved S2 plan, not only selected representatives.
    equality=[]; equality_runs=[]
    for rk,rr in sorted(groups.items()):
        if rr[0]['configuration']!='S2':continue
        own=[]
        for row in rr:
            values,_,_,_=raw(row)
            stats=equality_statistics(values,[float(row[f]) for f in BOUND_FIELDS])
            alpha=float(row['alpha_cost']);reference=100*math.ceil(100*alpha)/101
            for s in stats:
                require(s['le_count']==int(row[s['objective']+'_covered_scenarios']), 'Coverage count does not reproduce previous result')
                r=dict(combination=rk[0],instance=rk[1],seed=rk[2],front_row=int(row['front_row']),
                       decision_id=row['decision_id'],alpha=alpha,theory_percent=reference,**s,
                       source_raw=row['source_raw'],source_front=row['source_front'])
                equality.append(r);own.append(r)
        min_time=selected_minimum(rr,'makespan_bound_h');min_cost=selected_minimum(rr,'cost_bound_USD')
        for selection,pick in [('front_median',None),('minimum_makespan_bound',min_time),('minimum_cost_bound',min_cost)]:
            for objective in OBJECTIVES:
                chosen=[r for r in own if r['objective']==objective and (pick is None or r['front_row']==int(pick['front_row']))]
                r=dict(combination=rk[0],instance=rk[1],seed=rk[2],selection=selection,objective=objective,
                       theory_percent=reference,plans=len(chosen))
                for f in ('less_percent','equal_percent','le_percent','unique_outcomes','largest_atom_percent'):
                    r[f]=quartiles([x[f] for x in chosen])['median']
                r['ties_cross_theory']=r['less_percent']<=reference<r['le_percent']
                equality_runs.append(r)
        print('[EQUALITY-READONLY]',rk,'plans',len(rr),flush=True)
    equality_summary=[]
    for tag in TAGS:
        for selection in ('front_median','minimum_makespan_bound','minimum_cost_bound'):
            for obj in OBJECTIVES:
                rr=[r for r in equality_runs if (r['combination'],r['selection'],r['objective'])==(tag,selection,obj)]
                require(len(rr)==6,'Incomplete equality run panel')
                r=dict(combination=tag,selection=selection,objective=obj,theory_percent=rr[0]['theory_percent'],
                       runs=6,ties_cross_theory_runs=sum(x['ties_cross_theory'] for x in rr))
                for f in ('less_percent','equal_percent','le_percent','unique_outcomes','largest_atom_percent'):
                    r.update({f+'_'+k:v for k,v in quartiles([x[f] for x in rr]).items()})
                equality_summary.append(r)

    # Inventory only for the two requested extra combinations. No objective evaluation.
    inventory=[]
    for tag in EXTRA_TAGS:
        idx=inputs.json(root/'variants'/tag/'VARIANT_COMPLETE.json')
        require(len(idx['sources'])==18 and len(idx['evaluations'])==6,'Extra variant incomplete')
        for ep in idx['evaluations']:
            pack=inputs.json(ep);name=pack['instance']
            print('[EXISTING-READONLY]',tag,name,'verifying saved array hashes',flush=True)
            require(pack['completed'] and pack['raw_saved'] and pack['scenario_count']==5000,'Missing completed 5000 evaluation')
            require((pack['scenario_seed'],pack['scenario_digest'],pack['scenario_source'])==scenario_ids[name], 'Extra variant used different scenarios')
            require(sorted(int(r['seed']) for r in pack['runs'])==list(SEEDS),'Missing extra seeds')
            taskfile=Path(ep).parent/'TASK_COMPLETE.json';progressfile=Path(ep).parent/'PROGRESS.json'
            task=inputs.json(taskfile) if taskfile.exists() else {};progress=inputs.json(progressfile) if progressfile.exists() else {}
            # Confirm all saved raw arrays exist with their recorded hashes; never regenerate them.
            for r in pack['summaries']:
                mp=inputs.json(r['metadata'],r['metadata_sha256'])
                require(mp['identity']==dict(instance=name,scenario=pack['scenario_digest'],decision=r['decision'],save_raw=True),'Extra raw identity differs')
                inputs.bytes(mp['npz_path'],mp['npz_sha256'])
            inventory.append(dict(combination=tag,instance=name,completed=True,search_runs=len(pack['runs']),
                saved_front_rows=sum(r['final_plans'] for r in pack['runs']),scenario_count=5000,
                scenario_digest=pack['scenario_digest'],same_scenarios=True,raw_plans_verified=len(pack['summaries']),
                historical_worker_seconds=task.get('worker_seconds',''),
                historical_evaluation_loop_seconds=progress.get('elapsed_seconds',''),
                evaluation_source=ep,timing_source=str(taskfile) if taskfile.exists() else '',
                evaluation_loop_timing_source=str(progressfile) if progressfile.exists() else ''))

    inputs.final_check()
    for name,rows in [('SELECTED_PER_RUN',individual),('BATCH_DELAYS',batch_rows),('PAIRED_RUNS',pairs),
                      ('BATCH_PAIRED',batch_pairs),('SELECTED_ALLOCATIONS',allocation_rows),('ROUTE_DIFFS',route_diffs),
                      ('ROUTE_PAIR_SUMMARY',route_summary),('S2_EQUALITY_PER_PLAN',equality),
                      ('S2_EQUALITY_PER_RUN',equality_runs),('S2_EQUALITY_SUMMARY',equality_summary),('EXISTING_EXTRA_EVALUATIONS',inventory)]:
        write_csv(out/(name+'.csv'),rows)
    report=make_report(root,previous,pairs,individual,route_summary,route_diffs,batch_pairs,equality_summary,equality,inventory)
    (out/'report.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    write_csv(out/'SOURCE_MANIFEST.csv',list(inputs.files.values()))
    inputs.final_check()
    write_json(out/'COMPLETE.json',dict(completed=True,selected_plans=36,paired_runs=18,
        S2_plan_objective_rows=len(equality),extra_existing_fronts=36,new_evaluations=0,new_searches=0,
        source_coverage=str(previous),finished_utc=datetime.now(timezone.utc).isoformat()))
    archive=out.with_suffix('.zip')
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f.is_file():z.write(f,out.name+'/'+f.name)
    print('\n'.join(report),flush=True)
    print('\n[DIAGNOSTIC-READONLY] COMPLETE',out,'\nZIP:',archive,flush=True)


def make_report(root,previous,pairs,individual,route_summary,route_diffs,batch_pairs,equality_summary,equality,inventory):
    lines=['# 既有5,000情景：准时率、极值方案和bound相等值检查','',
        '只读取已有目标数组、批次到达数组和决策；新增评价、优化、训练均为0。',
        f'输入实验：`{root}`。此前覆盖率统计：`{previous}`。精确文件及哈希见SOURCE_MANIFEST.csv。','',
        '## 1. 定义','',
        '设 A[b,s] 为情景s下batch b所有正份额拆分部分到达时间的最大值，LT[b]为交货期限。',
        '- 已有whole-batch on-time rate = 100/(B×5000) × Σ_b Σ_s 1(A[b,s]≤LT[b])，即每情景准时批次占比再平均；批次等权，不按TEU加权。',
        '- “所有批次都准时的情景比例”另为100/5000 × Σ_s 1(对所有b均有A[b,s]≤LT[b])。两者不同，本报告另存后者供核对。',
        '- 原代码：formal_icm_s0_v1/src/baseline_uncertainty.py:2372取拆分部分的最晚到达；:2448计算逐批准时概率；sensitivity_phase2_v1/evaluation.py:26对批次等权平均，:28–37保存并核对批次最后到达。',
        '- 原计划bound用100优化值的sorted[ceil(100α)−1]，不插值：α=.5取第50小，α=.8取第80小，α=1取第100小。定义见baseline_uncertainty.py:393–401及adapter.py:9–17。',
        '- 连续iid且预先固定方案时，独立新情景被第k小值覆盖的边际概率为k/101：50/101=49.504950%，80/101=79.207921%，100/101=99.009901%。这是对优化样本和新情景共同取概率的参照，给定一批样本的条件覆盖率不必等于它。优化选出的方案不自动享有该等式，离散点/并列值也会改变精确等式。',
        '- 本报告始终使用fresh_5000，与第6.9节fresh_1000不是同一组。','',
        '## 2. 最小完工时间bound方案：全0.8与全1配对','',
        '保持上一轮的选法：每运行取原100优化情景上makespan bound最小的方案，并列按决策哈希/方案ID/原行号选择，不按样本外结果选优。以下所有箭头为同实例同种子的0.8→1，样本最大值仅指现有5,000情景中的最大值。','']
    headers=['配置/实例/种子','均值h','P80 h','样本最大值h','整批准时率%','每批平均正延误h','平均迟到批次数']
    rows=[]
    for r in pairs:
        identity=f"{r['configuration']}/{r['instance'][-3:]}/{r['seed']}"
        rows.append([identity]+[f"{r[f+'_080']:.4f} → {r[f+'_100']:.4f}" for f in COMPARE[:6]])
    lines+=markdown_table(headers,rows)+['',
        '延误定义为max(A[b,s]−LT[b],0)，按全部5,000情景平均，准时情景记0；逐批结果见BATCH_DELAYS.csv。平均迟到批次数为各情景迟到批次数的平均，与B×(1−准时率)逐运行核对一致。不是只对迟到样本取平均；该条件均值另列。','',
        '### 是否出现“样本最大值降低、一般情况下推迟”','']
    for cfg in CONFIGS:
        rr=[r for r in pairs if r['configuration']==cfg]
        lines.append(f"- {cfg}：6对中样本最大值下降{sum(r['sample_max_lower'] for r in rr)}对；同时均值上升{sum(r['max_lower_mean_higher'] for r in rr)}对；同时P80上升{sum(r['max_lower_P80_higher'] for r in rr)}对；整批准时率下降{sum(r['ontime_lower'] for r in rr)}对。")
    n=sum(r['max_lower_mean_higher'] for r in pairs)
    lines+=['',f'18对中，严格满足“样本最大值下降且均值上升”的为{n}对。'+('全部配对均呈现这一具体权衡。' if n==18 else '不能将这一具体权衡作为所有配对的统一解释。'),
        '三个置信水平同时改变，且两组模型训练/选择流程存在已记录差异；这些是方案表现与路线变化的配对描述，不是单独改变αT的因果效应。','',
        '### 运输方式与路径','',
        '运输方式使用已有metadata中的TEU-km份额（各方式合计100%）。路线变动量=各批次各路径TEU流量绝对差之和的一半；同路径以完整节点和方式序列识别，忽略路径编号别名。','']
    lines+=markdown_table(['配置/实例/种子','改配路径TEU%','公路份额Δ百分点','铁路份额Δ百分点','水运份额Δ百分点'],
        [[f"{r['configuration']}/{r['instance'][-3:]}/{r['seed']}",f"{r['reallocated_teu_percent']:.4f}"]+
         [f"{r[m+'_TEU_km_percent_delta_pp']:+.4f}" for m in ('road','rail','water')] for r in route_summary])
    lines+=['','以下逐配置选准时率下降最多的一对（若均未下降则为变化最小的一对），列出绝对流量变化最大的三条批次路径，供定位；全部路线变化见ROUTE_DIFFS.csv。']
    for cfg in CONFIGS:
        r=min((r for r in pairs if r['configuration']==cfg),key=lambda r:(r['ontime_percent_delta'],r['instance'],r['seed']))
        change=[x for x in route_diffs if (x['instance'],x['seed'])==(r['instance'],r['seed']) and x['flow_teu_delta']!=0]
        change=sorted(change,key=lambda x:(-abs(x['flow_teu_delta']),x['batch_id'],x['nodes']))[:3]
        lines+=['',f"- {cfg} {r['instance']} seed {r['seed']}，准时率变化{r['ontime_percent_delta']:+.4f}个百分点："]
        if not change:lines.append('  - 保存路径/份额无变化。')
        for x in change:
            lines.append(f"  - batch {x['batch_id']}，{' → '.join(json.loads(x['nodes']))}；方式{'/'.join(json.loads(x['modes']))}；TEU {x['flow_teu_080']:.4f} → {x['flow_teu_100']:.4f}。")
        bp=sorted((x for x in batch_pairs if (x['instance'],x['seed'])==(r['instance'],r['seed'])),key=lambda x:-x['mean_positive_lateness_h_delta'])[:3]
        lines.append('  - 平均正延误增加最多的批次：'+ '；'.join(f"batch {x['batch_id']}：{x['mean_positive_lateness_h_080']:.4f} → {x['mean_positive_lateness_h_100']:.4f} h" for x in bp)+'。')
    lines+=['','已有决策保存路径及份额、原始数组保存批次最后到达时间；没有逐情景实际班列编号/换装等待分解时，不把某条路径变化直接断言为错过某班列造成的延误。','',
        '## 3. 另两组的复评状态与所需时间','',
        '下列36份前沿已完成同一组fresh_5000复评，并核对各方案原始NPZ哈希。因此无需新增复评；新增复评任务数为0，也无需估算一轮重复计算的耗时。下面只照录已有计时，不运行计时实验。','']
    timing=[]
    for tag in EXTRA_TAGS:
        rr=[r for r in inventory if r['combination']==tag]
        require(len(rr)==6 and sum(r['search_runs'] for r in rr)==18,'Missing extra evaluation panel')
        workers=[r['historical_worker_seconds'] for r in rr]
        loops=[r['historical_evaluation_loop_seconds'] for r in rr]
        timing.append([tag,18,sum(r['saved_front_rows'] for r in rr),
                       f"{sum(workers):.6f}" if all(isinstance(t,(int,float)) for t in workers) else '未保存完整计时',
                       f"{sum(loops):.6f}" if all(isinstance(t,(int,float)) for t in loops) else '未保存完整计时'])
    lines+=markdown_table(['组合','已有前沿数','保存方案条目数','六任务worker_seconds合计','六复评循环elapsed_seconds合计'],timing)
    lines+=['','worker_seconds包含当时任务的初始化、原优化目标复核、读取/写入及复评；循环计时可能包含缓存复用。这些累计值不是当时并行作业墙钟时间，也不是新机器运行时间的预测。精确来源见EXISTING_EXTRA_EVALUATIONS.csv。','',
        '## 4. S2：实际值恰等于bound的比例','',
        '对每方案直接比较原始浮点值 actual == bound，不先四舍五入，不使用isclose。分别输出 <、=、<=；逐方案验证 <=计数=<计数+=计数。表内仍是运行内前沿中位数，再对六运行取中位数[IQR]。','']
    rows=[]
    for r in equality_summary:
        if r['selection']!='front_median':continue
        fmt=lambda field:f"{r[field+'_median']:.6f} [{r[field+'_q25']:.6f}, {r[field+'_q75']:.6f}]"
        rows.append([r['combination'],r['objective'],fmt('less_percent'),fmt('equal_percent'),fmt('le_percent'),r['ties_cross_theory_runs']])
    lines+=markdown_table(['组合','目标','实际<bound %','实际=bound %','实际≤bound %','并列使运行中位数跨过理论值/6'],rows)
    for tag in TAGS:
        ee=[r for r in equality if r['combination']==tag and r['objective']=='makespan']
        positive=sum(r['equal_count']>0 for r in ee)
        lines.append(f"\n- {tag} S2完工时间：{len(ee)}条保存方案记录中，存在实际值与bound精确相等的有{positive}条；最大相等比例为{max(r['equal_percent'] for r in ee):.6f}%。")
        if positive==0:lines.append('  实际值恰等于bound不是这一组合覆盖率偏高的直接来源。')
        else:lines.append('  相等值确实增加了<=覆盖率；需与严格<覆盖率一起判断其贡献。严格<仍高于理论参照的部分不能由恰等于bound解释。')
    lines+=['','不同方案/运行分别取中位数后，median(<=)−median(<)不必等于median(=)；不以三个汇总中位数相减做贡献分解。unique_outcomes与largest_atom_percent保存在S2_EQUALITY_SUMMARY.csv，描述5,000样本的精确重复值；没有重复值不排除未观测到的分布原子。',
        '理论参照只适用于固定方案的连续iid情形。即使发现离散质量，也不能仅据这些方案的观测结果排除优化样本有限、搜索选优及训练流程差异等其他因素。','',
        '## 输出与限制','',
        'SELECTED_PER_RUN.csv、PAIRED_RUNS.csv保存全部36个方案及18对指标；BATCH_DELAYS.csv、BATCH_PAIRED.csv逐批记录平均正延误、条件延误、迟到概率和差异。SELECTED_ALLOCATIONS.csv、ROUTE_DIFFS.csv、ROUTE_PAIR_SUMMARY.csv保存全部路线/方式对比。S2_EQUALITY_PER_PLAN/PER_RUN/SUMMARY.csv覆盖全部S2方案及两种极值方案。',
        '本次重用全部原bound、原方案、原情景和原评价数组；未改旧结果。全0.8沿用原主实验模型，其余组合采用固定原最终门控的训练选择流程；不声称本次统计消除了这一已知差异。']
    return lines


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    ap.add_argument('--coverage',type=Path,default=PREVIOUS)
    ap.add_argument('--out',type=Path)
    a=ap.parse_args();stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out=(a.out or SERVER_EXP/'analysis_check/pooled'/('coverage_diagnostics_5000_'+stamp)).resolve()
    for src in (a.root.resolve(),a.coverage.resolve()):
        require(out!=src and src not in out.parents and out not in src.parents,'Output overlaps original inputs')
    require(not out.exists() and not out.with_suffix('.zip').exists(),'Refusing to overwrite old output')
    out.mkdir(parents=True)
    try:
        for name in ('analyze.py','diagnose.py','EXPECTED_FRONTS.csv'):
            (out/name).write_bytes(Path(__file__).with_name(name).read_bytes())
        analyze(a.root.resolve(),a.coverage.resolve(),out)
    except Exception as e:
        write_json(out/'FAILED.json',dict(completed=False,error=type(e).__name__+': '+str(e),new_evaluations=0,new_searches=0))
        print('[DIAGNOSTIC-READONLY] STOPPED',e,'\nOutput:',out,flush=True)
        raise


if __name__=='__main__':
    main()
