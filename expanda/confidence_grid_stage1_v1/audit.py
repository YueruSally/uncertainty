#!/usr/bin/env python3
"""Read saved P80 evidence only. Never imports a solver, evaluator or trainer."""
import argparse
import ast
import csv
import hashlib
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
from statistics import mean, stdev
import subprocess
import sys

sys.dont_write_bytecode = True
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
import numpy as np

EXP = Path(__file__).resolve().parents[1]
DIAG = EXP / 'transformer_ppo_runs/diagnostics'
SL, PPO = 'ICM_SHARED_SUPERVISED', 'ICM_TERMINAL_PPO'
CONFIGS = ('S2', 'S0', 'S7')
FILES = {}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def pin(path, expected=None):
    path = Path(path).resolve()
    value = sha(path)
    require(expected is None or value == expected, '来源哈希不符：' + str(path))
    require(str(path) not in FILES or FILES[str(path)] == value, '读取期间文件变化：' + str(path))
    FILES[str(path)] = value
    return path


def read(path, expected=None):
    return json.loads(pin(path, expected).read_text(encoding='utf-8-sig'))


def save(path, value):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def csv_save(path, rows):
    require(bool(rows), '输出表为空：' + str(path))
    with Path(path).open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bootstrap(groups, seed, repetitions=50000):
    """Configurations fixed; resample instances, then paired seeds within instance."""
    rng = np.random.default_rng(seed)
    values = np.zeros(repetitions)
    estimate = 0.
    for a in groups:
        a = np.asarray(a, dtype=float)
        require(a.ndim == 2 and np.isfinite(a).all(), '不完整配对矩阵')
        n, k = a.shape
        ii = rng.integers(n, size=(repetitions, n))
        ss = rng.integers(k, size=(repetitions, n, k))
        values += a[ii[:, :, None], ss].mean(axis=(1, 2)) / len(groups)
        estimate += float(a.mean()) / len(groups)
    return estimate, *np.quantile(values, [.025, .975]).tolist()


def paired_comparison(results, location, out):
    path = results / 'PER_RUN_HV.csv'
    require(str(path) in location['files'], '统一报告未记录逐运行HV的哈希')
    with pin(path, location['files'][str(path)]).open(encoding='utf-8-sig', newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['scenario_group'] == 'fresh_5000'
                and r['method'] in (SL, PPO) and r['table'] in ('Table5', 'Table6')]
    require(all(float(r['alpha']) == .8 for r in rows), 'HV记录不是P80')
    key = lambda r: (r['table'], r['configuration'], r['instance'], int(r['seed']), r['method'])
    index = {key(r): r for r in rows}
    require(len(index) == len(rows), '重复HV记录')
    summaries, pairs = [], []
    for ti, (table, configurations, ni) in enumerate([
            ('Table5', [f'S{i}' for i in range(9)], 2),
            ('Table6', [f'S{i}' for i in range(9, 12)], 3)]):
        own = [r for r in rows if r['table'] == table]
        require(len(own) == len(configurations) * ni * 3 * 2, table + ' 配对数不符')
        groups, relative_groups, slgroups, ppogroups = [], [], [], []
        for cfg in configurations:
            instances = sorted({r['instance'] for r in own if r['configuration'] == cfg})
            require(len(instances) == ni, cfg + ' 实例数不符')
            ds, rels, bs, xs = [], [], [], []
            for instance in instances:
                seeds = sorted({int(r['seed']) for r in own if r['instance'] == instance})
                require(len(seeds) == 3, instance + ' 种子数不符')
                dd, rr, bb, xx = [], [], [], []
                for seed in seeds:
                    b = float(index[table, cfg, instance, seed, SL]['hv'])
                    x = float(index[table, cfg, instance, seed, PPO]['hv'])
                    require(math.isfinite(x) and math.isfinite(b) and b > 0, 'HV无效或SL分母为零')
                    d, relative = x - b, 100 * (x - b) / b
                    pairs.append(dict(table=table, configuration=cfg, instance=instance, seed=seed,
                        shared_hv=b, ppo_hv=x, hv_difference=d, relative_to_shared_percent=relative))
                    dd.append(d); rr.append(relative); bb.append(b); xx.append(x)
                ds.append(dd); rels.append(rr); bs.append(bb); xs.append(xx)
            groups.append(ds); relative_groups.append(rels); slgroups.append(bs); ppogroups.append(xs)
        d, lo, hi = bootstrap(groups, 389100001 + ti)
        rel, rlo, rhi = bootstrap(relative_groups, 389100001 + ti)
        summaries.append(dict(table=table, configurations=','.join(configurations), paired_runs=len(own)//2,
            shared_mean_hv=mean(float(np.mean(a)) for a in slgroups),
            ppo_mean_hv=mean(float(np.mean(a)) for a in ppogroups),
            mean_paired_hv_difference=d, hv_difference_ci95_low=lo, hv_difference_ci95_high=hi,
            relative_to_shared_percent=rel, relative_ci95_low=rlo, relative_ci95_high=rhi,
            bootstrap_repetitions=50000, bootstrap_seed=389100001+ti))
    csv_save(out/'SL_PPO_PAIRED.csv', summaries)
    csv_save(out/'SL_PPO_PER_PAIR.csv', pairs)
    return summaries, index


def catalog():
    path = EXP/'formal_icm_s0_v1/src/support/transformer_ppo/config.py'
    tree = ast.parse(pin(path).read_text())
    node = next(n for n in tree.body if isinstance(n, ast.AnnAssign)
                and isinstance(n.target, ast.Name) and n.target.id == 'SCENARIOS')
    return ast.literal_eval(node.value)


def rank_check(out):
    path=pin(EXP/'formal_icm_s0_v1/src/baseline_uncertainty.py')
    tree=ast.parse(path.read_text())
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='empirical_ccp_quantile')
    namespace={'np':np,'math':math}
    # Extract this pure numerical function only; no evaluator module is imported.
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),namespace)
    checks=[]
    for alpha,rank in ((.5,50),(.8,80),(1.,100)):
        actual=namespace['empirical_ccp_quantile'](np.arange(100,0,-1),alpha)
        require(actual==rank,'顺序统计量验证不符')
        checks.append(dict(alpha=alpha,scenarios=100,expected_rank=rank,actual=actual))
    save(out/'ORDER_STATISTIC_CHECK.json',dict(source=str(path),line=node.lineno,
        synthetic_arithmetic_only=True,new_plan_evaluations=0,checks=checks))


def inventory(parent, plan, out, hvindex):
    # This import contains JSON validation only; it does not import evaluation/search code.
    path = pin(EXP/'final_front_oos_hv_v1/inventory.py')
    spec = importlib.util.spec_from_file_location('confidence_readonly_inventory', path)
    inv = importlib.util.module_from_spec(spec); spec.loader.exec_module(inv)
    tasks = read(parent/'EVALUATION_TASKS.json')['tasks']
    entries = [e for e in plan['tables']['Table5'] if e['configuration'] in CONFIGS]
    require(Counter(e['configuration'] for e in entries) == dict.fromkeys(CONFIGS, 2), '不是每配置2个主实验实例')
    seeds = plan['seeds']['Table5']
    require(seeds == [993001, 993002, 993003], '主实验种子变化')
    conf = catalog(); scenario_rows, fronts, schemas = [], [], []
    for e in sorted(entries, key=lambda e: (CONFIGS.index(e['configuration']), e['instance_id'])):
        cfg, name = e['configuration'], e['instance_id']
        k, window = conf[cfg]
        require(window == 1. and k == {'S2':10, 'S0':20, 'S7':30}[cfg], '配置定义不符')
        require(e['K'] == len(e['batches']) == k and e['deadline_window_alpha'] == window, '实例规模/窗口不符')
        selected = [t for t in tasks if t.get('table') == 'Table5' and t['instance'] == name and t['arm'] in (SL, PPO)]
        require(len(selected) == 6 and {(t['arm'],t['seed']) for t in selected}
                == {(a,s) for a in (SL,PPO) for s in seeds}, '缺少最终运行：'+name)
        folder = parent/'oos/instances/Table5'/name
        packet = read(folder/'INPUTS.json')
        require(packet['sha256'] == canonical({k:v for k,v in packet.items() if k!='sha256'})
                and packet['alpha'] == .8 and packet['instance'] == e, '复评输入包不符')
        for t in selected:
            d = Path(t['folder']); job = read(d/'JOB_COMPLETE.json')
            require(job['task_sha256'] == canonical(t), '任务身份不符')
            r = read(d/'RUN_COMPLETE.json', job['files'][str(d/'RUN_COMPLETE.json')])
            front = read(d/'final_feasible_nondominated.json', job['files'][str(d/'final_feasible_nondominated.json')])
            require(r['completed'] and r['alpha'] == .8 and r['arm'] == t['arm'] and r['seed'] == t['seed']
                    and r['instance'] == name and r['plan_sha256'] == plan['sha256'], '最终运行身份不符')
            require(r['real_objective_evaluation_count'] in (4999,5000) and bool(front), '最终预算/前沿不符')
            for row in front: inv.validate_decision(row, e)
            own = [m['exact_decision_id'] for m in packet['memberships'] if (m['method'],m['seed'])==(t['arm'],t['seed'])]
            require(sorted(inv.exact_id(r) for r in front) == sorted(own), '最终前沿与复评成员不一致')
            require(len(front) == int(hvindex['Table5',cfg,name,t['seed'],t['arm']]['final_solutions']), '前沿数量与HV表不符')
            fronts.append(dict(configuration=cfg, instance=name, method=t['arm'], seed=t['seed'],
                final_plans=len(front), actual_evaluations=r['real_objective_evaluation_count'],
                search_seconds=r['optimisation_seconds'], has_decisions=True, source=str(d),
                raw_samples_bytes_if_float64=len(front)*5000*(3+k)*8))
        meta = read(folder/'evaluations/fresh_5000/COMPLETE.json')
        require(meta['completed'] and meta['inputs_sha256']==packet['sha256'], '5000复评包不完整')
        for ext,h in meta['scenario_files'].items(): pin(folder/'scenarios'/('fresh_5000'+ext),h)
        require(int(packet['seeds']['5000']) != e['ccp100_seed'], '独立种子与优化种子相同')
        for c in meta['chunks']:
            path = pin(folder/'evaluations/fresh_5000'/c['name'], c['sha256'])
            with np.load(path, allow_pickle=False) as data:
                # Read small saved summary arrays, never evaluate any plan.
                keys = sorted(data.files)
                require(set(keys) == {'quantiles','means','maxima','coverage','feasible','normalized_violation','decision_ids'},
                        '复评文件结构变化，先核查是否新增原始样本：'+str(path))
                require(data['quantiles'].shape == (len(data['decision_ids']),3), 'P80摘要形状不符')
            schemas.append(dict(instance=name, file=str(path), fields=','.join(keys),
                per_scenario_objectives_saved=False, batch_arrivals_saved=False))
        scenario_rows.append(dict(configuration=cfg, instance=name, batches=k, window_multiplier=window,
            search_seeds=','.join(map(str,seeds)), optimization_seed=e['ccp100_seed'],
            independent5000_seed=packet['seeds']['5000'], independent5000_file=str(folder/'scenarios/fresh_5000.npz')))
    csv_save(out/'SELECTED_INSTANCES.csv',scenario_rows)
    csv_save(out/'FINAL_FRONTS.csv',fronts)
    csv_save(out/'SAVED_ARRAY_SCHEMA.csv',schemas)
    return fronts


def training_evidence(parent, plan, out, fronts):
    collection = read(parent/'COLLECTION_SUMMARY.json')
    selected = read(parent/'SL_SELECTION.json')
    b = read(parent/'shared_model/BUNDLE.json', selected['shared_bundle_sha256'])
    require(b['selected']==selected['shared'] and b['settings']['confidence']==.8
            and b['settings']['training_seeds']==[991001], '共享监督版本不符')
    require(Counter((e['configuration'],e['development_role']) for e in plan['training_entries'])
            == {(f'S{i}',role):n for i in range(9) for role,n in (('training',6),('validation',2))},
            '训练/验证实例不是54/18')
    for name,h in b['checkpoint_sha256'].items(): pin(parent/'shared_model'/name,h)
    ppo = read(parent/'ppo/SELECTION.json')
    pb = read(Path(ppo['model'])/'BUNDLE.json', ppo['bundle_sha256'])
    require(ppo['alpha']==.8 and ppo['selection_includes_u0'], 'PPO版本/选择规则不符')
    for name,h in pb['checkpoint_sha256'].items(): pin(Path(ppo['model'])/name,h)
    for c in 'ICM':
        for key in ('threshold_scaled','disabled','lambda'):
            require(b['selected']['gates'][c][key]==pb['selected']['gates'][c][key], 'PPO门控与SL不一致')
    for r in fronts:
        raw=read(Path(r['source'])/'RUN_COMPLETE.json')
        expected=selected['shared_bundle_sha256'] if r['method']==SL else ppo['bundle_sha256']
        require(raw['model_bundle_sha256']==expected and not raw['stochastic'], '最终搜索不是所选冻结单模型')
    progress = read(parent/'ppo/TRAINING_PROGRESS.json')
    require(len(progress['training'])==3 and all(t['policy_trajectories']==9 for t in progress['training']), 'PPO训练量不符')
    record = dict(protocol=plan['protocol'], ppo_settings=plan['pilot'], shared_selected=b['selected'],
        shared_training_states=b['training_states'], shared_validation_states=b['validation_states'],
        shared_label_scales=b['target_scales'], shared_dimensions=b['dimensions'], ppo_selection=ppo,
        ppo_updates=progress['training'], collection_summary=collection,
        fixed_gates={c:{k:b['selected']['gates'][c][k] for k in ('threshold_scaled','disabled','lambda')} for c in 'ICM'},
        threshold_policy='用户确认：固定P80最终阈值数值；同时保留原启用/禁用状态和单模型lambda。不得重新调阈值。',
        epoch_selection='仍比较epoch10/20/30，保持原验证收益指标与并列规则，在冻结门控下选epoch；不会再联合搜索门控。',
        source_commit=plan['commit'])
    save(out/'TRAINING_EVIDENCE.json',record)
    times=[]
    def timing(stage, seconds, count, note):
        require(seconds is None or (math.isfinite(seconds) and seconds>=0), '耗时字段无效')
        times.append(dict(stage=stage, recorded_seconds=seconds, recorded_runs=count,
            projected_26_combinations_serial_hours=None if seconds is None else 26*seconds/3600, qualification=note))
    timing('collection_I_CM', collection['search_seconds'], collection['trajectories'],
           '已完成采集轨迹的optimisation_seconds之和；不含启动与失败尝试；含训练和验证实例')
    timing('shared_SL_fit', b.get('training_seconds_this_invocation'), 1,
           'fit最后一次调用记录，含标签、缩放、训练、验证；不含之前load_dataset/归一化；续跑时可能不含前次耗时')
    phase_counts=Counter(); ppo_search_seconds=0.
    for phase in ('calibration','training_reference','training','tuning','confirmation'):
        paths=sorted((parent/'ppo'/phase).rglob('RUN_COMPLETE.json'))
        # Incomplete/recovery directories must not silently count as completed protocol jobs.
        paths=[p for p in paths if not any('.incomplete-' in part for part in p.parts)]
        for p in paths:
            r=read(p);require(r['completed'] and r['alpha']==.8, 'PPO耗时记录不符')
            ppo_search_seconds+=r['optimisation_seconds'];phase_counts[phase]+=1
    expected=dict(calibration=9,training_reference=27,training=27,tuning=108,
                  confirmation=27 if ppo['selected_update']==0 else 54)
    require(dict(phase_counts)==expected,'PPO搜索计数不符：'+str(dict(phase_counts)))
    timing('PPO_searches_including_validation',ppo_search_seconds,sum(phase_counts.values()),
           '仅选择SL+PPO时需要；包括采样、参考、校准、验证、确认；新组合u0是否胜出会改变确认运行数')
    timing('PPO_optimizer',sum(r['optimizer_seconds'] for r in progress['training']),3,'仅3次更新的优化计时')
    timing('unrecorded_training_overhead',None,None,'数据装载、归一化前处理、启动、校准计算等没有完整独立计时；总训练墙钟不能精确推出')
    csv_save(out/'TRAINING_TIME_ESTIMATES.csv',times)
    search=[]
    for method in (SL,PPO):
        ts=[float(r['search_seconds']) for r in fronts if r['method']==method]
        require(len(ts)==18,'基准搜索计时数量不符')
        search.append(dict(method=method,baseline_runs=18,mean_search_seconds=mean(ts),sd_search_seconds=stdev(ts),
            new_searches=468,projected_serial_search_hours=26*sum(ts)/3600,
            projected_ideal_two_worker_search_hours=26*sum(ts)/7200,
            qualification='按原18次搜索外推；不含训练、复评、资源争用和不同alpha造成的耗时变化'))
    csv_save(out/'SEARCH_TIME_ESTIMATES.csv',search)
    return record,times,search


def execute(args, out):
    parent, standard = args.parent.resolve(), args.standard.resolve()
    plan = read(parent/'PLAN.json')
    require(plan['sha256']==canonical({k:v for k,v in plan.items() if k!='sha256'})
            and plan['alpha']==.8, '主计划不是完整P80计划')
    rank_check(out)
    require(read(parent/'oos/COMPLETE.json')['completed'], '主实验复评尚未完成')
    require(read(standard/'STATUS.json')['completed'], '含原始NSGA-II的统一报告尚未完成')
    location=read(standard/'RESULT_LOCATION.json');results=Path(location['directory'])
    report=read(results/'REPORT.json',location['files'][str(results/'REPORT.json')])
    require(report['completed'] and report['alpha']==.8,'统一报告身份不符')
    bounds=read(results/'INSTANCE_BOUNDS.json',location['files'][str(results/'INSTANCE_BOUNDS.json')])
    require(all(b['reference']==[1.1]*3 and b['divisor']==1.331 for b in bounds.values()),'HV定义不符')
    print('[CONFIDENCE-STAGE1] 只读配对统计',flush=True)
    summaries,hvindex=paired_comparison(results,location,out)
    print('[CONFIDENCE-STAGE1] 核对最终决策和已存数组',flush=True)
    fronts=inventory(parent,plan,out,hvindex)
    print('[CONFIDENCE-STAGE1] 读取训练记录与计时',flush=True)
    evidence,times,search=training_evidence(parent,plan,out,fronts)
    code=[]
    for rel in ('alpha08_main_v1/stages08.py','alpha08_main_v1/experiment08.py','alpha08_main_v1/worker08.py',
                'alpha08_main_v1/reevaluate08.py','joint_icm_multiscale_v1/training.py',
                'formal_icm_s0_v1/src/baseline_uncertainty.py',
                'formal_icm_s0_v1/src/support/transformer_ppo/episode.py','final_front_oos_hv_v1/full.py'):
        path=EXP/rel;expected=plan['code_files'].get(str(path));actual=sha(path)
        code.append(dict(file=str(path),frozen_sha256=expected,current_sha256=actual,matches=expected==actual))
    csv_save(out/'FROZEN_CODE_CHECK.csv',code)
    triples=list(itertools.product((.5,.8,1.),repeat=3)); first=[(.5,.5,.5),(1.,1.,1.)]
    new=first+[t for t in triples if t not in first+[(.8,.8,.8)]]
    csv_save(out/'COMBINATIONS.csv',[dict(cost=a,emission=b,makespan=c,
        reused=(a,b,c)==(.8,.8,.8),priority=0 if (a,b,c)==(.8,.8,.8) else new.index((a,b,c))+1,
        formal_searches=0 if (a,b,c)==(.8,.8,.8) else 18) for a,b,c in triples])
    save(out/'STAGE2_PLAN.json',dict(authorized=False,main_method=None,configurations=list(CONFIGS),
        combinations=27,new_training_pipelines=26,new_formal_searches=468,reused_final_fronts=18,
        all_formal_runs=486,collection_per_new_combination=dict(full_base_50000=72,initialization_only=72),
        fixed_gates=evidence['fixed_gates'],training_seed=991001,
        optimization_scenarios='Reuse per-instance optimization seed and sampler; 100 draws',
        independent_scenarios='Reuse saved per-instance main P80 fresh_5000.json/.npz for all 27 triples',
        missing_saved_arrays='Need reevaluation of baseline fronts too, without search, to save objectives and batch arrivals',
        required_vector_adapter=True,
        robust_efficiency='For each instance/search seed, union 27 fronts, deduplicate exact decisions, compare 3 objectives within each of 5000 scenarios; count a decision once if nondominated in >=1 scenario; credit every containing combination',
        lower_level_CCPrank={'0.5':50,'0.8':80,'1.0':100},
        high_level_gap='run_episode casts scalar confidence and overwrites all three objective globals',
        no_EV_or_WORST_arms=True))
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=EXP,text=True).strip()
    for path,h in FILES.items():require(sha(path)==h,'输入在读取期间变化：'+path)
    save(out/'PROVENANCE.json',dict(commit=commit,main_experiment_commit=plan['commit'],files=FILES,
        new_searches=0,new_objective_evaluations=0,new_training_updates=0,new_HV_calculations=0,
        bootstrap='50000 draws; configurations fixed; instances resampled within configuration, paired seeds within instance',
        units='Raw normalized HV difference PPO-SL; separate optional relative percentage uses SL denominator'))
    lines=['第一阶段只读核对完成；新增搜索、方案评价、训练、HV重算均为0。',
        '使用含原始NSGA-II的P80统一边界报告；主比较为fresh_5000、PPO减SL的绝对HV差。',
        '范围 | 配对数 | SL平均HV | PPO平均HV | 平均配对HV差 | 层级bootstrap 95%区间']
    for r in summaries:
        lines.append(f"{r['table']} | {r['paired_runs']} | {r['shared_mean_hv']:.9f} | {r['ppo_mean_hv']:.9f} | "
            f"{r['mean_paired_hv_difference']:+.9f} | [{r['hv_difference_ci95_low']:+.9f}, {r['hv_difference_ci95_high']:+.9f}]")
    lines+=['','配置：S2=10批，S0=20批，S7=30批；窗口倍数均1.0；每配置2实例×3种子。',
        f'已核对SL与PPO各18份最终前沿（含完整决策），共{len(fronts)}份。',
        '5000场景评价块保存P80、均值、最大值、覆盖率等摘要；未保存逐场景目标及逐批到达时间。',
        f"共享SL实际选中epoch：{evidence['shared_selected']['epoch']}；PPO实际选中update：{evidence['ppo_selection']['selected_update']}。",
        '固定门控：'+json.dumps(evidence['fixed_gates'],ensure_ascii=False),
        '训练集状态数：'+json.dumps(evidence['shared_training_states']),
        '验证集状态数：'+json.dumps(evidence['shared_validation_states']),
        '底层分位数支持三目标分别设置；高层run_episode仍是标量，第二阶段需新入口适配。',
        '训练时间：以下是已记录分项的26倍外推，未记录的开销留空，不当作完整墙钟时间。']
    for r in times:
        value=r['projected_26_combinations_serial_hours']
        lines.append(f"{r['stage']}: {'未完整记录' if value is None else f'{value:.2f} 小时'}；{r['qualification']}")
    for r in search:
        lines.append(f"{r['method']}：468次正式搜索串行约{r['projected_serial_search_hours']:.2f}小时，"
                     f"理想双进程约{r['projected_ideal_two_worker_search_hours']:.2f}小时（不含复评）。")
    mismatches=[r['file'] for r in code if not r['matches']]
    lines+=['当前相关代码与主实验冻结哈希不符：'+json.dumps(mismatches,ensure_ascii=False),
            '第二阶段未启动；等待确认主方法。训练/搜索耗时外推不保证新alpha下的实际时间。']
    (out/'REPORT.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    save(out/'COMPLETE.json',dict(completed=True,stage='stage1_readonly_complete',stage2_authorized=False,
        ready_for_stage2_implementation=not mismatches,code_mismatches=mismatches,main_method_selected=False))
    print('\n'.join(lines));print('[CONFIDENCE-STAGE1] COMPLETE',out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent',type=Path,default=DIAG/'ccp_alpha08_single_full_v1')
    p.add_argument('--standard',type=Path,default=DIAG/'ccp_standard_nsga2_alpha08_v1')
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    out=(args.out or DIAG/('confidence_grid_stage1_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))).resolve()
    for old in (args.parent.resolve(),args.standard.resolve()):
        require(out!=old and old not in out.parents and out not in old.parents,'禁止输出到旧实验目录内或其父目录')
    out.mkdir(parents=True,exist_ok=False)
    print('[CONFIDENCE-STAGE1] output:',out,flush=True)
    try: execute(args,out)
    except Exception as exc:
        save(out/'STOP.json',dict(completed=False,error=f'{type(exc).__name__}: {exc}',
            new_searches=0,new_objective_evaluations=0,new_training_updates=0))
        print('[CONFIDENCE-STAGE1] STOP:',exc,flush=True)
        raise
