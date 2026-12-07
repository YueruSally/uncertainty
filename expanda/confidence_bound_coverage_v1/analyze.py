#!/usr/bin/env python3
"""Read saved 5000-scenario arrays only. No evaluator, optimiser or trainer imports."""
import argparse
import csv
import hashlib
import io
import json
import math
import sys
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
TAGS = ('a50_50_50', 'a80_80_80', 'a100_100_100')
CONFIGS = ('S2', 'S0', 'S7')
SEEDS = (993001, 993002, 993003)
OBJECTIVES = ('cost', 'emission', 'makespan')  # Exact row order of saved NPZ arrays.
METRICS = ('cost_coverage_percent', 'makespan_coverage_percent',
           'emission_coverage_percent', 'ontime_percent')
SELECTORS = ('front_median', 'minimum_makespan_bound', 'minimum_cost_bound')
PLAN_SHA = 'd0575abb9f0e830d204d85f0544a0aab65c238fd4c667f96eb152c97a71425a5'
SERVER_EXP = Path('/home/lunet/cokt2/uncertainty-learning-components/expanda')
DEFAULT_ROOT = SERVER_EXP / 'transformer_ppo_runs/diagnostics/ccp_confidence_grid_shared_sl_phase2_v1'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def exact_id(row):
    # Same representation as final_front_oos_hv_v1/inventory.py; no solver import.
    blocks = []
    for b in row['decision']:
        a = [dict(nodes=x['nodes'], modes=x['modes'], share=x['share']) for x in b['allocations']]
        blocks.append(dict(origin=b['origin'], destination=b['destination'], batch_id=b['batch_id'],
                           allocations=sorted(a, key=canonical)))
    return canonical(sorted(blocks, key=canonical))


class Inputs:
    def __init__(self):
        self.files = {}

    def bytes(self, path, expected=None):
        path = Path(path).resolve()
        before = path.stat()
        raw = path.read_bytes()
        after = path.stat()
        require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
                'Input changed during read: ' + str(path))
        sha = hashlib.sha256(raw).hexdigest()
        require(expected is None or sha == expected, 'Input SHA-256 mismatch: ' + str(path))
        entry = dict(path=str(path), bytes=len(raw), sha256=sha, mtime_ns=after.st_mtime_ns)
        require(self.files.setdefault(str(path), entry) == entry, 'Input changed: ' + str(path))
        return raw

    def json(self, path, expected=None):
        return json.loads(self.bytes(path, expected).decode('utf-8-sig'))

    def final_check(self):
        for path, r in self.files.items():
            s = Path(path).stat()
            require((s.st_size, s.st_mtime_ns) == (r['bytes'], r['mtime_ns']),
                    'Input changed during analysis: ' + path)


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def write_csv(path, rows):
    require(bool(rows), 'Empty output: ' + str(path))
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def quartiles(values):
    # Explicit Hyndman-Fan type 7. Works with both old and new NumPy versions.
    a = np.sort(np.asarray(values, dtype=float))
    require(a.ndim == 1 and len(a) and np.isfinite(a).all(), 'Invalid summary values')
    result = []
    for p in (.25, .5, .75):
        x = (len(a) - 1) * p
        low, high = math.floor(x), math.ceil(x)
        result.append(float(a[low] + (x - low) * (a[high] - a[low])))
    return dict(q25=result[0], median=result[1], q75=result[2])


def coverage(values, bounds):
    require(values.shape == (3, 5000) and np.isfinite(values).all(), 'Expected finite 3 x 5000 objectives')
    require(len(bounds) == 3 and np.isfinite(bounds).all(), 'Invalid original bounds')
    # Exact <=, no rounding and no numerical tolerance added to the planned bounds.
    counts = np.count_nonzero(values <= np.asarray(bounds)[:, None], axis=1)
    return {k + suffix: value for j, k in enumerate(OBJECTIVES)
            for suffix, value in (('_covered_scenarios', int(counts[j])),
                                  ('_coverage_percent', float(100 * counts[j] / 5000)))}


def select_row(rows, field):
    minimum = min(r[field] for r in rows)
    ties = [r for r in rows if r[field] == minimum]
    selected = min(ties, key=lambda r: (r['decision_id'], r['source_solution_id'], r['front_row']))
    return selected, ties


def summarize(run_rows):
    result = []
    for selector in SELECTORS:
        for tag in TAGS:
            for cfg in CONFIGS:
                rr = [r for r in run_rows if (r['selection'], r['combination'], r['configuration']) == (selector, tag, cfg)]
                expected = {(f'joint-confirm-{cfg}-{i:03d}', s) for i in (1, 2) for s in SEEDS}
                require(len(rr) == 6 and {(r['instance'], r['seed']) for r in rr} == expected,
                        'Incomplete six-run summary: ' + str((selector, tag, cfg)))
                row = dict(selection=selector, combination=tag, configuration=cfg, runs=6)
                for metric in METRICS:
                    row.update({metric + '_' + k: v for k, v in quartiles([r[metric] for r in rr]).items()})
                result.append(row)
    return result


def fmt(row, metric):
    return f"{row[metric + '_median']:.2f} [{row[metric + '_q25']:.2f}, {row[metric + '_q75']:.2f}]"


def tables(out, summary):
    labels = dict(front_median='Medians over all saved final-front plans within each run',
                  minimum_makespan_bound='Plans with the minimum optimisation makespan bound',
                  minimum_cost_bound='Plans with the minimum optimisation cost bound')
    headers = ['Configuration', 'Confidence vector', 'Cost coverage (%)', 'Makespan coverage (%)',
               'Emission coverage (%)', 'Whole-batch on-time rate (%)']
    lines = []
    for selector in SELECTORS:
        rr = [r for r in summary if r['selection'] == selector]
        display = [dict(zip(headers, [r['configuration'], '(' + ', '.join(str(int(x)/100).rstrip('0').rstrip('.')
                    for x in r['combination'][1:].split('_')) + ')'] + [fmt(r, m) for m in METRICS])) for r in rr]
        write_csv(out / ('TABLE_' + selector + '.csv'), display)
        tex = [r'% Requires \usepackage{booktabs}.', r'\begin{table}[tbp]', r'\centering',
               r'\small', r'\setlength{\tabcolsep}{3pt}', '\\caption{' + labels[selector] + '.}',
               r'\begin{tabular}{llrrrr}', r'\toprule',
               r'Configuration & $(\alpha_C,\alpha_E,\alpha_T)$ & Cost & Makespan & Emissions & On-time \\',
               r'\midrule']
        for row in display:
            tex.append(' & '.join(str(row[k]) for k in headers) + r' \\')
        tex += [r'\bottomrule', r'\end{tabular}', r'\par\smallskip',
                r'{\footnotesize Values are percentages: median [25th, 75th percentile] over six runs.',
                r'Quartiles use linear interpolation (Hyndman--Fan type 7).',
                r'The same 5,000 independent realisations were used across combinations for each instance;',
                r'these are distinct from the 1,000 realisations in Section 6.9.}', r'\end{table}']
        (out / ('TABLE_' + selector + '.tex')).write_text('\n'.join(tex) + '\n', encoding='utf-8')
        lines += ['### ' + labels[selector], '', '| ' + ' | '.join(headers) + ' |',
                  '| ' + ' | '.join(['---'] * len(headers)) + ' |']
        lines += ['| ' + ' | '.join(str(row[k]) for k in headers) + ' |' for row in display]
        lines += ['']
    return lines


def analyze(root, out, expected_file):
    inputs = Inputs()
    expected = list(csv.DictReader(io.StringIO(inputs.bytes(expected_file).decode('utf-8-sig'))))
    lookup = {(r['combination'], r['instance'], int(r['seed'])): r for r in expected}
    require(len(lookup) == len(expected) == 54, 'Expected front manifest must contain exactly 54 runs')
    plan = inputs.json(root / 'PLAN.json')
    complete = inputs.json(root / 'COMPLETE.json')
    require(plan['sha256'] == PLAN_SHA == canonical({k: v for k, v in plan.items() if k != 'sha256'}), 'Wrong archived study plan')
    require(complete['completed'] and complete['variants'] == 27 and complete['plan_sha256'] == PLAN_SHA, 'Incomplete or different study')
    require(plan['evaluation_scenarios'] == 5000 and plan['raw_objectives_and_arrivals_saved'], 'Wrong evaluation/raw storage protocol')
    entries = {e['instance_id']: e for e in plan['entries']}
    require(Counter(e['configuration'] for e in entries.values()) == dict.fromkeys(CONFIGS, 2), 'Wrong instances')
    all_plans, run_rows, selected_rows, tied_rows, scenario_rows = [], [], [], [], []
    cache, seen, scenario_identity = {}, set(), {}
    for tag in TAGS:
        alpha = [int(x)/100 for x in tag[1:].split('_')]
        idx = inputs.json(root / 'variants' / tag / 'VARIANT_COMPLETE.json')
        require(idx['tag'] == tag and idx['confidence_vector'] == alpha and len(idx['evaluations']) == 6, 'Wrong variant metadata')
        indexed_sources = {(s['instance'], int(s['seed'])): s for s in idx['sources']}
        require(len(indexed_sources) == len(idx['sources']) == 18, 'Wrong variant source panel')
        for evaluation_path in idx['evaluations']:
            pack = inputs.json(evaluation_path)
            name = pack['instance']; e = entries[name]
            require(pack['completed'] and pack['raw_saved'] and pack['scenario_count'] == 5000 and
                    pack['configuration'] == e['configuration'] and pack['confidence_vector'] == alpha, 'Wrong evaluation packet')
            require(pack['scenario_seed'] != e['ccp100_seed'], 'OOS seed equals optimisation seed')
            require(pack['scenario_source'] == plan['scenario_sources'][name]['all_combinations'], 'Scenario source differs from plan')
            require(Path(pack['scenario_source']).name == 'fresh_5000', 'Not the saved fresh_5000 set')
            identity = (pack['scenario_seed'], pack['scenario_digest'], pack['scenario_source'])
            require(scenario_identity.setdefault(name, identity) == identity, 'Scenario realisations differ across combinations')
            # Check the saved scenario files, without generating or evaluating any scenarios.
            stem = Path(pack['scenario_source'])
            for suffix in ('.json', '.npz'):
                path = stem.with_suffix(suffix)
                inputs.bytes(path, plan['files'].get(str(path)))
            scenario_rows.append(dict(combination=tag, instance=name, scenario_count=5000,
                scenario_seed=identity[0], scenario_digest=identity[1], scenario_source=identity[2],
                optimisation_scenario_seed=e['ccp100_seed'], evaluation_source=str(evaluation_path)))
            summaries = {r['decision']: r for r in pack['summaries']}
            require(len(summaries) == len(pack['summaries']), 'Duplicate decision metadata')
            require(sorted(int(r['seed']) for r in pack['runs']) == list(SEEDS), 'Wrong seed panel')
            for run in pack['runs']:
                source = run['source']; seed = int(run['seed']); runkey = (tag, name, seed)
                require(runkey not in seen and source == indexed_sources[name, seed], 'Duplicate or mismatched run source')
                seen.add(runkey); ex = lookup[runkey]
                require(source['method'] == 'ICM_SHARED_SUPERVISED' and source['instance'] == name and int(source['seed']) == seed, 'Wrong run identity')
                record = inputs.json(source['run_path'], ex['run_sha256'])
                config = inputs.json(source['config_path'], ex['config_sha256'])
                front = inputs.json(source['front_path'], ex['front_sha256'])
                require(record['completed'] and len(front) == run['final_plans'] == int(ex['final_plans']), 'Incomplete or different front')
                require(config['training_size'] == 100 and config['evaluation_mode'] == 'ccp' and
                        config.get('confidence_vector', [config['alpha']]*3) == alpha, 'Wrong optimisation bound definition')
                require(record['scenario_digest'] == config['scenario_digest'] != pack['scenario_digest'], 'Optimisation/OOS identities invalid')
                ids = [exact_id(row) for row in front]
                member_ids = {m['decision'] for m in pack['memberships'] if m['method'] == source['method'] and int(m['seed']) == seed}
                require(set(ids) == member_ids and len(set(ids)) == run['unique_final_plans'], 'Final front/OOS memberships differ')
                rows = []
                for fi, (f, key) in enumerate(zip(front, ids)):
                    require(f['training_feasible'], 'Nonfeasible saved final plan')
                    saved = summaries[key]
                    mp = Path(saved['metadata'])
                    meta = inputs.json(mp, saved['metadata_sha256'])
                    require(meta['identity'] == dict(instance=name, scenario=pack['scenario_digest'], decision=key, save_raw=True), 'Raw cache identity differs')
                    require(meta['scenario_seed'] == pack['scenario_seed'], 'Raw cache scenario seed differs')
                    npz_path = Path(meta['npz_path'])
                    cache_key = (name, key)
                    if cache_key not in cache:
                        raw = inputs.bytes(npz_path, meta['npz_sha256'])
                        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
                            values = z['objectives'].copy()
                            require(values.shape == (3, 5000) and np.isfinite(values).all(), 'Malformed raw objective array')
                        cache[cache_key] = (values, meta['npz_sha256'], str(npz_path))
                    values, raw_hash, raw_name = cache[cache_key]
                    require((raw_hash, raw_name) == (meta['npz_sha256'], str(npz_path)), 'Same decision uses different raw data')
                    bounds = [float(f['optimisation_objectives'][o]) for o in OBJECTIVES]
                    metrics = coverage(values, bounds)
                    ontime = float(meta['metrics']['ontime_percent'])
                    require(math.isfinite(ontime) and 0 <= ontime <= 100 and
                            abs(ontime - float(saved['ontime_percent'])) < 1e-10, 'Missing or inconsistent saved whole-batch on-time rate')
                    row = dict(combination=tag, configuration=e['configuration'], instance=name, seed=seed,
                        front_row=fi, source_solution_id=f['source_solution_id'], decision_id=key,
                        alpha_cost=alpha[0], alpha_emission=alpha[1], alpha_makespan=alpha[2],
                        cost_bound_USD=bounds[0], emission_bound_g=bounds[1], makespan_bound_h=bounds[2],
                        **metrics, ontime_percent=ontime, evaluation_scenarios=5000,
                        source_front=source['front_path'], source_front_sha256=ex['front_sha256'],
                        source_run=source['run_path'], source_config=source['config_path'],
                        source_evaluation=str(evaluation_path), source_metrics=str(mp), source_metrics_sha256=saved['metadata_sha256'],
                        source_raw=raw_name, source_raw_sha256=raw_hash, scenario_digest=pack['scenario_digest'])
                    rows.append(row)
                all_plans.extend(rows)
                base = dict(combination=tag, configuration=e['configuration'], instance=name, seed=seed,
                            final_front_rows=len(rows), unique_decisions=len(set(ids)), source_front=source['front_path'])
                run_rows.append(dict(base, selection='front_median', selected_decision='', tie_count='',
                                     **{m:quartiles([r[m] for r in rows])['median'] for m in METRICS}))
                for selector, field in [('minimum_makespan_bound', 'makespan_bound_h'), ('minimum_cost_bound', 'cost_bound_USD')]:
                    chosen, ties = select_row(rows, field)
                    run_rows.append(dict(base, selection=selector, selected_decision=chosen['decision_id'], tie_count=len(ties),
                                         **{m:chosen[m] for m in METRICS}))
                    selected_rows.append(dict(selection=selector, tie_count=len(ties), **chosen))
                    tied_rows.extend(dict(selection=selector, selected=(r['front_row'] == chosen['front_row']), **r) for r in ties)
                print('[COVERAGE-READONLY]', len(seen), '/54', tag, name, seed, 'plans', len(rows), flush=True)
        cache.clear()  # Limit memory: at most one combination's raw objectives.
    require(seen == set(lookup) and len(all_plans) == sum(int(r['final_plans']) for r in expected), 'Incomplete expected panel')
    inputs.final_check()
    summary = summarize(run_rows)
    write_csv(out / 'PER_PLAN.csv', all_plans)
    write_csv(out / 'PER_RUN.csv', run_rows)
    write_csv(out / 'SELECTED_PLANS.csv', selected_rows)
    write_csv(out / 'REPRESENTATIVE_TIES.csv', tied_rows)
    write_csv(out / 'SUMMARY.csv', summary)
    write_csv(out / 'SCENARIO_CHECKS.csv', scenario_rows)
    write_csv(out / 'SOURCE_MANIFEST.csv', list(inputs.files.values()))
    table_lines = tables(out, summary)
    theory = [dict(alpha=a, optimisation_scenarios=100, order_statistic_k=math.ceil(100*a),
                   interpolation='none', iid_fixed_continuous_plan_expected_coverage_percent=100*math.ceil(100*a)/101)
              for a in (.5, .8, 1.)]
    write_csv(out / 'THEORETICAL_REFERENCE.csv', theory)
    report = ['# 已有 5,000 个独立情景下的 bound 覆盖率', '',
        f'已核对 {len(seen)} 份前沿、{len(all_plans)} 条保存的方案记录；未训练、优化、生成情景或重新评价方案。',
        f'输入根目录：`{root}`。原始输入文件未写入；精确路径、SHA-256 和大小见 SOURCE_MANIFEST.csv。', '',
        '## 数据和统计口径', '',
        '- 覆盖率 = 100 × count(实际值 <= 本方案原 optimisation_objectives 中的计划 bound) / 5000；不舍入 bound、不加容差。',
        '- NPZ 目标行顺序是成本、排放、完工时间；原单位 USD、g CO2、h。比例计算前不换单位。',
        '- 整批准时率直接读取已有 ontime_percent；分母为 batch–情景对，只有同一 batch 的所有拆分部分按期到达才算准时。它不是全体 batch 同时准时的情景比例。',
        '- front_median：每次运行先对保存的最终前沿所有方案取中位数，再对两实例×三种子的六个运行值取中位数及 Q25/Q75。没有把所有运行的方案混在一起加权。',
        '- 不删除或增加保存的前沿条目。PER_RUN.csv 同时列出条目数和唯一决策数；重复决策按保存条目保留。',
        '- 最小完工时间/最小成本方案按原100优化情景的计划 bound 选择，不按样本外表现选优。并列时按决策哈希、方案ID、原行号依次选择；全部并列候选保留在 REPRESENTATIVE_TIES.csv。',
        '- IQR 显示为 [第25百分位, 第75百分位]；Hyndman–Fan type 7 线性插值 h=(n−1)p；偶数样本的中位数是中央两值均值。',
        '- 使用 fresh_5000，三个组合对每个实例共享场景种子和摘要；与第6.9节使用的 fresh_1000 不是同一组，不截取或拼接情景。', '',
        '## 计划 bound 和理论参照', '',
        '| α | 100个优化值中的顺序统计量 | 固定方案的连续iid理论参照 k/101 |',
        '|---|---|---|',
        *[f"| {r['alpha']:g} | 第{r['order_statistic_k']}小，无插值 | {r['iid_fixed_continuous_plan_expected_coverage_percent']:.6f}% |" for r in theory], '',
        '代码依据：formal_icm_s0_v1/src/baseline_uncertainty.py 的 empirical_ccp_quantile 使用 sorted[ceil(alpha*S)−1]；sensitivity_phase2_v1/adapter.py 将三个 confidence 参数分别设置为组合值。原始前沿计划值直接读取，不重新计算。',
        'k/101 是预先固定方案在连续独立同分布抽样下，对100个优化样本和一个新样本共同取概率的结果；给定某一次样本的条件覆盖率不必恰等于它。实际方案由同一批优化样本选出，不能直接将该公式当作这些方案的保证。若结果分布含离散点或并列值，<= 的覆盖率也不必与连续情形的公式精确相等。', '',
        '## 结果表', '', *table_lines,
        '## 文件说明', '',
        '- PER_PLAN.csv：每个保存方案的原 bound、三个覆盖计数/比例、准时率和所有来源。',
        '- PER_RUN.csv：54次运行×3种取法；SELECTED_PLANS.csv：108个选出方案。',
        '- SUMMARY.csv：27行完整精度汇总；TABLE_*.csv/.tex：三张各9行、保留2位小数的表。',
        '- SCENARIO_CHECKS.csv、SOURCE_MANIFEST.csv、THEORETICAL_REFERENCE.csv：核对及定义。',
        '- COMPLETE.json 仅在所有读取和核对通过后生成；FAILED.json 表示缺失/不一致，不能作为完成结果。', '',
        '## 已知来源差异', '',
        '全0.8复用原主实验模型及18次运行，其余两组来自置信水平实验。最终门控相同，但原主实验在各候选checkpoint选择门控，其余组合固定原最终门控选择checkpoint。此次仅描述已有方案的覆盖率，未消除该训练流程差异。', '']
    (out / 'report.md').write_text('\n'.join(report), encoding='utf-8')
    inputs.final_check()
    write_json(out / 'COMPLETE.json', dict(completed=True, source_plan_sha256=PLAN_SHA, runs=54,
        saved_front_rows=len(all_plans), summary_rows=len(summary), evaluation_scenarios=5000,
        new_searches=0, new_evaluations=0, new_training=0, numpy_version=np.__version__,
        finished_utc=datetime.now(timezone.utc).isoformat()))
    archive = out.with_suffix('.zip')
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f.is_file(): z.write(f, out.name + '/' + f.name)
    print('\n'.join(table_lines), flush=True)
    print('\n[COVERAGE-READONLY] COMPLETE', out, '\nZIP:', archive, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--expected', type=Path, default=Path(__file__).with_name('EXPECTED_FRONTS.csv'))
    a = ap.parse_args()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out = (a.out or SERVER_EXP / 'analysis_check/pooled' / ('bound_coverage_5000_' + stamp)).resolve()
    root = a.root.resolve()
    require(out != root and root not in out.parents and out not in root.parents, 'Output must be separate from old study')
    require(not out.exists() and not out.with_suffix('.zip').exists(), 'Refusing to overwrite an existing output')
    out.mkdir(parents=True)
    # Preserve the exact processor/expected manifest alongside the new results.
    (out / 'analyze.py').write_bytes(Path(__file__).read_bytes())
    try:
        (out / 'EXPECTED_FRONTS.csv').write_bytes(a.expected.read_bytes())
        analyze(root, out, a.expected)
    except Exception as error:
        write_json(out / 'FAILED.json', dict(completed=False, error=type(error).__name__ + ': ' + str(error),
            new_searches=0, new_evaluations=0, new_training=0))
        print('[COVERAGE-READONLY] STOPPED:', error, '\nOutput:', out, flush=True)
        raise


if __name__ == '__main__':
    main()
