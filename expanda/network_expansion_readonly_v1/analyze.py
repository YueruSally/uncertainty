"""Compare saved P80 SL fronts across networks; no search or objective evaluation."""
import argparse
import contextlib
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import importlib.util
import io
import os
from pathlib import Path
from statistics import mean, median
import subprocess
import sys

sys.dont_write_bytecode = True
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP / 'network_scale_p80_v1'))
from network_common import (CONFIGS, SEEDS, SHARED, DIAG, read, require,
                            canonical, digest, oos_modules)
from network_report import bootstrap
full, inv = oos_modules()
import numpy as np

PROTOCOL = 'network-expansion-common-bounds-readonly-v1'
TAG = 'fresh_5000'
REF = [1.1, 1.1, 1.1]
DIVISOR = 1.331


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


def signed(value):
    require(value['sha256'] == canonical({k: v for k, v in value.items() if k != 'sha256'}),
            'Saved JSON digest differs')
    return value


def csv_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def field_differences(small, large, path=''):
    """Report differing JSON fields, including missing keys, without changing inputs."""
    if isinstance(small, dict) and isinstance(large, dict):
        rows = []
        for key in sorted(set(small) | set(large)):
            child = path+'.'+key if path else key
            if key not in small or key not in large:
                rows.append(dict(field=child, small_present=key in small, large_present=key in large,
                                 small=small.get(key), large=large.get(key)))
            else:
                rows.extend(field_differences(small[key], large[key], child))
        return rows
    if isinstance(small, list) and isinstance(large, list) and len(small) == len(large):
        return [r for i, (s, l) in enumerate(zip(small, large))
                for r in field_differences(s, l, f'{path}[{i}]')]
    return [] if small == large else [dict(field=path, small=small, large=large)]


def pair_input_check(small, large):
    """Only realised diagnostic summaries are not sampler parameters.

    episode.py::_scenario_sampling_diagnostics pools all arcs in each network,
    so its counts/moments can differ even with identical shared-arc draws.
    Keep every other uncertainty key (including unknown future keys) checked.
    """
    su, lu = small['source_config']['uncertainty'], large['source_config']['uncertainty']
    parameters = [{k: v for k, v in u.items() if k != 'sampling_diagnostics'} for u in (su, lu)]
    cargo_diff = field_differences(small['instance']['batches'], large['instance']['batches'], 'batches')
    parameter_diff = field_differences(*parameters, path='uncertainty')
    diagnostics = [{k: u[k] for k in ('sampling_diagnostics',) if k in u} for u in (su, lu)]
    diagnostic_diff = field_differences(*diagnostics, path='uncertainty')
    return dict(pair_instance=small['instance']['pair_id'],
                passed=not cargo_diff and not parameter_diff,
                cargo_differences=cargo_diff, parameter_differences=parameter_diff,
                diagnostic_differences=diagnostic_diff,
                excluded_from_parameter_comparison=['sampling_diagnostics'],
                sampler_parameters=parameters[0])


def require_pair_input_match(check):
    differences = check['cargo_differences'] + check['parameter_differences']
    require(not differences, 'Paired inputs differ for '+check['pair_instance']+': '+repr(differences))


def hv(points, bounds, function):
    lo, hi = np.asarray(bounds['minimum']), np.asarray(bounds['maximum'])
    points = np.asarray(points, dtype=float)
    require(points.ndim == 2 and points.shape[1] == 3 and len(points) > 0
            and np.isfinite(points).all(), 'Invalid final-front objectives')
    scaled = (points - lo) / np.where(hi > lo, hi - lo, 1.)
    require((scaled >= -1e-10).all() and (scaled <= 1 + 1e-10).all(), 'Bounds do not cover final solutions')
    result = float(function(scaled.tolist(), REF) / DIVISOR)
    require(0 <= result <= 1 + 1e-10, 'Invalid normalized HV')
    return result


def paired_rows(records, configuration):
    lookup = {net: {(r['pair_instance'], r['seed']): r for r in records
                   if r['configuration'] == configuration and r['network'] == net}
              for net in ('small', 'large')}
    require(len([r for r in records if r['configuration'] == configuration]) == 12,
            'Expected twelve SL runs per configuration')
    require(set(lookup['small']) == set(lookup['large']) and len(lookup['small']) == 6,
            'Missing paired runs')
    instances = {key[0] for key in lookup['small']}
    require(len(instances) == 2 and set(lookup['small']) == {(i, s) for i in instances for s in SEEDS},
            'Expected two instances x three common seeds')
    rows = []
    for key in sorted(lookup['small']):
        a, b = lookup['large'][key]['hv'], lookup['small'][key]['hv']
        require(b > 0, 'Small-network HV is zero; relative improvement is undefined')
        rows.append(dict(configuration=configuration, pair_instance=key[0], seed=key[1],
                         small_hv=b, large_hv=a, hv_difference=a-b,
                         improvement_percent=100*(a-b)/b))
    return rows


def compromise(front):
    """Same choice/tie-breaks as phase2_common.own_selection; original P80 only."""
    z = np.asarray([inv.vector(r) for r in front])
    require(len(z) > 0 and np.isfinite(z).all(), 'Invalid optimization front')
    scaled = (z-z.min(0)) / np.where(z.max(0) > z.min(0), z.max(0)-z.min(0), 1.)
    distance = np.linalg.norm(scaled, axis=1)
    ids = [inv.exact_id(r) for r in front]
    return min(range(len(z)), key=lambda i: (distance[i], z[i, 0], z[i, 2], z[i, 1], ids[i]))


def added_usage(row, entry, small_arcs, large_arcs):
    """Count each allocated cargo portion once even when it uses several added arcs."""
    inv.validate_decision(row, entry)
    batches = {(b['origin'], b['destination'], int(b['batch_id'])): b for b in entry['batches']}
    total = sum(float(b['quantity']) for b in batches.values())
    require(total > 0, 'Nonpositive cargo quantity')
    used, allocated = 0., 0.
    details = []
    for block in row['decision']:
        key = (block['origin'], block['destination'], int(block['batch_id']))
        quantity = float(batches[key]['quantity'])
        for j, part in enumerate(block['allocations']):
            keys = list(zip(part['nodes'][:-1], part['nodes'][1:], part['modes']))
            require(all(k in large_arcs for k in keys), 'Plan contains an unknown large-network arc')
            added = sorted(set(keys) - small_arcs)
            teu = quantity * float(part['share'])
            allocated += teu
            if added:
                used += teu
            details.append(dict(batch_id=key[2], origin=key[0], destination=key[1], allocation=j,
                                share=part['share'], allocated_TEU=teu, uses_added_arc=bool(added),
                                added_arcs=';'.join('/'.join(k) for k in added)))
    require(abs(allocated-total) <= 1e-7 * max(1., total) and -1e-8 <= used <= total+1e-8,
            'Invalid allocated-cargo accounting')
    return dict(total_TEU=total, added_arc_TEU=used, added_arc_TEU_percent=100*used/total), details


def compare_scenarios(small, large, small_arrays, large_arrays):
    require(small['size'] == large['size'] == 5000 and small['seed'] == large['seed']
            and small['stochastic'] is True and large['stochastic'] is True, 'Scenario identity differs')
    for key, array in (('travel_keys', 'travel'), ('border_keys', 'border')):
        sk, lk = [tuple(k) for k in small[key]], [tuple(k) for k in large[key]]
        require(len(sk) == len(set(sk)) and len(lk) == len(set(lk)), 'Duplicate scenario keys')
        require(small_arrays[array].shape == (len(sk), 5000)
                and large_arrays[array].shape == (len(lk), 5000), 'Scenario dimensions differ')
        indices = {k: i for i, k in enumerate(lk)}
        require(set(sk) <= set(lk), 'Small-network scenario keys missing from large network')
        require(np.isfinite(small_arrays[array]).all() and np.isfinite(large_arrays[array]).all(),
                'Nonfinite scenario values')
        require(np.array_equal(small_arrays[array], large_arrays[array][[indices[k] for k in sk]]),
                'Common ' + array + ' scenario draws differ')
    for key in ('arc_border_event', 'border_event_mean_h'):
        sd, ld = {tuple(k): v for k, v in small[key]}, {tuple(k): v for k, v in large[key]}
        require(all(k in ld and ld[k] == v for k, v in sd.items()), 'Common border event mapping/mean differs')


def analyze(root, out):
    files = {}

    def pin(path, expected=None):
        inv.retain(path, files, expected)
        return Path(path)

    def get(path, expected=None):
        return read(pin(path, expected))

    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=EXP, text=True).strip()
    started = datetime.now(timezone.utc).isoformat()
    complete = get(root/'COMPLETE.json')
    require(complete['completed'] and complete['alpha'] == .8, 'Network experiment not complete/P80')
    plan = signed(get(root/'PLAN.json'))
    require(plan['experiment_protocol'] == 'network-scale-p80-s0-s7-s10-v1'
            and plan['sha256'] == complete['plan_sha256'], 'Wrong source experiment')
    require(plan['settings']['confidence'] == .8 and plan['settings']['budget'] == 5000, 'Wrong search definition')
    for name in ('code_files', 'input_files', 'source_files'):
        for path, expected in plan[name].items():
            pin(path, expected)
    manifest = signed(get(root/'oos/PLAN.json'))
    require(manifest['plan_sha256'] == plan['sha256'] and manifest['alpha'] == .8, 'OOS source mismatch')
    require(get(root/'oos/COMPLETE.json')['completed'], 'OOS reevaluation is not complete')
    for path, expected in manifest['files'].items():
        pin(path, expected)
    location = get(root/'RESULT_LOCATION.json')
    for path, expected in location['files'].items():
        pin(path, expected)
    old = Path(location['directory'])
    old_bounds = get(old/'NETWORK_CONFIGURATION_BOUNDS.json')
    old_rows = csv_rows(pin(old/'PER_RUN_HV.csv'))
    old_hv = {(r['instance'], int(r['seed'])): float(r['hv']) for r in old_rows
              if r['method'] == SHARED and int(r['evaluation_scenarios']) == 5000}
    require(len(old_hv) == 36, 'Original SL panel incomplete')
    archive = module('expansion_readonly_archive', pin(EXP/'formal_icm_s0_v1/src/support/transformer_ppo/archive.py'))
    engine = module('expansion_readonly_network_loader', pin(EXP/'formal_icm_s0_v1/src/baseline_uncertainty.py'))
    pin(Path(__file__))
    networks = {}
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        for net in ('small', 'large'):
            book = pin(root/'inputs/networks'/(net+'.xlsx'))
            loaded = engine.load_network_from_extended(str(book))
            networks[net] = {(a.from_node, a.to_node, a.mode): asdict(a) for a in loaded[5]}
            require(len(networks[net]) == len(loaded[5]), 'Duplicate network arc identities')
    (out/'NETWORK_LOADER_LOG.txt').write_text(log.getvalue(), encoding='utf-8')
    small_arcs, large_arcs = set(networks['small']), set(networks['large'])
    require(len(small_arcs) == 708 and len(large_arcs) == 978 and small_arcs <= large_arcs,
            'Network topology differs from the saved experiment')
    require(all(networks['small'][k] == networks['large'][k] for k in small_arcs), 'Common arc parameters differ')
    inv.csv_write(out/'ADDED_ARCS.csv', [dict(origin=k[0], destination=k[1], mode=k[2]) for k in sorted(large_arcs-small_arcs)])
    groups = manifest['groups']
    require(len(groups) == 12 and len({g['instance'] for g in groups}) == 12, 'Incomplete source groups')
    packets, arrays, scenarios = {}, {}, {}
    for g in groups:
        folder = Path(g['folder'])
        p = signed(get(folder/'INPUTS.json'))
        require(p['sha256'] == g['inputs_sha256'] and p['alpha'] == .8, 'Packet identity mismatch')
        entry = p['instance']
        require(entry in plan['tables']['Table7'] and entry['instance_id'] == g['instance']
                and entry['network'] == g['network'], 'Instance differs from source plan')
        require(Path(p['workbook']).resolve() == (root/'inputs/networks'/(g['network']+'.xlsx')).resolve(),
                'Evaluation workbook mismatch')
        meta = get(folder/'evaluations'/TAG/'COMPLETE.json')
        require(meta['alpha'] == .8 and meta['size'] == 5000 and meta['completed'], 'Expected complete P80/5000 pack')
        for ext, expected in meta['scenario_files'].items():
            pin(folder/'scenarios'/(TAG+ext), expected)
        for chunk in meta['chunks']:
            pin(folder/'evaluations'/TAG/chunk['name'], chunk['sha256'])
        arrays[g['instance']] = full.load_pack(folder, p, TAG)
        sm = get(folder/'scenarios'/(TAG+'.json'))
        pin(folder/'scenarios'/(TAG+'.npz'), sm['data_sha256'])
        require(meta['scenario_digest'] == sm['scenario_digest'] and meta['seed'] == sm['seed']
                == p['seeds']['5000'] and sm['seed'] != entry['ccp100_seed'], 'Scenario seed/digest mismatch')
        scenarios[g['instance']] = (sm, folder/'scenarios'/(TAG+'.npz'))
        packets[g['instance']] = p
        print('[NETWORK-EXPANSION] 已核对复评包', g['instance'], flush=True)
    scenario_checks, pair_checks = [], []
    for pair_id in sorted({p['instance']['pair_id'] for p in packets.values()}):
        pair = {p['instance']['network']: (name, p) for name, p in packets.items()
                if p['instance']['pair_id'] == pair_id}
        require(set(pair) == {'small', 'large'}, 'Network pair missing')
        sn, sp = pair['small']; ln, lp = pair['large']
        check = pair_input_check(sp, lp)
        inv.save(out/('PAIR_INPUT_CHECK_'+pair_id+'.json'), check)
        require_pair_input_match(check)
        pair_checks.append(check)
        print('[NETWORK-EXPANSION] 配对货物/采样参数一致：', pair_id,
              '| 单独记录的 sampling_diagnostics 差异项：', len(check['diagnostic_differences']), flush=True)
        sm, sf = scenarios[sn]; lm, lf = scenarios[ln]
        with np.load(sf, allow_pickle=False) as sa, np.load(lf, allow_pickle=False) as la:
            compare_scenarios(sm, lm, {k: sa[k] for k in ('travel', 'border')},
                              {k: la[k] for k in ('travel', 'border')})
        scenario_checks.append(dict(pair_instance=pair_id, scenarios=5000, seed=sm['seed'],
            common_travel_arcs=len(sm['travel_keys']), common_border_events=len(sm['border_keys']), exact_match=True))
    records, selected, allocation_rows = [], [], []
    vectors = {}
    for name, packet in packets.items():
        by_id = {r['exact_decision_id']: i for i, r in enumerate(packet['decisions'])}
        runs = [r for r in packet['source_runs'] if r['method'] == SHARED]
        require(len(runs) == 3 and {r['seed'] for r in runs} == set(SEEDS), 'SL search seeds incomplete')
        for run in runs:
            require(run['run_path'] in manifest['files'] and run['front_path'] in manifest['files'], 'Unpinned source run')
            saved = get(run['run_path']); front = get(run['front_path'])
            require(saved['completed'] and saved['alpha'] == .8 and saved['arm'] == SHARED
                    and saved['seed'] == run['seed'] and saved['plan_sha256'] == plan['sha256']
                    and saved['model_bundle_sha256'] == plan['model_bundle_sha256'], 'Frozen SL provenance differs')
            require(saved['real_objective_evaluation_count'] in (4999, 5000), 'Not a full-budget final front')
            ids = [inv.exact_id(r) for r in front]
            expected = [r['exact_decision_id'] for r in packet['memberships']
                        if r['method'] == SHARED and r['seed'] == run['seed']]
            from collections import Counter
            require(Counter(ids) == Counter(expected) and len(ids) == run['final_solutions'] > 0,
                    'Saved final-front membership differs')
            for r in front:
                inv.validate_decision(r, packet['instance'])
            ix = [by_id[k] for k in ids]
            points = arrays[name]['quantiles'][ix]
            previous = hv(points, old_bounds[packet['report_bounds_unit']], archive.exact_hv_3d)
            require(abs(previous-old_hv[(name, run['seed'])]) <= 1e-10, 'Original HV did not reproduce')
            key = (name, run['seed']); vectors[key] = points
            base = dict(configuration=run['configuration'], network=run['network'], instance=name,
                        pair_instance=packet['instance']['pair_id'], seed=run['seed'])
            records.append(dict(**base, final_solutions=len(front), actual_evaluations=saved['real_objective_evaluation_count'],
                search_seconds=float(saved['optimisation_seconds']), original_separate_bounds_hv=old_hv[key],
                reproduced_separate_bounds_hv=previous, reproduced_hv_error=abs(previous-old_hv[key]),
                reevaluated_infeasible=int((~arrays[name]['feasible'][ix]).sum())))
            if run['network'] == 'large':
                index = compromise(front)
                usage, detail = added_usage(front[index], packet['instance'], small_arcs, large_arcs)
                selected.append(dict(**base, source_front=run['front_path'], source_front_index=index,
                    exact_decision_id=ids[index], **usage))
                allocation_rows.extend(dict(**base, **row) for row in detail)
    require(len(records) == 36 and len(selected) == 18, 'Incomplete SL report')
    bounds, pairs, summary = {}, [], []
    for ci, (cfg, batches) in enumerate(CONFIGS):
        rr = [r for r in records if r['configuration'] == cfg]
        all_points = np.concatenate([vectors[(r['instance'], r['seed'])] for r in rr])
        b = dict(minimum=all_points.min(0).tolist(), maximum=all_points.max(0).tolist(),
                 reference=REF, hv_divisor=DIVISOR, alpha=.8, evaluation_scenarios=5000,
                 scope='SL only; both networks, both paired instances and all three seeds; saved final solutions')
        bounds[cfg] = b
        for r in rr:
            r['hv'] = hv(vectors[(r['instance'], r['seed'])], b, archive.exact_hv_3d)
        pp = paired_rows(rr, cfg)
        bs = 529110000 + ci
        low, high = bootstrap(np, pp, 'improvement_percent', bs)
        large_usage = [r for r in selected if r['configuration'] == cfg]
        require(len(large_usage) == 6, 'Expected six large-network compromise plans')
        summary.append(dict(configuration=cfg, batches=batches, paired_runs=6, evaluation_scenarios=5000,
            small_SL_mean_HV=mean(r['small_hv'] for r in pp), large_SL_mean_HV=mean(r['large_hv'] for r in pp),
            large_vs_small_mean_paired_percent=mean(r['improvement_percent'] for r in pp),
            ci95_low=low, ci95_high=high, median_paired_percent=median(r['improvement_percent'] for r in pp),
            mean_HV_difference=mean(r['hv_difference'] for r in pp),
            large_compromise_added_arc_TEU_percent=mean(r['added_arc_TEU_percent'] for r in large_usage),
            large_compromise_added_arc_TEU_percent_min=min(r['added_arc_TEU_percent'] for r in large_usage),
            large_compromise_added_arc_TEU_percent_max=max(r['added_arc_TEU_percent'] for r in large_usage),
            bootstrap_seed=bs, bootstrap_replicates=50000))
        pairs.extend(pp)
    inv.verify(files)
    inv.save(out/'PAIR_INPUT_CHECKS.json', pair_checks)
    inv.save(out/'COMMON_CONFIGURATION_BOUNDS.json', bounds)
    for name, rows in (('SCENARIO_PAIR_CHECKS', scenario_checks), ('PER_RUN_HV', records),
                       ('PAIRED_HV', pairs), ('COMPROMISE_ADDED_ARCS', selected),
                       ('COMPROMISE_ALLOCATIONS', allocation_rows), ('SUMMARY', summary)):
        inv.csv_write(out/(name+'.csv'), rows)
    lines = ['α=0.8；只读共同边界重算；新增搜索0、方案评价0、训练0。',
        '原报告按网络×配置分别定界；本报告按配置合并大小网络SL全部最终解的fresh_5000 P80目标值定界。',
        '两个实例分别使用自己的5000个独立实现；每对大小网络的共有弧和口岸数组已逐项确认完全一致。',
        '共同参考点(1.1,1.1,1.1)，HV除以1.331；不筛掉任何已存最终解。',
        '先种子平均，再实例平均；95%区间为配置内实例→配对种子的50000次层级bootstrap。',
        '折中方案按原100优化场景P80前沿的范围归一化、等权理想点距离选取；每份TEU经过多条新增弧只计一次。',
        '配置 | 小网络SL平均HV | 大网络SL平均HV | 大相对小配对变化% [95%区间] | 大网络折中方案新增弧TEU%']
    for r in summary:
        lines.append(f"{r['configuration']} | {r['small_SL_mean_HV']:.6f} | {r['large_SL_mean_HV']:.6f} | "
                     f"{r['large_vs_small_mean_paired_percent']:+.2f} [{r['ci95_low']:+.2f}, {r['ci95_high']:+.2f}] | "
                     f"{r['large_compromise_added_arc_TEU_percent']:.2f}")
    sentences = [
        '在共同归一化边界及5000个配对独立复评场景下，大网络SL相对小网络的平均配对HV变化为'+
        '、'.join(f"{r['configuration']} {r['large_vs_small_mean_paired_percent']:+.2f}%" for r in summary)+'。',
        '95%区间完全高于零的配置为'+('、'.join(r['configuration'] for r in summary if r['ci95_low'] > 0) or '无')+
        '；包含零的配置为'+('、'.join(r['configuration'] for r in summary if r['ci95_low'] <= 0 <= r['ci95_high']) or '无')+
        '；完全低于零的配置为'+('、'.join(r['configuration'] for r in summary if r['ci95_high'] < 0) or '无')+'。',
        '大网络最终折中方案中，经过至少一条新增弧的TEU比例依次为'+
        '、'.join(f"{r['configuration']} {r['large_compromise_added_arc_TEU_percent']:.2f}%" for r in summary)+'。',
        '上述结果比较同一冻结SL模型在两个网络上的已存搜索结果；仅使用新增弧的比例不能单独证明这些弧造成了全部HV变化。']
    text = '\n'.join(lines+['']+sentences)+'\n'
    (out/'REPORT.txt').write_text(text, encoding='utf-8')
    inv.save(out/'SOURCE_MANIFEST.json', dict(files=files, source_files_unchanged=True))
    inv.save(out/'REPORT.json', dict(protocol=PROTOCOL, completed=True, alpha=.8, commit=commit,
        source_experiment_commit=plan['commit'], source_plan_sha256=plan['sha256'], source=str(root),
        started_utc=started, finished_utc=datetime.now(timezone.utc).isoformat(),
        new_searches=0, new_objective_evaluations=0, training_updates=0, hv_recalculations=72,
        original_HV_reproduction_passed=36, scenario_pairs_verified=6, paired_runs=18,
        summaries=summary, summary_sentences=sentences))
    print(text, flush=True)
    print('[NETWORK-EXPANSION] COMPLETE', out, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent', type=Path, default=DIAG/'ccp_alpha08_network_scale_s0_s7_s10_v1')
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    root = args.parent.resolve()
    out = (args.out or DIAG/('network_expansion_common_hv_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))).resolve()
    require(root != out and root not in out.parents, 'Output must be outside the old experiment directory')
    out.mkdir(parents=True, exist_ok=False)
    print('[NETWORK-EXPANSION] 新目录：', out, flush=True)
    try:
        analyze(root, out)
    except Exception as exc:
        inv.save(out/'STOP.json', dict(completed=False, error=type(exc).__name__+': '+str(exc),
                                      new_searches=0, new_objective_evaluations=0, training_updates=0))
        raise


if __name__ == '__main__':
    main()
