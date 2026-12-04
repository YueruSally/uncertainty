#!/usr/bin/env python3
"""Existing EV/CCP/P100 fronts on exact saved 1,000 draws. No search/training."""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / 'ev_shared_sl_v1'))
from ev_common import read, require, digest, canonical, pin, verify, plan_for, hv_value
from report import csv_write, make_report, make_hv_report


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def save(path, value):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)


def status(root, stage, **kw):
    value = dict(stage=stage, completed=False, pid=os.getpid(), new_searches=0, training_updates=0,
                 updated_utc=datetime.now(timezone.utc).isoformat())
    value.update(kw)
    tmp = root / 'STATUS.writing'
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(root / 'STATUS.json')
    print('[EV-CCP-WORST]', json.dumps(value, ensure_ascii=False), flush=True)


def run(args, out):
    from phase2_common import checked_plan
    from source_alignment import confidence_reference_groups
    from evaluation import runtime, sample_values, routes
    ep = plan_for(args.ev)
    cp = checked_plan(Path(ep['confidence_root']))
    pins = {}
    for f in (args.ev / 'PLAN.json', args.ev / 'COMPLETE.json', Path(ep['confidence_root']) / 'PLAN.json'):
        pin(f, pins)
    require(read(args.ev / 'COMPLETE.json')['completed'], 'EV is incomplete')
    require(ep['entries'] == cp['entries'] and ep['seeds'] == cp['search_seeds'], 'Instances/seeds differ')
    expected_instances = {f'joint-confirm-{cfg}-{i:03d}' for cfg in ('S2', 'S0', 'S7') for i in (1, 2)}
    require({e['instance_id'] for e in ep['entries']} == expected_instances and
            len(ep['entries']) == 6 and set(ep['seeds']) == {993001, 993002, 993003},
            'Not the requested two development instances and three seeds')
    require(ep['fixed_gates'] == cp['fixed_gates'], 'Solver gates differ')
    groups, _ = confidence_reference_groups(Path(ep['confidence_root']), cp, pins)
    bounds_file = pin(ep['bounds_source'], pins)
    bounds = read(bounds_file)
    original_hv_file = pin(bounds_file.parent / 'PER_RUN_HV.csv', pins)
    old_ccp = {(r['instance'], int(r['seed'])): float(r['hv']) for r in read_csv(original_hv_file)
               if r['table'] == 'Table5' and r['method'] == 'ICM_SHARED_SUPERVISED' and
               int(r['evaluation_scenarios']) == 1000}
    np, ev, hv, full, inv, io = runtime()
    jobs = []
    for e in ep['entries']:
        name = e['instance_id']
        inp = ep['inputs'][name]
        unit = 'Table5/' + name
        require(bounds[unit] == inp['bounds'], 'Frozen bounds changed')
        for seed in ep['seeds']:
            folder = args.ev / 'searches' / name / ('seed_' + str(seed))
            jobs.append(dict(method='EV', instance=name, seed=seed, configuration=e['configuration'],
                front_path=str(folder / 'final_feasible_nondominated.json'),
                run_path=str(folder / 'RUN_COMPLETE.json'), config_path=str(folder / 'configuration.json')))
    for method, tag in [('CCP', 'a80_80_80'), ('WORST', 'a100_100_100')]:
        jobs.extend(dict(s, method=method) for s in groups[tag]['sources'])
    pairing = []
    for j in jobs:
        for field in ('front_path', 'run_path', 'config_path'):
            pin(j[field], pins)
        r = read(j['run_path'])
        require(r.get('completed') and r['instance'] == j['instance'] and r['seed'] == j['seed'], 'Wrong run identity')
        require(r['real_objective_evaluation_count'] in (4999, 5000), 'Not full evaluation budget')
        require((r['real_objective_evaluation_count'], r['stop_reason']) in
                ((5000, 'evaluation_cap'), (4999, 'atomic_pair_budget_remainder')),
                'Search did not stop at the configured budget boundary')
        cfg = read(j['config_path'])
        require(cfg['population'] == 250 and cfg['evaluation_budget'] == 5000, 'Search settings differ')
        source_u = ep['inputs'][j['instance']]['config']['uncertainty']
        for key in ('mode_time_cv', 'mode_time_max_factor', 'border_delay_cv',
                    'border_delay_max_factor', 'border_mean_source', 'border_include_customs'):
            require(cfg['uncertainty'][key] == source_u[key], 'Different uncertainty setting: ' + key)
        if j['method'] == 'EV':
            require(r['objective_model'] == 'EV_expected_inputs', 'Not the expected-input EV formulation')
        else:
            alpha = .8 if j['method'] == 'CCP' else 1.
            require(cfg['evaluation_mode'] == 'ccp' and cfg['training_size'] == 100 and
                    cfg.get('confidence_vector', [cfg['alpha']] * 3) == [alpha] * 3,
                    'Not the requested CCP confidence vector')
        front = read(j['front_path'])
        require(front and r['final_front_size'] == len(front), 'Incomplete final front')
        e = next(x for x in ep['entries'] if x['instance_id'] == j['instance'])
        require(cfg['instance_id'] == e['instance_id'] and cfg['instance_digest'] == e['instance_digest'] and
                int(cfg['seeds']['algorithm']) == int(j['seed']), 'Run uses different cargo/instance or seed')
        for row in front:
            inv.validate_decision(row, e)
        j['configuration'] = e['configuration']
        pairing.append(dict(configuration=e['configuration'], instance=e['instance_id'], seed=j['seed'],
            method=j['method'], instance_digest=cfg['instance_digest'], optimisation_scenario_digest=cfg['scenario_digest'],
            source_run=j['run_path'], source_config=j['config_path'], source_front=j['front_path'],
            actual_evaluations=r['real_objective_evaluation_count'], stop_reason=r['stop_reason']))
    require(len(jobs) == 54, 'Expected 54 saved searches')
    for name in expected_instances:
        stochastic = [r['optimisation_scenario_digest'] for r in pairing
                      if r['instance'] == name and r['method'] in ('CCP', 'WORST')]
        require(len(stochastic) == 6 and len(set(stochastic)) == 1,
                'CCP and (1,1,1) optimisation scenario identities differ: ' + name)
    # Check all six instance files and OOS sets before evaluating any new solution.
    scenario_checks = []
    for e in ep['entries']:
        name = e['instance_id']; inp = ep['inputs'][name]; stem = Path(inp['scenario_stem'])
        for path in (args.ev / 'instances' / (name + '.json'), Path(inp['instance_source'])):
            require(read(pin(path, pins)) == e, 'Saved EV/main instance content differs: ' + name)
        for ext in ('.json', '.npz'):
            pin(stem.with_suffix(ext), pins)
        sc = io.load_scenarios(np, ev, stem.with_suffix('.json'), stem.with_suffix('.npz'))
        ev_meta = read(pin(args.ev / 'evaluations' / name / 'EVALUATION.json', pins))
        require(sc.size == 1000 and sc.stochastic and sc.seed != e['ccp100_seed'] and
                ev.scenario_digest(sc) == inp['scenario_digest'] == ev_meta['scenario_digest'],
                'EV/main 1,000 scenario identity differs: ' + name)
        require(ev_meta['completed'] and ev_meta['scenario_count'] == 1000 and
                ev_meta['bounds'] == inp['bounds'] == bounds['Table5/' + name],
                'EV/main normalisation differs: ' + name)
        hv_value(np, hv, [], inp['bounds'])
        scenario_checks.append(dict(instance=name, scenario_count=1000, scenario_seed=sc.seed,
            scenario_digest=inp['scenario_digest'], scenario_source=str(stem),
            bounds_source=str(bounds_file), bounds_sha256=canonical(inp['bounds']),
            EV_main_scenarios_identical=True, EV_main_bounds_identical=True))
    csv_write(out / 'INPUT_PAIRING_CHECK.csv', pairing)
    csv_write(out / 'SCENARIO_AND_BOUNDS_CHECK.csv', scenario_checks)
    save(out / 'INPUT_AUDIT.json', dict(passed=True, runs=54, bounds_source=str(bounds_file),
         scenarios='Exact EV PLAN inputs: main fresh_1000; no new draws', fixed_gates=ep['fixed_gates'],
         EV_commit=ep['commit'], confidence_commit=cp['commit'],
         analysis_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=EXP, text=True).strip()))
    if args.check_only:
        save(out / 'CHECK_ONLY.json', dict(passed=True, evaluated_solutions=0))
        status(out, 'checks_complete', check_only=True)
        return
    run_rows, solution_rows, representatives, structures = [], [], [], []
    reproduction = []
    raw_root = out / 'new_evaluations'
    raw_root.mkdir()
    for ei, e in enumerate(ep['entries']):
        name = e['instance_id']; inp = ep['inputs'][name]
        status(out, 'loading_saved_scenarios', instance=name, instances_done=ei, instances_total=6)
        stem = Path(inp['scenario_stem'])
        for ext in ('.json', '.npz'):
            pin(stem.with_suffix(ext), pins)
        sc = io.load_scenarios(np, ev, stem.with_suffix('.json'), stem.with_suffix('.npz'))
        require(sc.size == 1000 and sc.seed != e['ccp100_seed'] and
                ev.scenario_digest(sc) == inp['scenario_digest'], 'OOS scenario mismatch')
        er = io.evaluator(ev, Path(inp['instance_source']), inp['config'], Path(ep['workbook']), .8)
        full.activate(ev, sc)
        cache = {}
        ev_eval = args.ev / 'evaluations' / name
        meta = read(pin(ev_eval / 'EVALUATION.json', pins))
        require(meta['completed'] and meta['scenario_count'] == 1000 and
                meta['scenario_digest'] == inp['scenario_digest'] and meta['bounds'] == inp['bounds'],
                'EV evaluation source mismatch')
        ev_solutions = {r['decision']: r for r in read_csv(pin(ev_eval / 'SOLUTION_SUMMARY.csv', pins))}
        ev_hvs = {(int(r['seed']), r['statistic']): float(r['hv'])
                  for r in read_csv(pin(ev_eval / 'RUN_SUMMARY.csv', pins))}
        per_instance = [j for j in jobs if j['instance'] == name]
        decisions = {}
        for j in per_instance:
            decisions.update({inv.exact_id(r): r for r in read(j['front_path'])})
        main_folder = stem.parent.parent
        packet = read(pin(main_folder / 'INPUTS.json', pins))
        require(packet['alpha'] == .8 and packet['instance'] == e, 'Main evaluation packet differs')
        pack_meta_path = main_folder / 'evaluations/fresh_1000/COMPLETE.json'
        pack_meta = read(pin(pack_meta_path, pins))
        for chunk in pack_meta['chunks']:
            pin(pack_meta_path.parent / chunk['name'], pins)
        arrays = full.load_pack(main_folder, packet, 'fresh_1000')
        require(arrays['means'].shape == arrays['quantiles'].shape and
                np.isfinite(arrays['means']).all(), 'Missing saved main-study means')
        main_cache = {str(key): dict(mean=arrays['means'][i], P80=arrays['quantiles'][i],
                                    objective_source=str(pack_meta_path))
                      for i, key in enumerate(arrays['decision_ids'])}
        for j in per_instance:
            if j['method'] == 'CCP':
                require(all(inv.exact_id(row) in main_cache for row in read(j['front_path'])),
                        'A CCP solution is missing from the existing main evaluation pack')
        folder = raw_root / name; folder.mkdir()
        start = time.monotonic()
        evaluated = 0
        for k, (key, row) in enumerate(sorted(decisions.items())):
            if key in ev_solutions:
                m = ev_solutions[key]; path = Path(m['raw_file'])
                require(m['scenario_digest'] == inp['scenario_digest'] and int(m['scenario_count']) == 1000,
                        'Wrong saved raw scenario set')
                require(digest(pin(path, pins)) == m['raw_sha256'], 'EV raw array hash differs')
                with np.load(path, allow_pickle=False) as f:
                    values = f['objectives'].copy()
            elif key in main_cache:
                cache[key] = main_cache[key]
                continue
            else:
                values, _, _ = sample_values(np, ev, er, row, False)
                evaluated += 1
                path = folder / (key + '.npz')
                with path.open('xb') as f:
                    np.savez_compressed(f, objectives=values, scenario_digest=inp['scenario_digest'])
            require(values.shape == (3, 1000) and np.isfinite(values).all(), 'Invalid raw objective array')
            mean = values.mean(axis=1)
            p80 = np.partition(values, 799, axis=1)[:, 799]
            if key in main_cache:
                require(np.allclose(mean, main_cache[key]['mean'], rtol=full.RTOL, atol=full.ATOL) and
                        np.allclose(p80, main_cache[key]['P80'], rtol=full.RTOL, atol=full.ATOL),
                        'Same EV/main decision has inconsistent objective summaries')
            cache[key] = dict(mean=mean, P80=p80, objective_source=str(path))
            if k % 20 == 0 or k + 1 == len(decisions):
                elapsed = time.monotonic() - start
                status(out, 'existing_front_1000_evaluation', instance=name,
                       instances_done=ei, instances_total=6, done=k+1, total=len(decisions),
                       estimated_remaining_instance_seconds=elapsed/(k+1)*(len(decisions)-k-1))
        for j in per_instance:
            record = read(j['run_path']); front = read(j['front_path'])
            ids = [inv.exact_id(row) for row in front]
            common = dict(configuration=e['configuration'], instance=name, seed=int(j['seed']), method=j['method'])
            rr = dict(**common, final_plans=len(ids), search_seconds=float(record['optimisation_seconds']),
                      convergence_instrumentation_seconds=float(record.get('convergence_instrumentation_seconds', 0)),
                      source_run=j['run_path'], source_front=j['front_path'], bounds_source=str(bounds_file),
                      scenario_source=str(stem), scenario_digest=inp['scenario_digest'])
            for stat in ('P80', 'mean'):
                points = np.asarray([cache[key][stat] for key in ids])
                hv_info = hv_value(np, hv, points, inp['bounds'])
                rr['HV_' + stat] = hv_info['hv']
                for field in ('below_lower_bound', 'above_upper_bound', 'outside_reference'):
                    rr[stat + '_' + field] = hv_info[field]
                for oi, obj in enumerate(('cost', 'emission', 'makespan')):
                    rr['minimum_' + stat + '_' + obj] = float(points[:, oi].min() / (1e6 if obj == 'emission' else 1.))
                for key, p in zip(ids, points):
                    solution_rows.append(dict(**common, decision=key, statistic=stat,
                        cost_USD=float(p[0]), emission_t=float(p[1]/1e6), makespan_h=float(p[2]),
                        objective_source=cache[key]['objective_source']))
                expected = ev_hvs[rr['seed'], stat] if j['method'] == 'EV' else (
                    old_ccp[name, rr['seed']] if j['method'] == 'CCP' and stat == 'P80' else None)
                if expected is not None:
                    err = abs(expected - hv_info['hv'])
                    require(err <= 1e-10, 'Existing HV failed to reproduce: ' + str(common))
                    reproduction.append(dict(**common, statistic=stat, old_hv=expected, recomputed_hv=hv_info['hv'],
                                             absolute_difference=err))
            for label, oi in ([] if args.hv_only else [('minimum_cost', 0), ('minimum_makespan', 2)]):
                index = min(range(len(ids)), key=lambda i: (cache[ids[i]]['P80'][oi],
                    *cache[ids[i]]['P80'].tolist(), ids[i]))
                row = front[index]; key = ids[index]
                representatives.append(dict(**common, selection=label, decision=key,
                    P80=cache[key]['P80'].tolist(), decision_blocks=row['decision'], source_front=j['front_path']))
                for rt in routes(np, er, row):
                    structures.append(dict(**common, selection=label, decision=key, **rt))
            run_rows.append(rr)
        save(folder / 'COMPLETE.json', dict(completed=True, scenario_digest=inp['scenario_digest'],
             reused_EV_solutions=sum(k in ev_solutions for k in decisions),
             reused_main_solutions=sum(k in main_cache and k not in ev_solutions for k in decisions),
             newly_evaluated_solutions=evaluated, unique_solutions=len(decisions)))
    csv_write(out / 'SOURCE_HV_CHECK.csv', reproduction)
    if args.hv_only:
        make_hv_report(out, run_rows)
        verify(pins)
        save(out / 'SOURCE_FILES.json', pins)
        save(out / 'BOUNDS.json', {e['instance_id']: ep['inputs'][e['instance_id']]['bounds'] for e in ep['entries']})
        save(out / 'COMPLETE.json', dict(completed=True, searches_reused=54, new_searches=0,
            training_updates=0, new_scenarios=0, evaluation_scenarios=1000,
            reports=['PER_RUN_HV.csv', 'SUMMARY.csv', 'PAIRED_HV.csv']))
        status(out, 'complete', completed=True, runs=54, results=str(out))
        print((out / 'REPORT.txt').read_text(), flush=True)
        return
    csv_write(out / 'PER_RUN.csv', run_rows)
    csv_write(out / 'PER_SOLUTION_OBJECTIVES.csv', solution_rows)
    csv_write(out / 'ROUTE_METRICS.csv', structures)
    from report import average
    route_keys = sorted({(r['configuration'], r['method'], r['selection'], r['metric'], r['item']) for r in structures})
    route_summary = []
    for key in route_keys:
        rr = [r for r in structures if (r['configuration'], r['method'], r['selection'], r['metric'], r['item']) == key]
        require(len(rr) == 6, 'Incomplete route-statistic panel')
        route_summary.append(dict(zip(('configuration', 'method', 'selection', 'metric', 'item'), key),
                                  mean_value=average(rr, 'value')))
    csv_write(out / 'ROUTE_SUMMARY.csv', route_summary)
    save(out / 'SELECTED_PLANS.json', representatives)
    make_report(out, run_rows)
    verify(pins)
    save(out / 'SOURCE_FILES.json', pins)
    save(out / 'BOUNDS.json', {e['instance_id']: ep['inputs'][e['instance_id']]['bounds'] for e in ep['entries']})
    save(out / 'COMPLETE.json', dict(completed=True, searches_reused=54, new_searches=0, training_updates=0,
         new_scenarios=0, evaluation_scenarios=1000, configurations=['S2', 'S0', 'S7'],
         reports=['SUMMARY.csv', 'PAIRED_HV.csv', 'PAIRED_OBJECTIVE_MINIMA.csv', 'ROUTE_METRICS.csv']))
    status(out, 'complete', completed=True, runs=54, results=str(out))
    print((out / 'REPORT.txt').read_text(), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ev', type=Path, default=EXP / 'results/ev')
    p.add_argument('--out', type=Path)
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--hv-only', action='store_true', help='Only report the requested 1,000-scenario percentile HV comparison')
    a = p.parse_args()
    out = a.out or EXP / 'results' / ('ev_ccp_worst_1000_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    out.mkdir(parents=True, exist_ok=False)
    print('NEW OUTPUT:', out, flush=True)
    try:
        status(out, 'preflight')
        run(a, out)
    except Exception as e:
        status(out, 'stopped', error=type(e).__name__ + ': ' + str(e))
        raise


if __name__ == '__main__':
    main()
