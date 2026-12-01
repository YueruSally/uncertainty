"""Export raw outcomes for every final EV solution; no method comparisons."""
from ev_common import *
import math
import shutil
import time
from dataclasses import asdict


def summarize(np, values, planned, arrivals, deadlines):
    require(values.shape[0] == 3 and values.ndim == 2 and values.shape[1] >= 2, 'Invalid objective samples')
    require(arrivals.shape == (len(deadlines), values.shape[1]), 'Invalid batch arrival samples')
    require(np.isfinite(values).all() and np.isfinite(arrivals).all(), 'Non-finite raw outcomes')
    ordered = np.sort(values, axis=1)
    metrics = {}
    for j, obj in enumerate(OBJECTIVES):
        metrics.update({obj + '_planned_EV': float(planned[j]), obj + '_mean': float(values[j].mean()),
                        obj + '_sd': float(values[j].std(ddof=1)), obj + '_max': float(values[j].max()),
                        obj + '_reliability': float(np.mean(values[j] <= planned[j]))})
        for q in (50, 80, 90, 95):
            metrics[obj + '_P' + str(q)] = float(ordered[j, math.ceil(q / 100 * values.shape[1]) - 1])
    metrics['joint_reliability'] = float(np.all(values <= np.asarray(planned)[:, None], axis=0).mean())
    late = arrivals > np.asarray(deadlines)[:, None]
    metrics['batch_scenario_window_violation'] = float(late.mean())
    metrics['scenario_any_batch_window_violation'] = float(np.any(late, axis=0).mean())
    metrics['ontime_percent'] = 100 * (1 - metrics['batch_scenario_window_violation'])
    return metrics


def structure(np, er, row):
    from evaluation import routes
    ind = er.restore(row)
    total = sum(b.quantity for b in er.batches)
    require(total > 0, 'Zero shipment quantity')
    volume = {m: 0. for m in ('road', 'rail', 'water')}
    visited = set()
    for b in er.batches:
        for al in ind.od_allocations[(b.origin, b.destination, b.batch_id)]:
            if al.share <= 1e-12:
                continue
            for m in set(al.path.modes):
                volume[m] += float(b.quantity * al.share)
            for arc in al.path.arcs:
                if arc.is_border_arc:
                    visited.update((arc.from_node, arc.to_node))
    rt = routes(np, er, row)
    wide = dict(total_TEU=float(total), border_nodes=json.dumps(sorted(visited)), border_node_count=len(visited))
    for m, v in volume.items():
        wide[m + '_TEU'] = v; wide[m + '_TEU_share'] = v / total
    for r in rt:
        if r['metric'] == 'mode_TEU_km_share':
            wide[r['item'] + '_TEU_km_share'] = r['value']
        elif r['metric'] in ('split_batch_fraction', 'mean_paths_per_batch'):
            wide[r['metric']] = r['value']
    return wide, rt


def planned_services(np, ev, er, row, expected):
    """Observe the original simulator's departure choices; do not invent genes."""
    ind = er.restore(row); base = ev.base
    original = base.next_departure_time_programB
    service_rows, path_rows = [], []
    try:
        for batch in er.batches:
            for ai, al in enumerate(ind.od_allocations[(batch.origin, batch.destination, batch.batch_id)]):
                if al.share <= 1e-12:
                    continue
                common = dict(batch_id=int(batch.batch_id), allocation=ai, share=float(al.share),
                              nodes=json.dumps(al.path.nodes), modes=json.dumps(al.path.modes))
                calls = []
                def depart(t, entries):
                    departure = original(t, entries)
                    chosen = [dict(entry_index=i, **asdict(entry)) for i, entry in enumerate(entries)
                              if original(t, [entry]) == departure]
                    require(chosen, 'Could not identify selected timetable entry')
                    calls.append(dict(common, service_sequence=len(calls), ready_h=float(t),
                                      departure_h=float(departure), selected_tied_entries=json.dumps(chosen)))
                    return departure
                base.next_departure_time_programB = depart
                base._PATH_SCENARIO_CACHE = {}
                result = base.simulate_path_over_scenarios(al.path, batch, er.tt, er.trans_map, er.border, expected)
                require(not result.missing_timetable and np.isfinite(result.arrival_h).all(), 'Invalid EV service trace')
                service_rows.extend(calls)
                path_rows.append(dict(common, planned_path_arrival_h=float(result.arrival_h[0])))
    finally:
        base.next_departure_time_programB = original
        base._PATH_SCENARIO_CACHE = {}
    return service_rows, path_rows


def evaluate(root, p, t):
    from evaluation import runtime, sample_values
    np, ev, hv, full, inv, io = runtime()
    entry = t['entry']; name = entry['instance_id']; inp = p['inputs'][name]; out = Path(t['folder'])
    er = io.evaluator(ev, root / 'instances' / (name + '.json'), inp['config'], Path(p['workbook']), .8)
    stem = Path(inp['scenario_stem'])
    scenario = io.load_scenarios(np, ev, stem.with_suffix('.json'), stem.with_suffix('.npz'))
    require(scenario.size == 1000 and ev.scenario_digest(scenario) == inp['scenario_digest'], 'OOS scenarios changed')
    sources = t['sources']; decisions = {}; membership = []; runs = []
    for s in sources:
        folder = Path(s['folder']); record = read(folder / 'RUN_COMPLETE.json')
        require(record['completed'] and record['objective_model'] == 'EV_expected_inputs', 'Incomplete EV source search')
        front = read(folder / 'final_feasible_nondominated.json')
        for row in front:
            inv.validate_decision(row, entry); key = inv.exact_id(row)
            if key in decisions:
                require(np.allclose(inv.vector(row), inv.vector(decisions[key]), rtol=full.RTOL, atol=full.ATOL),
                        'Same decision has different EV objectives')
            decisions[key] = row
            membership.append(dict(configuration=entry['configuration'], instance=name, seed=s['seed'], decision=key,
                                   source_solution_id=row['source_solution_id']))
        runs.append(dict(configuration=entry['configuration'], instance=name, seed=s['seed'], final_plans=len(front),
                         actual_evaluations=record['real_objective_evaluation_count'],
                         search_seconds=record['optimisation_seconds'],
                         convergence_instrumentation_seconds=record['convergence_instrumentation_seconds'],
                         source_run=str(folder / 'RUN_COMPLETE.json'), source_front=str(folder / 'final_feasible_nondominated.json')))
    expected = ev.base.build_expected_value_scenario_set(er.arcs, er.border, seed=0,
        border_event_definitions=ev.base.BORDER_EVENT_DEFINITIONS,
        border_mean_source=er.uncertainty['border_mean_source'])
    require(ev.scenario_digest(expected) == p['expected_scenario_digest'], 'Roundtrip EV inputs changed')
    full.activate(ev, expected); ev.base.RISK_METRIC = 'deterministic'
    reproduction = []; services = []; path_arrivals = []
    for key, row in sorted(decisions.items()):
        values, _, _ = sample_values(np, ev, er, row, False)
        require(values.shape == (3, 1) and np.allclose(values[:, 0], inv.vector(row), rtol=full.RTOL, atol=full.ATOL),
                'EV planned objectives do not reproduce: ' + key)
        reproduction.append(dict(decision=key, max_abs_error=float(np.max(np.abs(values[:, 0] - inv.vector(row))))))
        ss, pp = planned_services(np, ev, er, row, expected)
        services.extend(dict(decision=key, **v) for v in ss)
        path_arrivals.extend(dict(decision=key, **v) for v in pp)
    csv_write(out / 'EV_OBJECTIVE_REPRODUCTION.csv', reproduction)
    # An all-road front can have no scheduled services; still export the schema.
    if services:
        csv_write(out / 'PLANNED_SERVICES.csv', services)
    else:
        with (out / 'PLANNED_SERVICES.csv').open('x', newline='', encoding='utf-8-sig') as f:
            csv.writer(f).writerow(['decision','batch_id','allocation','share','nodes','modes',
                                   'service_sequence','ready_h','departure_h','selected_tied_entries'])
    csv_write(out / 'EV_PATH_ARRIVALS.csv', path_arrivals)
    full.activate(ev, scenario); ev.base.RISK_METRIC = 'ccp'
    ev.base.CONFIDENCE_COST = ev.base.CONFIDENCE_EMISSION = ev.base.CONFIDENCE_TIME = .8
    raw = out / 'raw'; raw.mkdir(); summaries = []; structures = []; route_rows = []
    batch_ids = np.asarray([b.batch_id for b in er.batches]); deadlines = np.asarray([b.LT for b in er.batches])
    batch_rows = []; start = time.monotonic()
    for i, (key, row) in enumerate(sorted(decisions.items())):
        require(shutil.disk_usage(out).free > 1024**3, 'Less than 1 GiB free; stop before raw export')
        values, ontime, arrivals = sample_values(np, ev, er, row, True)
        planned = np.asarray(inv.vector(row)); metrics = summarize(np, values, planned, arrivals, deadlines)
        require(abs(metrics['ontime_percent'] - 100 * ontime) < 1e-10, 'On-time summary disagrees with evaluator')
        path = raw / (key + '.npz')
        with path.open('xb') as f:
            np.savez_compressed(f, objectives=values, planned_objectives=planned, batch_arrivals=arrivals,
                                batch_ids=batch_ids, batch_deadlines=deadlines, scenario_indices=np.arange(1000))
        summaries.append(dict(decision=key, configuration=entry['configuration'], instance=name,
            scenario_count=scenario.size, scenario_seed=scenario.seed, scenario_digest=inp['scenario_digest'],
            raw_file=str(path), raw_sha256=digest(path), **metrics))
        wide, rt = structure(np, er, row); structures.append(dict(decision=key, **wide))
        route_rows.extend(dict(decision=key, **r) for r in rt)
        batch_rows.extend(dict(decision=key, batch_id=int(b.batch_id), deadline_h=float(b.LT),
            window_violation=float(np.mean(arrivals[j] > b.LT))) for j, b in enumerate(er.batches))
        if i % 25 == 0 or i + 1 == len(decisions):
            write(out / 'PROGRESS.json', dict(done=i + 1, total=len(decisions), instance=name, updated_utc=stamp()))
            print('[EV-REEVALUATION]', name, i + 1, '/', len(decisions), flush=True)
    csv_write(out / 'SOLUTION_SUMMARY.csv', summaries)
    csv_write(out / 'SOLUTION_STRUCTURE.csv', structures)
    csv_write(out / 'ROUTE_METRICS.csv', route_rows)
    csv_write(out / 'BATCH_WINDOW_VIOLATIONS.csv', batch_rows)
    csv_write(out / 'MEMBERSHIP.csv', membership)
    lookup = {r['decision']: r for r in summaries}; run_rows = []; objective_rows = []
    for r in runs:
        ids = [m['decision'] for m in membership if m['seed'] == r['seed']]
        for statistic in ('mean', 'P80'):
            pts = [[lookup[k][obj + '_' + statistic] for obj in OBJECTIVES] for k in ids]
            h = hv_value(np, hv, pts, inp['bounds'])
            run_rows.append(dict(r, statistic=statistic, evaluation_scenarios=1000, **h,
                                bounds_source=p['bounds_source'], bounds_unit='Table5/' + name))
            for key, point in zip(ids, pts):
                objective_rows.append(dict(instance=name, seed=r['seed'], decision=key, statistic=statistic,
                                           **dict(zip(OBJECTIVES, point))))
    csv_write(out / 'RUN_SUMMARY.csv', run_rows)
    csv_write(out / 'UNNORMALIZED_OBJECTIVES.csv', objective_rows)
    freeze(out / 'EVALUATION.json', dict(completed=True, scenario_source=inp['scenario_stem'],
        scenario_digest=inp['scenario_digest'], scenario_count=1000, expected_inputs_digest=p['expected_scenario_digest'],
        final_solutions=len(membership), unique_decisions=len(decisions), evaluation_seconds=time.monotonic() - start,
        raw_objective_units=['USD', 'g CO2', 'h'], objective_axis=list(OBJECTIVES),
        quantiles='ceil(q*n)-th order statistic, without interpolation', sd='sample, ddof=1',
        reliability='actual <= planned EV value; joint means all three, same scenario',
        window_violation='whole batch last split arrival > LT; denominator batch-scenario pairs',
        all_final_plans_retained=True, source_runs=runs, bounds=inp['bounds']))
