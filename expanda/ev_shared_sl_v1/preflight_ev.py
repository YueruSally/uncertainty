"""Read original settings, exact OOS draws and main-study HV bounds before work."""
from ev_common import *
from collections import Counter
from dataclasses import asdict
import inspect
import math
import platform
import socket
import subprocess


def prepare(root, confidence, bounds_source=None):
    if (root / 'PLAN.json').exists():
        p = plan_for(root)
        require(p['confidence_root'] == str(confidence), 'Different resume source')
        if bounds_source:
            require(p['bounds_source'] == str(bounds_source), 'Different resume HV bounds')
        return p
    require(not any(f.name not in ('.lock', 'logs', 'STATUS.json', 'PREFLIGHT_ATTEMPTS') for f in root.iterdir()),
            'New EV output must be empty; preserve an incomplete preflight and use --out with a new path')
    from phase2_common import checked_plan
    p0 = checked_plan(confidence)
    files = dict(p0['files'])
    pin(confidence / 'PLAN.json', files)
    from source_alignment import confidence_reference_groups
    groups, confidence_status = confidence_reference_groups(confidence, p0, files)
    parent = Path(p0['parent'])
    entries = p0['entries']
    require(Counter(e['configuration'] for e in entries) == {'S2': 2, 'S0': 2, 'S7': 2},
            'Confidence formal-instance scope changed')
    seed_sets = [{s['seed'] for s in p0['sources'] if s['instance'] == e['instance_id']} for e in entries]
    require(all(s == set(p0['search_seeds']) and len(s) == 3 for s in seed_sets), 'Search seeds disagree')
    configs = [read(pin(s['config_path'], files)) for s in p0['sources']]
    require(len(configs) == len(entries) * len(p0['search_seeds']), 'Missing baseline formal runs')
    generations = {c['generations'] for c in configs}
    require(len(generations) == 1, 'Baseline generation limits differ')
    for c in configs:
        require(c['population'] == p0['settings']['population'] and
                c['evaluation_budget'] == p0['settings']['budget'], 'Formal solver setting mismatch')
    other = groups['a100_100_100']
    for s in other['sources']:
        c = read(pin(s['config_path'], files))
        for field in ('generations', 'population', 'evaluation_budget', 'crossover_rate', 'mutation_rate'):
            require(c[field] == configs[0][field], 'Confidence runs differ in ' + field)
    # Pin the actual per-combination protocol, not only its parent description.
    variant_plan = read(pin(confidence / 'variants/a100_100_100/PLAN.json', files))
    require(variant_plan['parent_plan_sha256'] == p0['sha256'] and
            canonical({k: v for k, v in variant_plan.items() if k != 'sha256'}) == variant_plan['sha256'],
            'P100 training plan identity differs')
    for source in other['sources']:
        require(read(source['run_path'])['plan_sha256'] == variant_plan['sha256'],
                'P100 reference run belongs to another training plan: ' + source['run_path'])
    for key, value in p0['training_protocol'].items():
        if key not in ('confidence', 'confidence_vector'):
            require(variant_plan['protocol'][key] == value, 'Training protocol changed: ' + key)
    require(variant_plan['fixed_gates'] == p0['fixed_gates'], 'Fixed gates differ')
    collection_configs = [confidence / 'variants/a100_100_100/collection' / e['instance_id'] / arm / 'configuration.json'
                          for e in p0['training_entries'] for arm in ('COLLECT_I', 'COLLECT_CM')]
    for path in collection_configs:
        c = read(pin(path, files))
        require(c['generations'] == configs[0]['generations'] and
                c['population'] == p0['training_protocol']['population'] and
                c['evaluation_budget'] == p0['training_protocol']['budget'], 'Reference collection solver mismatch')
    if bounds_source is None:
        std = DIAG / 'ccp_standard_nsga2_alpha08_v1'
        location = read(pin(std / 'RESULT_LOCATION.json', files))
        report_dir = Path(location['directory'])
        info = read(pin(report_dir / 'REPORT.json', files))
        require(info.get('completed') and info.get('alpha') == .8, 'Main P80 report not complete')
        bounds_source = report_dir / 'INSTANCE_BOUNDS.json'
        require(location['files'][str(bounds_source)] == digest(bounds_source), 'Main bounds provenance changed')
    bounds = read(pin(bounds_source, files))
    from evaluation import runtime
    np, ev, hv, full, inv, io = runtime()
    workbook = pin(EXP / 'formal_icm_s0_v1/assets/data/data_expanded.xlsx', files)
    settings = json.loads(json.dumps(p0['settings']))
    protocol = json.loads(json.dumps(p0['training_protocol']))
    require(settings['population'] == protocol['population'], 'Collection/search populations differ')
    inputs = {}
    config = configs[0]
    for e in entries:
        name = e['instance_id']; directory = parent / 'oos/instances/Table5' / name
        packet = read(pin(directory / 'INPUTS.json', files))
        require(packet['instance'] == e and packet['alpha'] == .8, 'OOS instance mismatch')
        stem = directory / 'scenarios/fresh_1000'
        for ext in ('.json', '.npz'):
            pin(stem.with_suffix(ext), files)
        sc = io.load_scenarios(np, ev, stem.with_suffix('.json'), stem.with_suffix('.npz'))
        require(sc.size == 1000 and sc.stochastic and sc.seed != e['ccp100_seed'], 'OOS scenarios not independent 1000')
        require(sc.seed == packet['seeds']['1000'], 'OOS seed not the saved main-study seed')
        unit = 'Table5/' + name
        require(unit in bounds, 'No main-study bounds for ' + name)
        hv_value(np, hv, [], bounds[unit])
        cfg = packet['source_config']
        keys = ('mode_time_cv', 'mode_time_max_factor', 'border_delay_cv', 'border_delay_max_factor',
                'border_mean_source', 'border_include_customs')
        require(all(cfg['uncertainty'][k] == config['uncertainty'][k] for k in keys), 'Different uncertainty profiles')
        inputs[name] = dict(scenario_stem=str(stem), scenario_seed=sc.seed,
                            scenario_digest=ev.scenario_digest(sc), bounds=bounds[unit],
                            config=cfg, instance_source=str(directory / 'instance.json'))
        pin(directory / 'instance.json', files)
    # The original confidence experiment uses 5000 draws; use the existing main
    # fresh_1000, not the first 1000 rows of its unrelated fresh_5000.
    first = entries[0]
    er = io.evaluator(ev, Path(inputs[first['instance_id']]['instance_source']), config, workbook, .8)
    b = ev.base; u = config['uncertainty']
    require(b.CROSSOVER_RATE == configs[0]['crossover_rate'] and
            b.MUTATION_RATE == configs[0]['mutation_rate'], 'Loaded solver differs from source records')
    expected = b.build_expected_value_scenario_set(er.arcs, er.border, seed=0,
        border_event_definitions=b.BORDER_EVENT_DEFINITIONS, border_mean_source=u['border_mean_source'])
    nominal = b.build_scenario_set(er.arcs, er.border, 1, 0, stochastic=False,
        border_event_definitions=b.BORDER_EVENT_DEFINITIONS, border_mean_source=u['border_mean_source'])
    require(ev.scenario_digest(expected) == ev.scenario_digest(nominal), 'Deterministic entry is not direct expected-input EV')
    for mode, cv in u['mode_time_cv'].items():
        cap = u['mode_time_max_factor'][mode]
        if cap is not None:
            sigma = math.sqrt(math.log1p(cv * cv))
            mu = b.calibrated_capped_lognormal_mu(cv, cap)
            require(math.isclose(b.capped_lognormal_mean(mu, sigma, cap), 1., abs_tol=1e-10), 'Transport mean not one')
    for mode, cv in u['border_delay_cv'].items():
        cap = u['border_delay_max_factor']; sigma = math.sqrt(math.log1p(cv * cv))
        mu = b.calibrated_capped_lognormal_mu(cv, cap)
        require(math.isclose(b.capped_lognormal_mean(mu, sigma, cap), 1., abs_tol=1e-10), 'Border mean not preserved')
    arcs = []
    for i, a in enumerate(er.arcs):
        k = (a.from_node, a.to_node, a.mode); event = expected.arc_border_event.get(k)
        require(np.array_equal(expected.travel_multiplier[k], [1.]), 'EV multiplier is not its expectation')
        arcs.append(dict(arc_row=i, **asdict(a), expected_transport_h=b.nominal_arc_travel_time(a, er.tt),
                         distribution_cv=u['mode_time_cv'][a.mode], mean_multiplier=1.,
                         border_event=json.dumps(event), expected_border_event_h=expected.border_event_mean_h.get(event, 0.)))
    border = [dict(exit_node=k[0], entry_node=k[1], mode=k[2], expected_delay_h=v,
                   distribution_cv=u['border_delay_cv'][k[2]], cap_multiple=u['border_delay_max_factor'],
                   source=u['border_mean_source']) for k, v in sorted(expected.border_event_mean_h.items())]
    for k, v in expected.border_event_mean_h.items():
        require(np.array_equal(expected.border_delay_h[k], [v]), 'EV border delay not its expectation')
    nodes = [dict(node=k[0], mode=k[1], expected_node_delay_h=v) for k, v in sorted(er.border.items())]
    root.joinpath('metadata').mkdir(); root.joinpath('instances').mkdir()
    csv_write(root / 'metadata/EV_ARC_EXPECTATIONS.csv', arcs)
    csv_write(root / 'metadata/EV_BORDER_EVENTS.csv', border)
    csv_write(root / 'metadata/EV_NODE_BORDER_EXPECTATIONS.csv', nodes)
    freeze(root / 'metadata/NETWORK_PARAMETERS.json', dict(
        timetables=[dict(key=list(k), entries=[asdict(t) for t in v]) for k, v in sorted(er.tt.items())],
        transshipment=[dict(key=list(k), **v) for k, v in sorted(er.trans_map.items())],
        arcs=arcs))
    io.save_scenarios(np, ev, root / 'metadata/expected_inputs', expected)
    for e in entries + p0['training_entries']:
        freeze(root / 'instances' / (e['instance_id'] + '.json'), e)
    freeze(root / 'instances/catalog.json', dict(instances=p0['training_entries']))
    for f in HERE.iterdir():
        if f.suffix in ('.py', '.sh', '.md'):
            pin(f, files)
    for f in (root / 'metadata').iterdir():
        pin(f, files)
    for f in (root / 'instances').iterdir():
        pin(f, files)
    env = dict(hostname=socket.gethostname(), python=platform.python_version(), numpy=np.__version__,
               cpu_count=os.cpu_count(), executable=sys.executable)
    frozen_files = p0['worker_files']
    citations = {}
    for name in ('sample_capped_mean_one_lognormal', 'build_expected_value_scenario_set', 'nominal_arc_travel_time'):
        fn = getattr(b, name)
        citations[name] = dict(file=inspect.getsourcefile(fn), line=inspect.getsourcelines(fn)[1])
    p = dict(protocol_name='ev-shared-sl-v1', confidence_root=str(confidence), parent=str(parent),
             source_confidence_commit=p0['commit'], commit=subprocess.check_output(
                 ['git', 'rev-parse', 'HEAD'], cwd=EXP, text=True).strip(),
             files=files, entries=entries, training_entries=p0['training_entries'],
             confidence_source_status=confidence_status,
             settings=settings, protocol=protocol, fixed_gates=p0['fixed_gates'],
             confidence_vector=None, objective_mode='expected_inputs_single_scenario',
             generations=next(iter(generations)), seeds=p0['search_seeds'],
             bounds_source=str(bounds_source), inputs=inputs, workbook=str(workbook),
             expected_scenario_digest=ev.scenario_digest(expected), environment=env, evidence=citations,
             collection_generation_source=str(EXP / 'component_screen_b20_v1/worker.py'),
             new_collection_jobs=2 * len(p0['training_entries']), formal_searches=len(entries) * len(p0['search_seeds']),
             training_runs=1, comparisons=False, tests=False, plots=False,
             source_frozen_worker_files=frozen_files)
    p['sha256'] = canonical(p); verify(files); freeze(root / 'PLAN.json', p)
    freeze(root / 'PREFLIGHT.json', dict(passed=True, expected_inputs_single_scenario=True,
        confidence_source_status=confidence_status, identical_instances_seeds_solver_training=True,
        unchanged_fixed_gates=p['fixed_gates'], scenario_source='main P80 fresh_1000, exact saved arrays',
        confidence_original_evaluation_size=5000, ev_evaluation_size=1000,
        mean_one_transport=True, border_cap_mean_calibration_verified=True, generation_cap=p['generations'],
        formal_budget=settings['budget'], collection_budget=protocol['budget'],
        existing_confidence_groups_rerun=False, source_evidence=citations))
    return p
