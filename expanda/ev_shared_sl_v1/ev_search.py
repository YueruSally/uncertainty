"""Expected-input training/search, using original controllers and training code."""
from ev_common import *
from contextlib import contextmanager
import inspect
import time


@contextmanager
def enforce_ev(base, expected_digest):
    from run_ev_ccp_oos_pilot import scenario_digest
    original = base.aggregate_scenario_objectives
    sig = inspect.signature(original)
    proof = dict(calls=0, sample_count=1, mode='deterministic', expected_scenario_digest=expected_digest)
    def aggregate(*args, **kwargs):
        bound = sig.bind(*args, **kwargs); bound.apply_defaults(); v = bound.arguments
        require(v['mode'] == 'deterministic' and
                all(len(v[k]) == 1 for k in ('cost_s', 'emission_s', 'makespan_s')),
                'EV must evaluate one expected-input scenario, not sample mean objectives')
        if not proof['calls']:
            require(scenario_digest(base.ACTIVE_SCENARIO_SET) == expected_digest, 'EV inputs differ from expectation table')
        proof['calls'] += 1
        return original(*args, **kwargs)
    base.aggregate_scenario_objectives = aggregate
    try:
        yield proof
    finally:
        base.aggregate_scenario_objectives = original


def collect(root, p, t):
    sys.path.insert(0, str(EXP / 'alpha08_main_v1'))
    w = load('ev_original_worker08', EXP / 'alpha08_main_v1/worker08.py')
    engine = w.runtime(); engine.torch.set_num_threads(1)
    sys.path.insert(0, str(EXP / 'joint_icm_multiscale_v1'))
    import collection
    import worker
    old = worker.run_episode
    def episode(*args, **kwargs):
        require(kwargs['generations'] == p['generations'], 'Collection generation limit differs from source')
        kwargs.update(evaluation_mode='deterministic', scenario_count=1)
        return old(*args, **kwargs)
    worker.run_episode = episode
    try:
        with enforce_ev(engine.base, p['expected_scenario_digest']) as proof:
            collection.work(root, p['protocol'], t['instance'], t['seed'], t['arm'], Path(t['folder']), p['sha256'])
    finally:
        worker.run_episode = old
    check_run(Path(t['folder']), proof, p)


def check_run(out, proof, p):
    cfg = read(out / 'configuration.json')
    require(proof['calls'] > 0 and cfg['evaluation_mode'] == 'deterministic' and cfg['training_size'] == 1,
            'EV evaluator was not used')
    require(cfg['scenario_digest'] == p['expected_scenario_digest'], 'EV scenario digest differs')
    r = read(out / 'RUN_COMPLETE.json')
    r.update(objective_model='EV_expected_inputs', ev_audit=proof, commit=p['commit'])
    write(out / 'RUN_COMPLETE.json', r)
    # Keep the original config alpha as an explicitly inactive API argument.
    freeze(out / 'EV_DEFINITION.json', dict(model='f(E[durations])', scenario_size=1,
        aggregation='deterministic', confidence_parameter_used=False,
        original_api_alpha=cfg['alpha'], expected_inputs_digest=cfg['scenario_digest']))


def fit(root, p, t):
    sys.path.insert(0, str(EXP / 'joint_icm_multiscale_terminal_v1'))
    import bridge
    import training
    from adapter import fit_fixed_gates
    old = training.save_checkpoint
    curve = []; epoch_started = time.monotonic()
    def save(path, value):
        nonlocal epoch_started
        result = old(path, value)
        if Path(path).name.startswith('resume_'):
            frame = inspect.currentframe().f_back
            require(frame.f_code == training.fit.__code__, 'Training instrumentation caller changed')
            losses = frame.f_locals['losses']
            require(losses, 'Empty training epoch')
            curve.append(dict(seed=frame.f_locals['seed'], epoch=value['epoch'],
                              training_loss_mean=float(bridge.np.mean(losses)),
                              optimizer_steps=len(losses), epoch_seconds=time.monotonic() - epoch_started))
            epoch_started = time.monotonic()
            write(Path(t['folder']) / 'TRAINING_CURVE.json', curve)
        return result
    training.save_checkpoint = save
    started = time.monotonic()
    try:
        bundle = fit_fixed_gates(root, p, Path(t['folder']))
    finally:
        training.save_checkpoint = old
    require(len(curve) == p['protocol']['epochs'] * len(p['protocol']['training_seeds']),
            'Missing per-epoch training losses')
    csv_write(Path(t['folder']) / 'TRAINING_CURVE.csv', curve)
    freeze(Path(t['folder']) / 'EV_TRAINING.json', dict(objective_model='EV_expected_inputs',
        training_seconds=time.monotonic() - started, training_states=bundle['training_states'],
        validation_states=bundle['validation_states'], selected=bundle['selected'],
        gates_fixed=p['fixed_gates'], old_weights_used=False,
        epoch_seconds_note='First interval includes label/scaler setup; bundle records total fit time'))


def search(root, p, t):
    sys.path.insert(0, str(EXP / 'alpha08_main_v1'))
    w = load('ev_search_worker08', EXP / 'alpha08_main_v1/worker08.py')
    engine = w.runtime(); engine.torch.set_num_threads(1)
    from transformer_ppo.archive import exact_hv_3d
    s = p['settings']; e = t['entry']; out = Path(t['folder'])
    bundle = read(root / 'shared_model/BUNDLE.json')
    require(bundle['selected']['gates'] == read(Path(t['model']) / 'BUNDLE.json')['selected']['gates'], 'Model gates changed')
    require(digest(Path(t['model']) / 'BUNDLE.json') == t['bundle_sha256'], 'Model bundle changed')
    policy = w.TrackedPolicy(engine.SharedPolicy(Path(t['model'])))
    curve = []; holders = []; diagnostic_seconds = [0.]
    bounds = p['inputs'][e['instance_id']]['bounds']
    class Controller(engine.BudgetController):
        def record(self, population, phase):
            started = time.perf_counter()
            points = [list(i.objectives) for i in population if i.feasible]
            metric = hv_value(engine.np, exact_hv_3d, points, bounds)
            row = dict(phase=phase, generation=self.generation, evaluations=self.evaluations,
                       feasible_plans=len(points), elapsed_seconds=time.perf_counter() - self.start, **metric)
            curve.append(row)
            with (out / 'CONVERGENCE.jsonl').open('a') as f:
                f.write(json.dumps(dict(row, unnormalized_objectives=points)) + '\n')
            diagnostic_seconds[0] += time.perf_counter() - started
        def log_initial_population(self, population):
            super().log_initial_population(population); self.record(population, 'initialization')
        def log_generation(self, population, boost):
            super().log_generation(population, boost); self.record(population, 'generation')
    def factory(*args, **kwargs):
        ctl = Controller(*args, settings=s, arm=SL, learned=policy, **kwargs)
        holders.append(ctl); return ctl
    original = engine.base.clear_inherited_evaluation_cache
    engine.base.clear_inherited_evaluation_cache = lambda *args: None
    started = time.monotonic()
    try:
        with enforce_ev(engine.base, p['expected_scenario_digest']) as proof:
            r = engine.run_episode(Path(p['workbook']), root / 'instances' / (e['instance_id'] + '.json'),
                out, None, engine.legacy_learning.normalizer(bundle['normalization']),
                algorithm_seed=t['seed'], evaluation_budget=s['budget'], pop_size=s['population'],
                generations=p['generations'], evaluation_mode='deterministic', component='BASE',
                scenario_count=1, ccp_confidence=s['confidence'], uncertainty_profile='transport_border_saa_v1',
                inference_controller_factories={'BASE': factory}, method_override=SL)
    finally:
        engine.base.clear_inherited_evaluation_cache = original
    require(r['real_objective_evaluation_count'] in (s['budget'] - 1, s['budget']) and
            r['hidden_candidate_objective_evaluations'] == 0, 'Formal EV evaluation budget mismatch')
    holders[0].record(holders[0].population, 'final')
    require(curve[-1]['evaluations'] == r['real_objective_evaluation_count'], 'Final convergence count mismatch')
    csv_write(out / 'CONVERGENCE.csv', curve)
    r.update(instance=e['instance_id'], configuration=e['configuration'], seed=t['seed'], arm=SL,
             plan_sha256=p['sha256'], task_sha256=canonical(t),
             model_bundle_sha256=t['bundle_sha256'], worker_wall_seconds=time.monotonic() - started,
             convergence_instrumentation_seconds=diagnostic_seconds[0], eligibility=policy.eligibility)
    write(out / 'RUN_COMPLETE.json', r); check_run(out, proof, p)
    front = read(out / 'final_feasible_nondominated.json')
    require(front, 'Empty feasible final EV front; no automatic retry')
    freeze(out / 'HV_BOUNDS.json', bounds)
    network = read(root / 'metadata/NETWORK_PARAMETERS.json')
    timetable = {tuple(x['key']): x['entries'] for x in network['timetables']}
    decisions = []
    for row in front:
        allocations = []
        for b in row['decision']:
            allocations.append(dict(batch_id=b['batch_id'], origin=b['origin'], destination=b['destination'],
                allocations=[dict(a, services=[dict(origin=x, destination=y, mode=m,
                    timetable_entries=timetable.get((x, y, m), []),
                    choice='earliest feasible departure at arrival time; not an independent chromosome variable')
                    for x, y, m in zip(a['nodes'][:-1], a['nodes'][1:], a['modes'])]) for a in b['allocations']]))
        decisions.append(dict(row, complete_decision=allocations))
    freeze(out / 'FINAL_PLANS_WITH_SERVICES.json', decisions)
