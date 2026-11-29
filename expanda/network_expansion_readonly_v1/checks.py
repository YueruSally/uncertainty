"""Synthetic read-only/report checks; no experimental searches or evaluations."""
import contextlib
import copy
import io
from pathlib import Path
import shutil
import tempfile
import unittest

import analyze as a


def decision(origin='A', destination='B', allocations=None):
    row = dict(training_feasible=True, optimisation_objectives=dict(cost=1., emission=2., makespan=3.),
        source_solution_id='synthetic', decision=[dict(origin=origin, destination=destination, batch_id=1,
        allocations=allocations or [dict(nodes=[origin, destination], modes=['road'], share=1.)])])
    row['decision_fingerprint'] = a.inv.saved_fingerprint(row)
    return row


class Checks(unittest.TestCase):
    def test_realised_network_diagnostics_are_not_sampler_parameters(self):
        uncertainty = dict(mode_time_cv=dict(road=.15, rail=.1, water=.2), border_delay_max_factor=3.5,
                           border_mean_source='node_border', distribution='lognormal',
                           sampling_diagnostics={'transport_multiplier': {
                               'road': dict(sample_count=50000, mean=1.001, cv=.149)}})
        small = dict(instance=dict(pair_id='test-pair', batches=[dict(quantity=100, LT=500)]),
                     source_config=dict(uncertainty=uncertainty))
        large = copy.deepcopy(small)
        large['source_config']['uncertainty']['sampling_diagnostics']['transport_multiplier']['road'].update(
            sample_count=68800, mean=.999, cv=.151)
        before = copy.deepcopy((small, large))
        self.assertNotEqual(small['source_config']['uncertainty'], large['source_config']['uncertainty'])
        check = a.pair_input_check(small, large)
        a.require_pair_input_match(check)
        self.assertTrue(check['passed'])
        self.assertEqual(len(check['diagnostic_differences']), 3)
        self.assertEqual(check['parameter_differences'], [])
        self.assertEqual((small, large), before)

    def test_real_input_differences_still_stop(self):
        small = dict(instance=dict(pair_id='test-pair', batches=[dict(quantity=100, LT=500)]),
                     source_config=dict(uncertainty=dict(mode_time_cv=dict(rail=.1),
                         border_delay_max_factor=3.5, border_mean_source='node_border')))
        for kind in ('cv', 'cap', 'mean_source', 'unknown_key', 'missing_key', 'cargo'):
            with self.subTest(kind=kind):
                large = copy.deepcopy(small)
                u = large['source_config']['uncertainty']
                if kind == 'cv': u['mode_time_cv']['rail'] = .2
                elif kind == 'cap': u['border_delay_max_factor'] = 4.
                elif kind == 'mean_source': u['border_mean_source'] = 'different'
                elif kind == 'unknown_key': u['future_sampler_parameter'] = None
                elif kind == 'missing_key': del u['border_mean_source']
                else: large['instance']['batches'][0]['quantity'] = 101
                check = a.pair_input_check(small, large)
                self.assertFalse(check['passed'])
                with self.assertRaisesRegex(ValueError, 'test-pair'):
                    a.require_pair_input_match(check)

    def test_allocated_teu_is_not_arc_teu(self):
        row = decision(allocations=[dict(nodes=['A','X','Y','B'], modes=['road']*3, share=.4),
                                    dict(nodes=['A','B'], modes=['road'], share=.6)])
        old = {('A','B','road')}
        new = old | {('A','X','road'),('X','Y','road'),('Y','B','road')}
        entry = dict(batches=[dict(origin='A', destination='B', batch_id=1, quantity=100)])
        result, _ = a.added_usage(row, entry, old, new)
        self.assertAlmostEqual(result['added_arc_TEU_percent'], 40.)
        with self.assertRaises(ValueError):
            a.added_usage(row, entry, old, old)

    def test_pair_mean_is_not_ratio_of_means(self):
        rr = [dict(configuration='S0', pair_instance=i, seed=s, network=n,
                   hv=(.1 if i=='a' else .8) if n=='small' else (.2 if i=='a' else .4))
              for i in ('a','b') for s in a.SEEDS for n in ('small','large')]
        pp = a.paired_rows(rr, 'S0')
        self.assertAlmostEqual(a.mean(x['improvement_percent'] for x in pp), 25.)
        with self.assertRaises(ValueError):
            a.paired_rows(rr[:-1], 'S0')
        rr[0]['hv'] = 0.
        with self.assertRaises(ValueError):
            a.paired_rows(rr, 'S0')

    def test_scenarios_compare_keys_not_row_position_and_stop_on_difference(self):
        sm = dict(size=5000, seed=1, stochastic=True, travel_keys=[['A','B','road']],
                  border_keys=[], arc_border_event=[], border_event_mean_h=[])
        lm = dict(sm, travel_keys=[['X','Y','rail'], ['A','B','road']])
        sa = dict(travel=a.np.ones((1,5000)), border=a.np.empty((0,5000)))
        la = dict(travel=a.np.array([a.np.ones(5000)*2, a.np.ones(5000)]), border=a.np.empty((0,5000)))
        a.compare_scenarios(sm, lm, sa, la)
        la['travel'][1,100] += 1e-12
        with self.assertRaises(ValueError):
            a.compare_scenarios(sm, lm, sa, la)

    def test_compromise_matches_existing_selector(self):
        import sys
        sys.path.insert(0, str(a.EXP/'sensitivity_phase2_v1'))
        from phase2_common import own_selection
        front = [decision() for _ in range(4)]
        for row, values in zip(front, ((1,8,8), (5,4,4), (8,1,8), (8,8,1))):
            row['optimisation_objectives'] = dict(zip(('cost','emission','makespan'), values))
        self.assertEqual(a.compromise(front), own_selection(a.np, front, a.inv)['compromise'])
        self.assertEqual(a.compromise(front), 1)

    def test_complete_synthetic_panel_and_source_immutability(self):
        with tempfile.TemporaryDirectory() as td:
            root, out = Path(td)/'source', Path(td)/'derived'
            root.mkdir(); out.mkdir()
            engine = a.module('synthetic_network_loader', a.EXP/'formal_icm_s0_v1/src/baseline_uncertainty.py')
            books = {'small': a.EXP/'network_transfer_b5000_v1/assets/small_aligned.xlsx',
                     'large': a.EXP/'formal_icm_s0_v1/assets/data/data_expanded.xlsx'}
            for net, src in books.items():
                dest = root/'inputs/networks'/(net+'.xlsx'); dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dest)
            with contextlib.redirect_stdout(io.StringIO()):
                arc = engine.load_network_from_extended(str(books['small']))[5][0]
            origin, dest, mode = arc.from_node, arc.to_node, arc.mode
            entries, groups, files, old_rows = [], [], {}, []
            archive = a.module('synthetic_hv', a.EXP/'formal_icm_s0_v1/src/support/transformer_ppo/archive.py')
            bounds = dict(minimum=[0,0,0], maximum=[100,100,100], reference=a.REF, hv_divisor=a.DIVISOR)
            for ci, (cfg, count) in enumerate(a.CONFIGS):
                for rep in (1,2):
                    for net in ('small','large'):
                        pair = f'{cfg}-{rep}'; name = pair+'-'+net
                        entry = dict(instance_id=name, pair_id=pair, configuration=cfg, network=net,
                            ccp100_seed=1, batches=[dict(origin=origin, destination=dest, batch_id=1, quantity=100)])
                        entries.append(entry)
                        folder = root/'oos/instances'/name
                        runs, decisions, members = [], [], []
                        for si, seed in enumerate(a.SEEDS):
                            row = decision(origin, dest, [dict(nodes=[origin,dest], modes=[mode], share=1.)])
                            row['optimisation_objectives'] = dict(cost=20., emission=30., makespan=40.)
                            row['exact_decision_id'] = a.inv.exact_id(row)
                            if not decisions:
                                decisions.append(row)
                            run_folder = root/'runs'/name/str(seed); run_folder.mkdir(parents=True)
                            a.inv.save(run_folder/'front.json', [row])
                            runs.append(dict(configuration=cfg, network=net, instance=name, seed=seed,
                                method=a.SHARED, run_path=str(run_folder/'run.json'),
                                front_path=str(run_folder/'front.json'), final_solutions=1))
                            members.append(dict(method=a.SHARED, seed=seed, exact_decision_id=row['exact_decision_id']))
                        packet = dict(instance=entry, source_config=dict(uncertainty=dict(
                            mode_time_cv=dict(road=.15, rail=.1, water=.2), border_delay_max_factor=3.5,
                            sampling_diagnostics=dict(transport_multiplier=dict(road=dict(
                                sample_count=50000 if net=='small' else 68800,
                                mean=1.001 if net=='small' else .999))))), source_runs=runs,
                            decisions=decisions, memberships=members, seeds={'5000':100+ci*10+rep}, alpha=.8,
                            workbook=str(root/'inputs/networks'/(net+'.xlsx')), report_bounds_unit=net+'/'+cfg)
                        packet['sha256'] = a.canonical(packet)
                        a.inv.save(folder/'INPUTS.json', packet)
                        sp = folder/'scenarios'; sp.mkdir()
                        a.np.savez_compressed(sp/(a.TAG+'.npz'), travel=a.np.ones((1,5000)), border=a.np.empty((0,5000)))
                        scenario = dict(size=5000, seed=packet['seeds']['5000'], stochastic=True,
                            travel_keys=[[origin,dest,mode]], border_keys=[], arc_border_event=[], border_event_mean_h=[],
                            scenario_digest='synthetic-identical', data_sha256=a.digest(sp/(a.TAG+'.npz')))
                        a.inv.save(sp/(a.TAG+'.json'), scenario)
                        ep = folder/'evaluations'/a.TAG; ep.mkdir(parents=True)
                        q = a.np.array([[40-rep, 40+rep, 40+ci]], dtype=float) - (3 if net=='large' else 0)
                        a.np.savez_compressed(ep/'chunk.npz', quantiles=q, feasible=a.np.array([True]),
                                             decision_ids=a.np.array([row['exact_decision_id']]))
                        a.inv.save(ep/'COMPLETE.json', dict(completed=True, alpha=.8, inputs_sha256=packet['sha256'],
                            tag=a.TAG, size=5000, seed=scenario['seed'], scenario_digest=scenario['scenario_digest'],
                            scenario_files={ext:a.digest(sp/(a.TAG+ext)) for ext in ('.json','.npz')},
                            chunks=[dict(name='chunk.npz', sha256=a.digest(ep/'chunk.npz'))]))
                        for r in runs:
                            old_rows.append(dict(instance=name, seed=r['seed'], method=a.SHARED,
                                evaluation_scenarios=5000, hv=a.hv(q,bounds,archive.exact_hv_3d)))
                        groups.append(dict(instance=name, network=net, folder=str(folder), inputs_sha256=packet['sha256']))
            plan = dict(alpha=.8, experiment_protocol='network-scale-p80-s0-s7-s10-v1', commit='synthetic',
                        settings=dict(confidence=.8, budget=5000), code_files={}, input_files={}, source_files={},
                        model_bundle_sha256='synthetic-model', tables=dict(Table7=entries))
            plan['sha256'] = a.canonical(plan)
            a.inv.save(root/'PLAN.json', plan)
            a.inv.save(root/'COMPLETE.json', dict(completed=True, alpha=.8, plan_sha256=plan['sha256']))
            for g in groups:
                pp = a.read(Path(g['folder'])/'INPUTS.json')
                for r in pp['source_runs']:
                    a.inv.save(r['run_path'], dict(completed=True, alpha=.8, arm=a.SHARED, seed=r['seed'],
                        plan_sha256=plan['sha256'], model_bundle_sha256=plan['model_bundle_sha256'],
                        real_objective_evaluation_count=4999, optimisation_seconds=1.))
                    for path in (r['run_path'], r['front_path']):
                        files[path] = a.digest(path)
            manifest = dict(plan_sha256=plan['sha256'], alpha=.8, groups=groups, files=files)
            manifest['sha256'] = a.canonical(manifest)
            a.inv.save(root/'oos/PLAN.json', manifest)
            a.inv.save(root/'oos/COMPLETE.json', dict(completed=True))
            old = root/'results'; old.mkdir()
            a.inv.save(old/'NETWORK_CONFIGURATION_BOUNDS.json', {n+'/'+c:bounds for n in ('small','large') for c,_ in a.CONFIGS})
            a.inv.csv_write(old/'PER_RUN_HV.csv', old_rows)
            a.inv.save(root/'RESULT_LOCATION.json', dict(directory=str(old), files={str(p):a.digest(p) for p in old.iterdir()}))
            original = {str(p):a.digest(p) for p in root.rglob('*') if p.is_file()}
            with contextlib.redirect_stdout(io.StringIO()):
                a.analyze(root, out)
            self.assertEqual(original, {str(p):a.digest(p) for p in root.rglob('*') if p.is_file()})
            report = a.read(out/'REPORT.json')
            self.assertTrue(report['completed'])
            self.assertEqual(report['original_HV_reproduction_passed'], 36)
            self.assertTrue(all(r['large_vs_small_mean_paired_percent'] > 0 for r in report['summaries']))
            self.assertEqual(len(a.csv_rows(out/'PAIRED_HV.csv')), 18)
            pairs = a.read(out/'PAIR_INPUT_CHECKS.json')
            self.assertEqual(len(pairs), 6)
            self.assertTrue(all(p['passed'] and p['diagnostic_differences'] for p in pairs))


if __name__ == '__main__':
    unittest.main()
