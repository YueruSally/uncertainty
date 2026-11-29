"""Synthetic checks only; fixtures are not experiment observations."""
import copy
from pathlib import Path
import tempfile
import unittest
from run import (sea_teu, usage_audit, freeze, digest, canonical, read_profile,
                 PROFILE, DATA, EXP, read)


class SavedPlanAuditChecks(unittest.TestCase):
    def test_split_cargo_counted_once_across_multiple_water_legs(self):
        entry = dict(batches=[dict(batch_id=1,origin='Ningbo',destination='Hamburg',quantity=100)])
        row = dict(decision=[dict(batch_id=1,origin='Ningbo',destination='Hamburg',allocations=[
            dict(nodes=['Ningbo','Shanghai','Hamburg'],modes=['water','water'],share=.4),
            dict(nodes=['Ningbo','Hamburg'],modes=['rail'],share=.6)])])
        keys={('Ningbo','Shanghai','water'),('Shanghai','Hamburg','water'),('Ningbo','Hamburg','rail')}
        x=sea_teu(row,entry,keys)
        self.assertEqual(x['water_teu'],40)
        self.assertEqual(x['china_international_water_teu'],40)
        self.assertEqual(x['water_teu_percent'],40)
        row['decision'][0]['allocations'][0]['nodes'][1]='Unlisted'
        with self.assertRaisesRegex(ValueError,'unknown arc'):
            sea_teu(row,entry,keys)

    def test_complete_panel_and_missing_run(self):
        # Exercise real saved-front validator, selection, OOS metadata and aggregation.
        import sys
        sys.path.insert(0,str(EXP/'final_front_oos_hv_v1'))
        import inventory as inv
        with tempfile.TemporaryDirectory(prefix='sea-border-synthetic-') as temp:
            parent=Path(temp)/'parent'; out=Path(temp)/'audit'; out.mkdir()
            bundle=dict(settings=dict(confidence=.8),checkpoints=['synthetic'])
            freeze(parent/'shared_model/BUNDLE.json',bundle)
            bh=digest(parent/'shared_model/BUNDLE.json')
            freeze(parent/'SL_SELECTION.json',dict(shared_bundle_sha256=bh))
            u=read_profile(PROFILE)
            entries=[];jobs=[]
            for c in range(9):
                for j in range(2):
                    n=f'synthetic-S{c}-{j}'
                    e=dict(instance_id=n,configuration=f'S{c}',ccp100_seed=10000+c*2+j,
                        batches=[dict(origin='Ningbo',destination='Hamburg',batch_id=1,quantity=100)])
                    entries.append(e)
                    for seed in (993001,993002,993003):
                        folder=parent/'runs'/n/str(seed)
                        t=dict(table='Table5',arm='ICM_SHARED_SUPERVISED',instance=n,seed=seed,entry=e,folder=str(folder))
                        jobs.append(t)
                        front=[]
                        # Endpoint cost/emission tradeoff plus middle compromise.
                        for z,share in [([0.,2.,2.],0.),([1.,1.,1.],.4),([2.,0.,0.],1.)]:
                            r=dict(optimisation_objectives=dict(zip(inv.OBJECTIVES,z)),training_feasible=True,
                                decision=[dict(origin='Ningbo',destination='Hamburg',batch_id=1,allocations=[
                                    dict(nodes=['Ningbo','Hamburg'],modes=['water'],share=share),
                                    dict(nodes=['Ningbo','Hamburg'],modes=['rail'],share=1-share)])])
                            r['decision_fingerprint']=inv.saved_fingerprint(r);front.append(r)
                        freeze(folder/'final_feasible_nondominated.json',front)
                        freeze(folder/'RUN_COMPLETE.json',dict(completed=True,alpha=.8,real_objective_evaluation_count=5000,
                            instance=n,arm=t['arm'],seed=seed,model_bundle_sha256=bh))
                        freeze(folder/'configuration.json',dict(alpha=.8,training_size=100,seeds=dict(training=e['ccp100_seed']),uncertainty=u))
                        freeze(folder/'JOB_COMPLETE.json',dict(task_sha256=canonical(t),files={str(p):digest(p) for p in folder.iterdir()}))
                    packet=parent/'oos/instances/Table5'/n
                    freeze(packet/'INPUTS.json',dict(instance=e,alpha=.8,source_config=dict(uncertainty=u)))
                    for size in (100,1000,5000):
                        freeze(packet/'scenarios'/f'fresh_{size}.json',dict(size=size,seed=20000+size,
                            border_keys=[],scenario_digest='synthetic-not-experiment'))
            plan=dict(alpha=.8,settings=dict(confidence=.8),tables=dict(Table5=entries),code_files={str(DATA):digest(DATA)})
            plan['sha256']=canonical(plan);freeze(parent/'PLAN.json',plan)
            freeze(parent/'EVALUATION_TASKS.json',dict(tasks=jobs))
            keys={('Ningbo','Hamburg','water'),('Ningbo','Hamburg','rail')}
            rows=usage_audit(parent,out,u,keys,{})
            self.assertEqual(len(rows),10)
            self.assertEqual(rows[-1]['runs'],54)
            self.assertEqual(rows[-1]['water_teu_percent'],40.)
            # Only mutate disposable synthetic inputs, never a real output.
            (parent/'EVALUATION_TASKS.json').unlink()
            freeze(parent/'EVALUATION_TASKS.json',dict(tasks=jobs[:-1]))
            with self.assertRaisesRegex(ValueError,'Not all 54 runs'):
                usage_audit(parent,out,u,keys,{})


if __name__ == '__main__':
    unittest.main()
