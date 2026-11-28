"""Small synthetic report tests; no experiment searches or old-file mutations."""
import contextlib
import io
import tempfile
import unittest
import csv
from statistics import mean
from addon import *
from reporting import report, relative, interval
import numpy as np


class ReportChecks(unittest.TestCase):
    def test_reject_old_directory_before_writing_status(self):
        from types import SimpleNamespace
        main=load('network_standard_guard_entry',HERE/'entry.py').main
        root=Path(tempfile.mkdtemp(prefix='network-standard-guard-test-')).resolve()
        freeze(root/'PLAN.json',dict(experiment_protocol='ANOTHER_EXPERIMENT'))
        freeze(root/'STATUS.json',dict(completed=True,stage='complete'))
        before={str(p):digest(p) for p in root.iterdir()}
        args=SimpleNamespace(out=root,parent=root.parent/'source',worker=None)
        with self.assertRaisesRegex(ValueError,'another experiment'):main(args)
        verify(before)

    def test_merged_bounds_pairs_times_empty_front_and_source_reproduction(self):
        from network_report import report as old_report
        full,_=oos_modules();_,_,hv=full.load_runtime()
        root=Path(tempfile.mkdtemp(prefix='network-standard-report-test-')).resolve()
        oldroot=root/'original';oldroot.mkdir();addon=root/'addon';addon.mkdir()
        groups=[];merged=[];arrays={}
        for cfg,k in CONFIGS:
            for net in ('small','large'):
                for rep in (1,2):
                    pair=f'{cfg}-{rep}';name=pair+'-'+net
                    packets={}
                    for kind in ('old','new'):
                        folder=(oldroot if kind=='old' else addon)/'oos'/name
                        decisions=[];members=[];runs=[];values=[]
                        for seed in SEEDS:
                            for arm in (('BASE',SHARED) if kind=='old' else (METHOD,)):
                                # Deliberately empty standard final front is retained.
                                empty=kind=='new' and cfg=='S10' and rep==2 and seed==SEEDS[-1]
                                source=folder/f'{seed}-{arm}.json'
                                seconds={METHOD:12,'BASE':20,SHARED:100}[arm]+rep+SEEDS.index(seed)
                                write(source,dict(optimisation_seconds=seconds))
                                runs.append(dict(configuration=cfg,network=net,instance=name,method=arm,seed=seed,
                                    run_path=str(source),final_solutions=0 if empty else 1,actual_evaluations=5000))
                                if empty:continue
                                idx=str(len(values));decisions.append(dict(exact_decision_id=idx))
                                members.append(dict(method=arm,seed=seed,exact_decision_id=idx))
                                a=np.array([10.,20.,30.])+rep+SEEDS.index(seed)
                                a=a*{METHOD:1.3,'BASE':1.,SHARED:.95}[arm]
                                if net=='large':a=a*100+1000
                                values.append(a)
                        packet=dict(instance=dict(pair_id=pair),source_runs=runs,decisions=decisions,memberships=members)
                        freeze(folder/'INPUTS.json',packet);packets[kind]=packet
                        for n in SIZES:
                            shift={100:0,1000:.1,5000:.2}[n]*(100 if net=='large' else 1)
                            arrays[str(folder),'fresh_'+str(n)]=dict(quantiles=np.array(values)+shift,
                                                                   feasible=np.ones(len(values),dtype=bool))
                    g=dict(instance=name,network=net,folder=str(oldroot/'oos'/name),report_bounds_unit=net+'/'+cfg)
                    groups.append(g)
                    merged.append(dict(old_group=g,group={**g,'folder':str(addon/'oos'/name)},**packets))
        def lp(folder,p,tag):return arrays[str(folder),tag]
        oldplan=dict(sha256='TEST',commit='TEST',normalisation_scope='network/configuration',confidence_intervals='TEST')
        with contextlib.redirect_stdout(io.StringIO()):old_report(oldroot,oldplan,dict(groups=groups),np,hv,lp)
        before={str(p):digest(p) for p in oldroot.rglob('*') if p.is_file()}
        plan=dict(old_results=str(oldroot/'results'),bootstrap=dict(seed=498800000,replicates=50000),
                  commit='TEST',parent_commit='TEST',sha256='TEST',normalisation_scope='network/configuration')
        with contextlib.redirect_stdout(io.StringIO()):dest=report(addon,plan,merged,np,hv,lp)
        def rows(name):
            with (dest/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
        self.assertEqual(len(rows('PER_RUN_HV.csv')),324)
        self.assertEqual(len(rows('SEARCH_COUNTS_AND_TIME.csv')),108)
        self.assertEqual(len(rows('ALL_COMPARISONS.csv')),54)
        self.assertEqual(len(rows('SUMMARY.csv')),18)
        self.assertEqual(len(rows('SOURCE_HV_REPRODUCTION.csv')),216)
        self.assertTrue(all(float(r['absolute_error'])<1e-12 for r in rows('SOURCE_HV_REPRODUCTION.csv')))
        self.assertTrue(any(abs(float(r['hv_change_from_bounds_only']))>1e-5 for r in rows('OLD_NEW_HV.csv')))
        summary=rows('ALL_COMPARISONS.csv');pairs=rows('PAIRED_COMPARISONS.csv')
        for r in summary:
            pp=[x for x in pairs if all(x[k]==r[k] for k in ('configuration','network','evaluation_scenarios','method','reference_method'))]
            self.assertEqual(len(pp),6)
            for x in pp:
                d=float(x['hv'])-float(x['reference_hv'])
                self.assertEqual(x['wtl'],'W' if d>.01 else 'L' if d<-.01 else 'T')
                if float(x['reference_hv'])>0:
                    self.assertAlmostEqual(float(x['relative_percent']),100*d/float(x['reference_hv']))
            if r['configuration']=='S10' and r['reference_method']==METHOD:
                self.assertEqual(r['undefined_relative_pairs'],'1')
                self.assertEqual(r['mean_relative_percent'],'')
                self.assertEqual(r['ci95_low'],'')
                self.assertNotEqual(r['hv_difference_ci95_low'],'')
            else:self.assertAlmostEqual(float(r['mean_relative_percent']),mean(float(x['relative_percent']) for x in pp))
        for r in rows('SUMMARY.csv'):
            self.assertAlmostEqual(float(r['adapted_runtime_mean_s']),22.5)
            self.assertAlmostEqual(float(r['shared_runtime_mean_s']),102.5)
            self.assertAlmostEqual(float(r['shared_vs_adapted_runtime_ratio']),102.5/22.5)
        verify(before)  # All original objective packs and reports stayed untouched.
        with contextlib.redirect_stdout(io.StringIO()):self.assertEqual(report(addon,plan,merged,np,hv,lp),dest)

    def test_undefined_ratio_is_not_zero_or_epsilon(self):
        self.assertIsNone(relative(.2,0))
        self.assertEqual(interval(np,[dict(d=None)],'d',123),[None,None])


if __name__=='__main__':unittest.main()
