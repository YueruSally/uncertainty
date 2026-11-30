#!/usr/bin/env python3
"""Orchestration only: original mathematical/solver/training code is unchanged."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import csv
import tempfile

HERE=Path(__file__).resolve().parent
NAMES={
 'main':'ccp_alpha08_portable_main','standard':'ccp_standard_nsga2_portable',
 'network':'ccp_alpha08_network_scale_portable','network_standard':'ccp_standard_nsga2_network_scale_portable',
 'cv_stage1':'ccp_cv_portable_stage1','cv':'ccp_cv_portable_stage2',
 'confidence_audit':'confidence_portable_audit','confidence':'ccp_confidence_portable_phase2',
}


def read(p):return json.loads(Path(p).read_text())


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command',choices=('check','main','standard','network','cv','confidence','report','all'))
    ap.add_argument('--workers',type=int,choices=(1,2),default=1)
    ap.add_argument('--reference-parent',action='store_true')
    ap.add_argument('--resume',action='store_true')
    ap.add_argument('--check-part',choices=('training','evaluation'),help=argparse.SUPPRESS)
    a=ap.parse_args();config=read(HERE/'REPOSITORY.json')
    exp=Path(config['expanda_absolute']);diag=Path(config['diagnostics_absolute'])
    roots={k:diag/v for k,v in NAMES.items()}
    reference={k:Path(v) for k,v in config['source_roots'].items()}
    os.environ.update(PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR='/tmp/research-matplotlib')
    if a.check_part=='training':
        sys.path.insert(0,str(exp/'alpha08_main_v1'));import worker08
        p=worker08.runtime();p.torch.set_num_threads(1)
        for name,cls in [('shared_model',p.SharedPolicy),('independent_model',p.IndependentPolicy)]:
            policy=cls(reference['main']/name)
            assert policy.bundle['settings']['confidence']==.8
        selected=read(reference['main']/'ppo/SELECTION.json')
        p.PilotPolicy(Path(selected['model']))
        sys.path.insert(0,str(exp/'joint_icm_multiscale_v1'))
        import collection,data,training
        assert callable(collection.work) and callable(data.load_dataset) and callable(training.fit)
        print('PASS collection, SL/PPO/search imports and all selected models; no experiment');return
    if a.check_part=='evaluation':
        sys.path.insert(0,str(exp/'final_front_oos_hv_v1'))
        import full
        np,ev,hv=full.load_runtime()
        assert callable(ev.Evaluator.evaluate)
        sys.path.insert(0,str(exp/'sensitivity_phase2_v1'))
        import adapter,evaluation,confidence_analysis
        assert callable(adapter.fit_fixed_gates) and callable(evaluation.evaluate_task)
        print('PASS final-front, CV and confidence evaluation imports; no experiment');return
    if a.command=='check':
        subprocess.run([sys.executable,'-B',str(HERE/'verify.py'),'--container'],check=True)
        for part in ('training','evaluation'):
            subprocess.run([sys.executable,'-B',str(HERE/'container_entry.py'),'check','--check-part',part],check=True)
        subprocess.run([sys.executable,'-B',str(HERE/'source_check.py'),'--config',str(HERE/'REPOSITORY.json'),
                        '--out',str(Path(tempfile.mkdtemp(prefix='repository-check-'))/'source')],check=True)
        print('CHECK COMPLETE: dependency closure and imports; no searches or training');return

    def fresh(key):
        folder=roots[key]
        if folder.exists() and any(folder.iterdir()) and not a.resume:
            raise ValueError('Output already contains data: '+str(folder)+'; choose a new host --work or explicitly --resume')
        folder.mkdir(parents=True,exist_ok=True)
        return str(folder)
    def call(script,*args):
        subprocess.run([sys.executable,'-B','-u',str(exp/script),*map(str,args)],cwd=exp,check=True)
    def parent():
        p=reference['main'] if a.reference_parent else roots['main']
        if not (p/'oos/COMPLETE.json').is_file() or not read(p/'STATUS.json').get('completed'):
            raise ValueError('First run main in this work directory, or explicitly use --reference-parent')
        return p
    def stage_main():
        call('alpha08_main_v1/run.py','--out',fresh('main'),'--training-source',reference['training_source'],'--workers',a.workers)
    def stage_standard():
        call('standard_nsga2_alpha08_v1/run.py','--parent',parent(),'--out',fresh('standard'))
    def stage_network():
        call('network_scale_p80_v1/entry.py','--parent',parent(),'--out',fresh('network'),'--workers',a.workers)
        call('network_standard_p80_v1/entry.py','--parent',roots['network'],'--out',fresh('network_standard'),'--workers',a.workers)
    def stage_cv():
        call('cv_sensitivity_s0_p80_v1/stage1.py','--parent',parent(),'--out',fresh('cv_stage1'))
        call('sensitivity_phase2_v1/phase2.py','--study','cv','--parent',parent(),'--cv-stage1',roots['cv_stage1'],
             '--out',fresh('cv'),'--workers',a.workers)
    def stage_confidence():
        p=parent()
        if a.reference_parent:
            audit=reference['confidence_audit']
        else:
            # Docker mounts the parent; the original audit requires a new child.
            audit=roots['confidence_audit']/'audit'
            if not (audit/'COMPLETE.json').exists():
                call('confidence_grid_stage1_v1/audit.py','--parent',p,'--standard',roots['standard'],'--out',audit)
        call('sensitivity_phase2_v1/phase2.py','--study','confidence','--parent',p,'--audit',audit,
             '--out',fresh('confidence'),'--workers',a.workers)
    def stage_report():
        destinations={}
        for k in ('main','standard','network','network_standard'):
            if (roots[k]/'STATUS.json').exists() and read(roots[k]/'STATUS.json').get('completed'):
                destinations[k]=roots[k]
            elif a.reference_parent:
                destinations[k]=reference[k]
            else:
                raise ValueError('Complete '+k+' before reporting, or explicitly use --reference-parent')
        sys.path.insert(0,str(exp/'release_20261130_v1'));import build
        build.ROOTS.update(main=destinations['main'].name,main_standard=destinations['standard'].name,
                          network=destinations['network'].name,network_standard=destinations['network_standard'].name)
        out=exp/'portable_reports'/'release'
        if out.exists() or out.with_suffix('.zip').exists():
            if a.resume and (out/'MANIFEST.csv').exists() and (out/'PROVENANCE.json').exists():
                with (out/'MANIFEST.csv').open(encoding='utf-8-sig',newline='') as f:
                    rows=list(csv.DictReader(f))
                for row in rows:
                    file=out/row.get('relative_path',row.get('path',''))
                    if not file.is_file() or build.digest(file)!=row['sha256']:
                        raise ValueError('Existing report file missing/changed: '+str(file))
                print('Verified existing report:',out);return
            raise ValueError('Report destination already exists; preserve it and choose a new work directory')
        out.mkdir(parents=True)
        build.Builder(out,diag).execute()
    steps={'main':stage_main,'standard':stage_standard,'network':stage_network,'cv':stage_cv,
           'confidence':stage_confidence,'report':stage_report}
    if a.command=='all':
        if a.reference_parent:raise ValueError('all retrains the P80 main model; omit --reference-parent')
        for name in ('main','standard','network','report','cv','confidence'):
            print('\n[COMPLETE-REPOSITORY] Starting',name,flush=True);steps[name]()
    else:steps[a.command]()


if __name__=='__main__':main()
