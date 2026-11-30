#!/usr/bin/env python3
"""User-authorized CV search and confidence-specific shared-SL retraining."""
import os,sys
sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from phase2_common import *
from preparation import prepare,unit_plan,task
import argparse,fcntl

def index_sources(tasks):
    return [dict(instance=t['instance'],configuration=t['entry']['configuration'],method=t['arm'],seed=t['seed'],
        front_path=str(Path(t['folder'])/'final_feasible_nondominated.json'),run_path=str(Path(t['folder'])/'RUN_COMPLETE.json'),
        config_path=str(Path(t['folder'])/'configuration.json')) for t in tasks]

def run_study(root,p,workers):
    study=p['study'];indexes=[]
    for number,v in enumerate(p['variants']):
        tag=v['tag'];u,q=unit_plan(root,p,v);baseline=tag in ('baseline','a80_80_80')
        state=dict(study=study,variant=tag,variant_index=number+1,variants_total=len(p['variants']),
            completed_variants=len(indexes),confidence_vector=v['confidence_vector'],current_variant_dir=str(u))
        write(root/'CURRENT_VARIANT.json',state);status(root,tag+'/preparation',**state)
        model=Path(p['baseline_model'])
        if study=='confidence' and not baseline:
            collects=[task(u,'collection',e,e['algorithm_seed'],a,u/'collection'/e['instance_id']/a)
                for e in q['training_entries'] for a in ('COLLECT_I','COLLECT_CM')]
            schedule(root,collects,workers,tag+'/collection_144')
            model=u/'shared_model';fit=dict(root=str(u),kind='fit',folder=str(model))
            schedule(root,[fit],1,tag+'/shared_SL_training_30_epochs')
        if baseline:sources=p['sources']
        else:
            b=read(model/'BUNDLE.json');require({c:{k:b['selected']['gates'][c][k] for k in ('lambda','threshold_scaled','disabled')} for c in 'ICM'}==p['fixed_gates'],'Final gates changed')
            arms=['BASE',SL] if study=='cv' else [SL]
            tasks=[task(u,'search',e,s,a,u/'runs'/e['instance_id']/f'seed_{s}'/a,
                table='Table5',model=str(model) if a==SL else None,bundle_sha256=digest(model/'BUNDLE.json') if a==SL else None,
                normalization=b['normalization']) for e in p['entries'] for s in SEEDS for a in arms]
            freeze(u/'SEARCH_TASKS.json',{'tasks':tasks});schedule(root,tasks,workers,tag+'/formal_searches')
            sources=index_sources(tasks)
        freeze(u/'SOURCE_FRONTS.json',{'sources':sources,'reused_baseline':baseline})
        evals=[]
        for e in p['entries']:
            name=e['instance_id'];source=[s for s in sources if s['instance']==name]
            stem=p['scenario_sources'][name][tag if study=='cv' else 'all_combinations']
            cache=root/'raw_samples'/name if study=='confidence' else u/'plan_metrics'/name
            evals.append(dict(root=str(u),kind='evaluate',folder=str(u/'evaluation'/name),instance=name,entry=e,
                confidence_vector=v['confidence_vector'],sources=source,scenario_stem=stem,save_raw=study=='confidence',
                cache=str(cache),workbook=str(e.get('workbook',EXP/'formal_icm_s0_v1/assets/data/data_expanded.xlsx'))))
        # No same-instance jobs overlap: per-combination barrier protects shared exact-decision caches.
        freeze(u/'EVALUATION_TASKS.json',{'tasks':evals});schedule(root,evals,workers,tag+'/final_front_5000_reevaluation')
        idx=dict(tag=tag,confidence_vector=v['confidence_vector'],baseline=baseline,model=str(model),
            evaluations=[str(Path(t['folder'])/'EVALUATION.json') for t in evals],sources=sources)
        freeze(u/'VARIANT_COMPLETE.json',idx);indexes.append(idx)
        update_estimate(root,p,indexes,workers)
        if study=='cv':
            from reporting import cv_report
            cv_report(root,p,indexes,partial=True)
        else:
            from reporting import confidence_report
            confidence_report(root,p,indexes,partial=True)
        status(root,tag+'/complete',**dict(state,completed_variants=len(indexes)))
    verify(p['files']);status(root,'reporting',completed_variants=len(indexes),variants_total=len(indexes))
    from reporting import cv_report,confidence_report
    reports=(cv_report if study=='cv' else confidence_report)(root,p,indexes,partial=False)
    verify(p['files'])
    freeze(root/'COMPLETE.json',dict(completed=True,study=study,commit=p['commit'],plan_sha256=p['sha256'],
        variants=len(indexes),reports=str(reports),new_formal_searches=p['new_formal_searches'],
        baseline_reused=p['baseline_searches_reused'],new_shared_training_runs=p['new_shared_training_runs'],
        finished_utc=stamp(),report_files={str(f):digest(f) for f in reports.rglob('*') if f.is_file()}))
    status(root,'complete',completed=True,reports=str(reports))

def update_estimate(root,p,indexes,workers):
    completed_new=[v for v in indexes if not v['baseline']];observed=[]
    for v in completed_new:
        u=root/'variants'/v['tag']
        parallel=sum(read(f)['worker_seconds'] for pattern in ('collection/*/*/TASK_COMPLETE.json','runs/*/*/*/TASK_COMPLETE.json','evaluation/*/TASK_COMPLETE.json') for f in u.glob(pattern))/workers
        fit=read(u/'shared_model/TASK_COMPLETE.json')['worker_seconds'] if p['study']=='confidence' else 0.
        observed.append(parallel+fit)
    total=26 if p['study']=='confidence' else 8
    write(root/'ESTIMATE.json',dict(completed_new_variants=len(completed_new),new_variants_total=total,
        remaining_new_variants=total-len(completed_new),
        estimated_remaining_variant_hours=(sum(observed)/len(observed))*(total-len(completed_new))/3600 if observed else None,
        qualification='Extrapolated from completed new variants, accounting for worker count; excludes final robust-efficiency calculation, reporting, failed attempts and load changes',updated_utc=stamp()))

def validate_output(root,study,parent,stage1=None,audit=None):
    identity=dict(protocol='sensitivity-phase2-v1',study=study,parent=str(parent))
    for source in (parent,stage1,audit):
        if source is not None:
            require(root!=source and source not in root.parents and root not in source.parents,
                'Output must be separate from every source directory: '+str(source))
    if root.exists() and any(x.name!='.lock' for x in root.iterdir()):
        marker=root/'STUDY_IDENTITY.json'
        require(marker.exists() and read(marker)==identity,'Refusing to write into an unrelated existing directory')
    return identity

def main(a):
    root=a.out.resolve();parent=a.parent.resolve()
    stage1=a.cv_stage1.resolve() if a.cv_stage1 else None;audit=a.audit.resolve() if a.audit else None
    identity=validate_output(root,a.study,parent,stage1,audit)
    root.mkdir(parents=True,exist_ok=True)
    with (root/'.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError('This output already has a running driver')
        freeze(root/'STUDY_IDENTITY.json',identity)
        try:
            p=prepare(root,a.study,parent,stage1,audit)
            if (root/'COMPLETE.json').exists():print('Already complete:',root);return
            if a.prepare_only:status(root,'preflight_complete',study=a.study,new_formal_searches=p['new_formal_searches']);return
            run_study(root,p,a.workers)
        except Exception as exc:
            status(root,'stopped',error=f'{type(exc).__name__}: {exc}');raise

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--study',choices=('cv','confidence'),required=True)
    ap.add_argument('--parent',type=Path,default=DIAG/'ccp_alpha08_single_full_v1')
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--cv-stage1',type=Path)
    ap.add_argument('--audit',type=Path);ap.add_argument('--workers',type=int,choices=(1,2),default=1)
    ap.add_argument('--prepare-only',action='store_true');main(ap.parse_args())
