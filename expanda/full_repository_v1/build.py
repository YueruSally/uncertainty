#!/usr/bin/env python3
"""Collect the self-contained research repository on the source server. No experiments."""
import argparse
import ast
from collections import Counter, deque
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time
import zipfile

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
REPO = EXP.parent
DIAG = EXP / 'transformer_ppo_runs/diagnostics'
SEEDS = {
    'main': 'ccp_alpha08_single_full_v1',
    'standard': 'ccp_standard_nsga2_alpha08_v1',
    'network': 'ccp_alpha08_network_scale_s0_s7_s10_v1',
    'network_standard': 'ccp_standard_nsga2_network_scale_p80_v1',
    'training_source': 'ccp_icm_multiscale_shared_v1',
    'legacy_table5': 'ccp_shared_sl_ablations_b5000_v2',
    'legacy_table6': 'ccp_single_ppo_s9_s11_refresh_v1',
    'legacy_table7': 'ccp_network_transfer_single_b5000_v1',
    'cv_stage1': 'ccp_cv_s0_p80_stage1_v1',
    'cv_completed': 'ccp_cv_s0_p80_stage2_v1',
    'confidence_audit': 'confidence_grid_stage1_20261128T174143796945Z',
}
RESOURCE_DIRS = ('formal_icm_s0_v1', 'alpha08_main_v1', 'component_screen_b20_v1',
    'component_joint_b5000_v1', 'joint_icm_multiscale_v1', 'joint_icm_multiscale_terminal_v1',
    'ppo_joint_b5000_pilot_v2', 'single_ppo_s0_s8_b5000_v1', 'ppo_joint_b5000_screen27_v1',
    'ppo_joint_b5000_base_report_v1', 'hv_joint_b5000_union_v1', 'shared_sl_ablations_b5000_v2',
    'network_transfer_b5000_v1', 'network_scale_p80_v1', 'network_standard_p80_v1',
    'standard_nsga2_alpha08_v1', 'fixed_q90_s0_s11_v1', 'final_front_oos_hv_v1',
    'sensitivity_phase2_v1', 'cv_sensitivity_s0_p80_v1', 'confidence_grid_stage1_v1',
    'release_20261130_v1', 'full_repository_v1')
SHA = re.compile(r'^[0-9a-f]{64}$')
SOURCE_EXT = {'.py', '.sh', '.json', '.csv', '.xlsx', '.xls', '.npz', '.npy', '.pt', '.pth', '.pkl', '.pickle', '.joblib', '.yaml', '.yml', '.toml', '.md', '.txt'}
DIR_KEYS = {'folder', 'directory', 'input_folder', 'source', 'training_source', 'parent_root', 'model',
            'baseline_model', 'shared_bundle', 'independent_bundle', 'bundle', 'root', 'parent'}


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def write(p, x):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n')


def csv_write(p, rows, fields):
    with Path(p).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


def excluded(p):
    return any(x in ('__pycache__', '.git', '.cache', '.pytest_cache', '.ipynb_checkpoints', 'tests', 'logs')
               or '.incomplete-' in x or x.startswith('test_') for x in p.parts) or p.suffix in ('.pyc', '.log', '.lock')


def checkpoint_references(record):
    """A bundle has a hash map; its nested training reports have one hash each."""
    hashes = record.get('checkpoint_sha256')
    if isinstance(hashes, dict):
        pairs = hashes.items()
    elif isinstance(hashes, str):
        # I/C legacy bundles embed {checkpoint: path, checkpoint_sha256: hash}
        # in training_reports. Keep the referenced file as well as its hash.
        pairs = [(record.get('checkpoint'), hashes)]
    else:
        pairs = []
    return [(name, value) for name, value in pairs
            if isinstance(name, str) and name and '\x00' not in name
            and isinstance(value, str) and SHA.fullmatch(value)]


class Collector:
    def __init__(self, out):
        self.out = out; self.pending = deque(); self.rows = {}; self.parsed = set(); self.expected = {}
        self.issues = []; self.notes = []; self.directories = set(); self.bytes = 0; self.started = time.monotonic()
        self.last_status = self.started
        self.archival_references = {}

    def target(self, p):
        p = Path(os.path.abspath(p))
        if REPO == p or REPO in p.parents:
            return self.out / 'repository' / p.relative_to(REPO)
        return self.out / 'external' / p.relative_to('/')

    def eligible_external(self, p):
        # Never sweep credentials or the operating system into an experiment archive.
        p = Path(os.path.abspath(p))
        return p.parts[1:2] in (('home',), ('Users',)) and not any(
            x in ('.ssh', '.aws', '.config', '.codex', '.env', 'Library') for x in p.parts)

    def add(self, p, reason, expected=None, mandatory=True):
        p = Path(os.path.abspath(p)); key = str(p)
        if not self.eligible_external(p):
            if mandatory:
                self.issues.append(dict(path=key, reason='Required input outside allowed project/home data: ' + reason))
            return
        if expected:
            prior = self.expected.get(key)
            if prior and prior != expected:
                self.issues.append(dict(path=key, reason='Conflicting frozen hashes'))
            self.expected[key] = expected
        if not p.is_file():
            if mandatory:
                self.issues.append(dict(path=key, reason='Missing required file: ' + reason))
            return
        if key not in self.rows:
            self.rows[key] = dict(path=str(self.target(p).relative_to(self.out)), source=key, reason=reason)
            self.pending.append(p)

    def tree(self, folder, reason, mandatory=True):
        folder = Path(os.path.abspath(folder))
        if str(folder) in self.directories:
            return
        self.directories.add(str(folder))
        if not folder.is_dir():
            if mandatory: self.issues.append(dict(path=str(folder), reason='Missing required directory: ' + reason))
            return
        for base, dirs, names in os.walk(folder, followlinks=False):
            dirs[:] = [d for d in dirs if not excluded(Path(base)/d)]
            for n in names:
                p = Path(base)/n
                if not excluded(p) and (p.suffix in SOURCE_EXT or n in ('Dockerfile', 'requirements.txt')):
                    self.add(p, reason)

    def references(self, x, origin, key=''):
        if isinstance(x, dict):
            for k, v in x.items():
                if isinstance(k, str) and k.startswith('/') and isinstance(v, str) and SHA.fullmatch(v):
                    self.archival_references.setdefault(k, {})[v] = str(origin)
                    self.add(k, 'Historical reference in ' + str(origin), mandatory=False)
                self.references(v, origin, str(k))
            # Relative names are resolved at the bundle; absolute legacy paths
            # remain absolute. A nested training report contains a scalar hash.
            if origin.name == 'BUNDLE.json':
                for name, value in checkpoint_references(x):
                    p=origin.parent/name
                    self.archival_references.setdefault(str(p), {})[value] = str(origin)
                    self.add(p, 'Historical model checkpoint', mandatory=False)
        elif isinstance(x, list):
            for v in x: self.references(v, origin, key)
        elif isinstance(x, str) and x.startswith('/') and '\n' not in x and '\x00' not in x:
            p = Path(x)
            if not self.eligible_external(p): return
            if p.is_file() and p.suffix in SOURCE_EXT:
                self.add(p, 'Referenced by ' + str(origin), mandatory=False)
            elif p.is_dir() and key in DIR_KEYS:
                # Ignore broad working directories; only follow experiment/model/data subtrees.
                parts = p.parts
                below_diag = 'diagnostics' in parts and len(parts) > parts.index('diagnostics') + 1
                if below_diag or p.name in ('instances', 'assets', 'models', 'data'):
                    if not ('confidence_grid_shared_sl_phase2' in p.name):
                        self.tree(p, 'Referenced directory in ' + str(origin), mandatory=False)

    def drain(self):
        while self.pending:
            p = self.pending.popleft(); row = self.rows[str(p)]; target = self.target(p)
            target.parent.mkdir(parents=True, exist_ok=True)
            before = p.stat(); expected = self.expected.get(str(p))
            shutil.copyfile(p, target)
            value = sha(target)
            after = p.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or value != sha(p):
                self.issues.append(dict(path=str(p), reason='Source changed during collection'))
            if expected and expected != value:
                self.issues.append(dict(path=str(p), reason='Frozen hash differs from current source'))
            row.update(bytes=target.stat().st_size, sha256=value)
            self.bytes += row['bytes']
            if p.suffix == '.json' and str(p) not in self.parsed:
                self.parsed.add(str(p))
                try:
                    self.references(read(target), p)
                except (ValueError, UnicodeError) as exc:
                    self.issues.append(dict(path=str(p), reason='Invalid JSON: ' + str(exc)))
                except Exception as exc:
                    raise RuntimeError('Failed to inspect metadata '+str(p)+': '+str(exc)) from exc
            if time.monotonic() - self.last_status >= 10 or not self.pending:
                self.status('collecting')
        # A later metadata file may introduce a hash for an already copied input.
        for p, expected in self.expected.items():
            row = self.rows.get(p)
            if row and row.get('sha256') != expected:
                self.issues.append(dict(path=p, reason='Frozen hash mismatch found in dependency closure'))

    def status(self, stage):
        self.last_status = time.monotonic()
        done = sum('sha256' in r for r in self.rows.values())
        x = dict(stage=stage, completed=False, copied=done, queued=len(self.pending),
                 copied_GiB=round(self.bytes/1024**3, 3), issues=len(self.issues),
                 elapsed_seconds=round(time.monotonic()-self.started, 1), new_searches=0, training_updates=0)
        write(self.out/'BUILD_STATUS.json', x)
        print('[FULL-REPOSITORY]', json.dumps(x), flush=True)


def requirements(out):
    from packaging.requirements import Requirement
    todo = deque(['numpy', 'scipy', 'pandas', 'openpyxl', 'torch', 'matplotlib', 'networkx', 'joblib', 'scikit-learn', 'packaging', 'setuptools', 'wheel'])
    if md.packages_distributions().get('numba'): todo.append('numba')
    packages = {}
    while todo:
        name = todo.popleft(); dist = md.distribution(name); name = dist.metadata['Name']
        if name in packages: continue
        packages[name] = dist.version
        for s in dist.requires or []:
            r = Requirement(s)
            if r.marker is None or r.marker.evaluate({'extra': ''}): todo.append(r.name)
    (out/'requirements.lock.txt').write_text(''.join(f'{k}=={v}\n' for k,v in sorted(packages.items(), key=lambda t:t[0].lower())))
    shutil.copyfile(out/'requirements.lock.txt',out/'requirements.txt')
    write(out/'ENVIRONMENT.json', dict(python=platform.python_version(), system=platform.platform(), packages=packages))


def validate_sources(c):
    if platform.system() != 'Linux' or platform.python_version() != '3.10.9':
        raise ValueError('Collect in the original Linux/Python 3.10.9 environment; do not substitute another dependency lock')
    main = DIAG/SEEDS['main']; p = read(main/'PLAN.json')
    assert p['alpha'] == .8 and p['settings']['confidence'] == .8
    assert (p['settings']['population'], p['settings']['budget'], p['settings']['scenario_count']) == (250, 5000, 100)
    assert Counter(e['development_role'] for e in p['training_entries']) == {'training':54, 'validation':18}
    for n in ('main', 'standard', 'network', 'network_standard'):
        s = read(DIAG/SEEDS[n]/'STATUS.json')
        assert s.get('completed') is True, f'{n} has not completed'
    assert read(DIAG/SEEDS['cv_stage1']/'COMPLETE.json')['completed']
    assert read(DIAG/SEEDS['confidence_audit']/'COMPLETE.json')['completed']
    for e in p['training_entries']:
        c.add(main/'instances'/(e['instance_id']+'.json'), 'All 72 training/validation instances')
    selected=read(main/'ppo/SELECTION.json')
    for folder in (main/'shared_model',main/'independent_model',Path(selected['model'])):
        bundle=read(folder/'BUNDLE.json')
        assert bundle['settings']['confidence']==.8
        c.add(folder/'BUNDLE.json','Selected P80 model bundle')
        for name in bundle['checkpoints']:
            c.add(folder/name,'Required selected P80 model weights',bundle['checkpoint_sha256'][name])
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--release', type=Path, default=EXP/'release_20261130')
    a = ap.parse_args()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = (a.out or EXP/('full_repository_'+stamp)).resolve()
    if out.exists() or out.with_suffix('.zip').exists():
        raise SystemExit('Choose a new directory; existing files are never overwritten')
    if DIAG == out or DIAG in out.parents:
        raise SystemExit('Put the repository outside source diagnostics')
    out.mkdir(parents=True); c = Collector(out)
    try:
        original_commit = subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
        p = validate_sources(c)
        config = dict(source_commit=original_commit, repository_absolute=str(REPO), expanda_absolute=str(EXP),
            diagnostics_absolute=str(DIAG), source_roots={k:str(DIAG/v) for k,v in SEEDS.items()})
        write(out/'REPOSITORY.json', config)
        subprocess.run([sys.executable,'-B','-u',str(HERE/'source_check.py'),
                        '--config',str(out/'REPOSITORY.json'),'--out',str(out/'preflight_checks')],check=True)
        for source,value in read(out/'preflight_checks/CHECK.json')['files'].items():
            c.add(source, 'Required by active read-only workflow checks', value)
        # All tracked programs are accessible as normal source files, not an inner ZIP.
        names = subprocess.check_output(['git','ls-files','-z'],cwd=REPO).decode().split('\0')
        for name in names:
            f = REPO/name
            if name and not excluded(Path(name)) and f.suffix in ('.py','.sh'):
                c.add(f, 'Tracked source')
        for name in RESOURCE_DIRS:
            folder = EXP/name
            if not folder.exists(): raise ValueError('Required runtime directory missing: '+str(folder))
            c.tree(folder, 'Runtime code/configuration/assets')
        for key, name in SEEDS.items():
            if key == 'cv_completed':
                if not (DIAG/name/'COMPLETE.json').exists() or not read(DIAG/name/'COMPLETE.json').get('completed'):
                    c.notes.append('CV phase-two results not complete; its complete program is included.')
                    continue
            c.tree(DIAG/name, 'Complete baseline/training prerequisite')
        c.drain()
        if c.issues:
            csv_write(out/'MISSING_OR_CHANGED.csv', c.issues, ('path','reason'))
            raise ValueError(f'{len(c.issues)} missing/changed dependencies; ZIP not created')
        historical=[]
        for source, references in c.archival_references.items():
            actual=c.rows.get(source,{}).get('sha256')
            for expected, origin in references.items():
                if actual != expected:
                    historical.append(dict(source=source,metadata=origin,expected_sha256=expected,
                        packaged_sha256=actual or '',reason='Historical reference; not required by active workflow checks'))
        csv_write(out/'ARCHIVAL_REFERENCE_NOTES.csv',historical,
                  ('source','metadata','expected_sha256','packaged_sha256','reason'))
        release = a.release.resolve()
        if not (release/'PROVENANCE.json').exists():
            # Read-only report reconstruction if the earlier release has not been kept.
            release = out/'reference_release'
            subprocess.run([sys.executable,'-B','-u',str(EXP/'release_20261130_v1/build.py'),'--out',str(release)],check=True)
        for folder in ('main_alpha08','network'):
            src = release/'results'/folder
            if not src.is_dir(): raise ValueError('Verified release results missing: '+str(src))
            shutil.copytree(src,out/'results'/folder)
        shutil.copyfile(release/'PROVENANCE.json',out/'results/SOURCE_PROVENANCE.json')
        cv = DIAG/SEEDS['cv_completed']
        if (cv/'COMPLETE.json').exists() and read(cv/'COMPLETE.json').get('completed'):
            for candidate in sorted(cv.glob('reports_*')):
                if candidate.is_dir():
                    destination = out/'results/cv'/candidate.name
                    for f in candidate.iterdir():
                        if f.is_file() and f.suffix in ('.csv', '.json', '.txt'):
                            destination.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(f, destination/f.name)
        requirements(out)
        config.update(
            evaluation_sizes=[100,1000,5000], alpha=[.8]*3, wtl_absolute_tolerance=.01,
            experiment_scope=['main_SL_independent_SL_PPO_and_components','standard_NSGA-II',
                              'network_S0_S7_S10','CV_S0','confidence_27_combinations'],
            confidence_grid_results_complete=False, notes=c.notes,
            archival_reference_notes=len(historical), active_dependency_preflight='preflight_checks/CHECK.json')
        write(out/'REPOSITORY.json',config)
        for name in ('run.py','container_entry.py','verify.py','source_check.py','README.md'):
            shutil.copyfile(HERE/name,out/name)
        # The original source contents and absolute paths remain intact in Linux.
        docker = ('FROM --platform=linux/amd64 python:3.10.9-slim-bullseye\n'
            'RUN apt-get update && apt-get install -y --no-install-recommends git libgomp1 && rm -rf /var/lib/apt/lists/*\n'
            'WORKDIR /package\nCOPY requirements.lock.txt /package/requirements.lock.txt\n'
            'RUN python -m pip install --no-cache-dir -r requirements.lock.txt && python -m pip check\n'
            'COPY repository/ '+str(REPO)+'/\nCOPY external/ /\n'
            'COPY REPOSITORY.json MANIFEST.csv container_entry.py verify.py source_check.py /package/\n'
            'ENV PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg\n'
            'ENTRYPOINT ["python", "-B", "-u", "/package/container_entry.py"]\n')
        (out/'external').mkdir(exist_ok=True)
        (out/'external/.package-directory').write_text('Directory placeholder for Docker COPY; no external server access is needed.\n')
        (out/'Dockerfile').write_text(docker)
        (out/'.dockerignore').write_text('work/\n*.zip\nreference_release/\n')
        (out/'.gitignore').write_text('work/\n*.zip\nrepository/expanda/transformer_ppo_runs/\nexternal/\nreference_release/\n')
        # A fresh Git snapshot for the source tree, not a misleading claim of full historical Git history.
        snapshot = out/'repository'
        subprocess.run(['git','init','-q'],cwd=snapshot,check=True)
        tracked_sources = [str(Path(r['path']).relative_to('repository')) for r in c.rows.values()
                           if r['path'].startswith('repository/') and Path(r['path']).suffix in ('.py','.sh')]
        subprocess.run(['git','-c','core.autocrlf=false','add','--pathspec-from-file=-','--pathspec-file-nul'],
                       cwd=snapshot,input=('\0'.join(tracked_sources)+'\0').encode(),check=True)
        subprocess.run(['git','-c','user.name=Research release','-c','user.email=release@localhost',
                        'commit','-q','-m','Portable source snapshot from '+original_commit],cwd=snapshot,check=True)
        config['snapshot_commit'] = subprocess.check_output(['git','rev-parse','HEAD'],cwd=snapshot,text=True).strip()
        write(out/'REPOSITORY.json',config)
        for f in snapshot.rglob('*.py'):
            ast.parse(f.read_text(encoding='utf-8-sig'),filename=str(f))
        csv_write(out/'SOURCE_FILES.csv', sorted(c.rows.values(),key=lambda x:x['path']), ('path','source','reason','bytes','sha256'))
        files = sorted(f for f in out.rglob('*') if f.is_file() and f.relative_to(out).as_posix() not in ('MANIFEST.csv','BUILD_STATUS.json','COMPLETE.json')
                       and 'reference_release' not in f.relative_to(out).parts
                       and not f.relative_to(out).as_posix().startswith('reference_release.zip'))
        (out/'FILE_LIST.txt').write_text('\n'.join(sorted([str(f.relative_to(out)) for f in files]+['MANIFEST.csv','FILE_LIST.txt']))+'\n')
        files=sorted(files+[out/'FILE_LIST.txt'])
        rows = [dict(path=str(f.relative_to(out)),bytes=f.stat().st_size,sha256=sha(f)) for f in files]
        csv_write(out/'MANIFEST.csv',rows,('path','bytes','sha256'))
        subprocess.run([sys.executable,'-B',str(out/'verify.py'),'--package',str(out)],check=True)
        # Required files and their pinned hashes must still match at the end.
        for source, row in c.rows.items():
            if sha(source) != row['sha256']: raise ValueError('Source changed before archive completion: '+source)
        c.status('zipping')
        archive = out.with_suffix('.zip')
        with zipfile.ZipFile(archive.with_suffix('.zip.building'),'x',zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
            for f in files + [out/'MANIFEST.csv']:
                z.write(f,str(Path(out.name)/f.relative_to(out)))
        with zipfile.ZipFile(archive.with_suffix('.zip.building')) as z:
            if z.testzip() is not None: raise ValueError('ZIP CRC failure')
        archive.with_suffix('.zip.building').rename(archive)
        result = dict(completed=True,zip=str(archive),bytes=archive.stat().st_size,sha256=sha(archive),files=len(files)+1,
            active_dependency_closure_checked=True,container_execution_checked=False,
            validation='Source hashes, required metadata/data closure, Python syntax, archive integrity; no new experiment',
            new_searches=0,new_training=0,new_objective_evaluations=0,
            source_commit=original_commit,snapshot_commit=config['snapshot_commit'])
        write(out/'COMPLETE.json',result);write(out/'BUILD_STATUS.json',dict(result,stage='complete'))
        archive.with_suffix('.zip.sha256').write_text(result['sha256']+'  '+archive.name+'\n')
        print('[FULL-REPOSITORY] COMPLETE\n'+json.dumps(result,ensure_ascii=False,indent=2),flush=True)
    except BaseException as exc:
        write(out/'BUILD_FAILED.json',dict(completed=False,error=f'{type(exc).__name__}: {exc}',zip_complete=False))
        print('[FULL-REPOSITORY] STOP; originals unchanged:',exc,flush=True)
        raise


if __name__ == '__main__': main()
