#!/usr/bin/env python3
"""Read-only active dependency checks. New plans are written only under --out."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--part', choices=('main', 'cv', 'confidence', 'report'))
    a = ap.parse_args()
    cfg = read(a.config); exp = Path(cfg['expanda_absolute'])
    roots = {k: Path(v) for k,v in cfg['source_roots'].items()}
    out = a.out.resolve()
    if out.exists():
        raise ValueError('Dependency check output already exists: '+str(out))
    if any(out == root or root in out.parents for root in roots.values()):
        raise ValueError('Dependency check cannot write inside a source experiment')
    out.mkdir(parents=True)
    if not a.part:
        files = {}
        for part in ('main', 'cv', 'confidence', 'report'):
            subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '--config', str(a.config),
                            '--out', str(out/part), '--part', part], check=True)
            for path, value in read(out/part/'CHECK.json')['files'].items():
                if path in files and files[path] != value:
                    raise ValueError('Active dependency changed between checks: '+path)
                files[path] = value
        result = dict(completed=True, files=files, new_searches=0, training_updates=0,
                      new_objective_evaluations=0, checks=['main', 'cv', 'confidence', 'report'])
    else:
        if a.part == 'main':
            sys.path.insert(0, str(exp/'alpha08_main_v1'))
            import stages08
            folder = out/'preflight'; folder.mkdir()
            plan = stages08.prepare(folder, roots['training_source'])
            files = {**plan['source_files'], **plan['code_files']}
        elif a.part in ('cv', 'confidence'):
            sys.path.insert(0, str(exp/'sensitivity_phase2_v1'))
            import preparation
            folder = out/'preflight'; folder.mkdir()
            plan = preparation.prepare(folder, a.part, roots['main'],
                        roots['cv_stage1'] if a.part == 'cv' else None,
                        roots['confidence_audit'] if a.part == 'confidence' else None)
            files = plan['files']
        else:
            sys.path.insert(0, str(exp/'release_20261130_v1'))
            import build
            build.ROOTS.update(main=roots['main'].name, main_standard=roots['standard'].name,
                              network=roots['network'].name, network_standard=roots['network_standard'].name)
            builder = build.Builder(out, Path(cfg['diagnostics_absolute']))
            builder.preflight()
            files = builder.sources
        result = dict(completed=True, files=files, part=a.part,
                      new_searches=0, training_updates=0, new_objective_evaluations=0)
    (out/'CHECK.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print('[SOURCE-CHECK] PASS', a.part or 'all active workflows', len(result['files']), 'files', flush=True)


if __name__ == '__main__':
    main()
