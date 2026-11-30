#!/usr/bin/env python3
"""Verify every packaged byte and the frozen-data closure; never run an experiment."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--package',type=Path,default=Path(__file__).resolve().parent)
    ap.add_argument('--container',action='store_true')
    a=ap.parse_args();root=a.package.resolve();cfg=json.loads((root/'REPOSITORY.json').read_text())
    rows=list(csv.DictReader((root/'MANIFEST.csv').open(encoding='utf-8-sig')))
    bad=[];checked=0
    for row in rows:
        rel=Path(row['path'])
        if rel.is_absolute() or '..' in rel.parts:raise ValueError('Invalid manifest path')
        if a.container:
            if rel.parts[0]=='repository':p=Path(cfg['repository_absolute']).joinpath(*rel.parts[1:])
            elif rel.parts[0]=='external':p=Path('/').joinpath(*rel.parts[1:])
            else:continue
        else:p=root/rel
        if not p.is_file() or p.stat().st_size!=int(row['bytes']) or sha(p)!=row['sha256']:
            bad.append(str(p))
        checked+=1
    if bad:raise ValueError('Missing/changed package files: '+repr(bad[:30]))
    print('PASS',checked,'packaged file hashes; no search/training/evaluation')


if __name__=='__main__':main()
