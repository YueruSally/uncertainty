#!/usr/bin/env python3
"""Reclassify saved final-front comparisons; no search, HV, or CI recalculation.

Default scope: completed P80/P90 union reports (both baselines, every method,
configuration and scenario group), plus P80 Table 7 from its main report.
Only W/T/L changes: raw HV tolerance .01 = reported HV tolerance .01/1.331.
Every invocation creates a separate timestamped directory; sources stay frozen.
"""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess

RAW_TOL = .01
DIVISOR = 1.331
TOL = RAW_TOL / DIVISOR
OLD_TOL = 1e-12 / DIVISOR
SHARED = 'ICM_SHARED_SUPERVISED'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def csv_read(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def csv_write(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)


def classify(delta, tolerance=TOL):
    return 'W' if delta > tolerance else 'L' if delta < -tolerance else 'T'


def network(r):
    return r.get('network') or 'expanded'


def reference_network(r):
    return r.get('reference_network') or network(r)


def key(r):
    return (r['table'], network(r), r['method'], reference_network(r),
            r['reference_method'], r['scenario_group'])


def is_self(r):
    return r['method'] == r['reference_method'] and network(r) == reference_network(r)


def previous_counts(row):
    if is_self(row):
        return '—'
    if 'WTL_original' in row:
        return row['WTL_original']
    return '/'.join(row[c] for c in 'WTL')


def strip_classifications(row):
    return {k: v for k, v in row.items()
            if k not in ('W', 'T', 'L', 'wtl', 'WTL')
            and not k.startswith(('wtl_', 'WTL_'))}


def convert(alpha, pairs, summaries, provenance):
    """Validate old classifications and change only classification columns."""
    groups = defaultdict(list)
    updated_pairs = []
    identities = set()
    for row in pairs:
        own, ref, delta = (float(row[k]) for k in ('hv', 'reference_hv', 'hv_difference'))
        require(all(math.isfinite(x) for x in (own, ref, delta)), 'Non-finite paired HV')
        require(math.isclose(own-ref, delta, rel_tol=1e-12, abs_tol=1e-14), 'Paired HV difference differs')
        identity = key(row) + (row['instance'], row['seed'])
        require(identity not in identities, 'Duplicate paired record: '+str(identity))
        identities.add(identity)
        old = classify(delta, OLD_TOL)
        require(row.get('wtl_original', row.get('wtl')) == old, 'Old per-run W/T/L does not reproduce')
        new = classify(delta)
        if 'wtl_raw_0.01' in row:
            require(row['wtl_raw_0.01'] == new, 'Existing raw .01 classification differs')
        updated = dict(strip_classifications(row), alpha=alpha, source_report=provenance,
                       wtl_previous=old, wtl=new, raw_hv_tolerance=RAW_TOL,
                       reported_hv_tolerance=TOL)
        updated_pairs.append(updated)
        groups[key(row)].append(updated)
    result = []
    seen = set()
    for row in summaries:
        cfg = row.get('configuration') or 'ALL'
        sk = key(row) + (cfg,)
        require(sk not in seen, 'Duplicate summary: '+str(sk))
        seen.add(sk)
        part = groups[key(row)]
        if cfg != 'ALL':
            part = [p for p in part if p['configuration'] == cfg]
        require(len(part) == int(row['runs']) and part, 'Missing pairs for '+str(sk))
        old = Counter(p['wtl_previous'] for p in part)
        expected = '—' if is_self(row) else '/'.join(str(old[c]) for c in 'WTL')
        require(previous_counts(row) == expected, 'Old summary W/T/L does not reproduce: '+str(sk))
        counts = Counter(p['wtl'] for p in part)
        require(sum(counts.values()) == len(part), 'W/T/L count mismatch')
        if not is_self(row):
            require(counts['W'] <= old['W'] and counts['L'] <= old['L'] and counts['T'] >= old['T'],
                    'Larger tolerance must not increase wins or losses')
        updated = dict(strip_classifications(row), alpha=alpha, configuration=cfg,
                       source_report=provenance, WTL_previous=expected,
                       WTL='—' if is_self(row) else '/'.join(str(counts[c]) for c in 'WTL'),
                       raw_hv_tolerance=RAW_TOL, reported_hv_tolerance=TOL)
        updated.update({c: '' if is_self(row) else counts[c] for c in 'WTL'})
        for field, value in strip_classifications(row).items():
            require(updated[field] == value or field in ('alpha',), 'Non-W/T/L metric changed: '+field)
        if 'WTL_raw_0.01' in row:
            require(updated['WTL'] == row['WTL_raw_0.01'], 'Existing raw .01 summary differs')
        result.append(updated)
    require({key(r) for r in result if r['configuration'] == 'ALL'} == set(groups),
            'Missing ALL summary groups')
    return updated_pairs, result


def load_source(location, alpha, tables, retained):
    location = Path(location)
    meta = read(location)
    folder = Path(meta['directory'])
    names = ['REPORT.json', 'ALL_SCENARIO_SUMMARY.csv', 'INSTANCE_BOUNDS.json']
    pair_name = 'PER_PAIR_HV.csv' if (folder/'PER_PAIR_HV.csv').exists() else 'PER_RUN_HV.csv'
    names.append(pair_name)
    direct = (folder/'DIRECT_COMPARISONS.csv').exists()
    if direct:
        names += ['DIRECT_COMPARISONS.csv', 'DIRECT_COMPARISONS_PER_PAIR.csv']
    retained[str(location)] = digest(location)
    for name in names:
        path = folder/name
        require(str(path) in meta['files'], 'Report file absent from frozen manifest: '+str(path))
        expected = meta['files'][str(path)]
        require(digest(path) == expected, 'Report hash mismatch: '+str(path))
        retained[str(path)] = expected
    report = read(folder/'REPORT.json')
    require(report.get('completed') is True and report.get('alpha') == alpha, 'Incomplete or wrong-alpha report')
    require(report.get('hv_divisor') == DIVISOR, 'Unexpected HV units')
    wanted = lambda rows: [r for r in rows if r['table'] in tables]
    pairs = wanted(csv_read(folder/pair_name))
    summaries = wanted(csv_read(folder/'ALL_SCENARIO_SUMMARY.csv'))
    require({r['table'] for r in summaries} == set(tables), 'Missing requested table')
    fresh = {'fresh_100', 'fresh_1000', 'fresh_5000'}
    for table in tables:
        part = [r for r in summaries if r['table'] == table and r['configuration'] == 'ALL']
        require(fresh <= {r['scenario_group'] for r in part}, 'Missing reevaluation size')
        for r in part:
            require(int(r['runs']) == {'Table5':54, 'Table6':27, 'Table7':9}[table], 'Unexpected panel size')
        methods = {r['method'] for r in part}
        expected = {'Table5':14, 'Table6':4, 'Table7':2}[table]
        require(len(methods) == expected, 'Unexpected method count in '+table)
        refs = {r['reference_method'] for r in part}
        require(refs == ({'BASE', SHARED} if table == 'Table7' else {'BASE', 'NSGA2_STANDARD'}), 'Unexpected references')
    out_pairs, out_summaries = convert(alpha, pairs, summaries, str(folder))
    out_direct_pairs, out_direct = [], []
    if direct:
        dp = wanted(csv_read(folder/'DIRECT_COMPARISONS_PER_PAIR.csv'))
        ds = wanted(csv_read(folder/'DIRECT_COMPARISONS.csv'))
        if dp:
            out_direct_pairs, out_direct = convert(alpha, dp, ds, str(folder))
    return out_pairs, out_summaries, out_direct_pairs, out_direct


def display(rows):
    def fmt(x, digits=2):
        return '—' if x in (None, '') else f'{float(x):.{digits}f}'
    lines = ['所有胜/平/负采用原始HV差0.01；报告HV差容差=0.01/1.331。',
             '100/1000/5000为独立复评场景数；HV、提升、区间和时间均复制原报告。',
             '旧W/T/L保留供核对；新平局表示差异未超过该容差，不代表两个结果完全相等。']
    groupings = sorted({(r['alpha'], r['table'], network(r), r['reference_method']) for r in rows})
    for alpha, table, net, ref in groupings:
        lines += ['', f'alpha={alpha} | {table} | {net} | Reference: {ref}',
                  '方法 | 场景数 | 平均HV | 提升% | 95%区间 | 搜索时间(s) | 旧胜/平/负 | 新胜/平/负']
        for r in rows:
            if (r['alpha'], r['table'], network(r), r['reference_method']) != (alpha, table, net, ref):
                continue
            if r['configuration'] != 'ALL' or not r['scenario_group'].startswith('fresh_'):
                continue
            ci = '—' if r.get('ci95_low') in (None, '') else f'[{fmt(r["ci95_low"])}, {fmt(r["ci95_high"])}]'
            runtime = r.get('runtime_mean_s', r.get('original_runtime_mean_s'))
            sd = r.get('runtime_sd_s', r.get('original_runtime_sd_s'))
            lines.append(' | '.join([r.get('method_label', r['method']), r['evaluation_scenarios'],
                fmt(r['mean_hv'], 6), fmt(r.get('mean_relative_percent', r.get('mean_paired_relative_percent'))),
                ci, f'{fmt(runtime)} ± {fmt(sd)}', r['WTL_previous'], r['WTL']]))
    return '\n'.join(lines)+'\n'


def main(args):
    diag = args.diag.resolve()
    retained, sources = {}, []
    for alpha in args.alphas:
        suffix = '08' if alpha == .8 else '09'
        root = diag/f'ccp_standard_nsga2_alpha{suffix}_v1'
        status_path = root/'STATUS.json'
        require(read(status_path).get('completed') is True, 'Union report unfinished: '+str(root))
        retained[str(status_path)] = digest(status_path)
        sources.append((root/'RESULT_LOCATION.json', alpha, ['Table5', 'Table6'] if alpha == .8 else ['Table5', 'Table6', 'Table7']))
        if alpha == .8:
            parent = diag/'ccp_alpha08_single_full_v1'
            require(read(parent/'STATUS.json').get('completed') is True, 'P80 main run unfinished')
            retained[str(parent/'STATUS.json')] = digest(parent/'STATUS.json')
            sources.append((parent/'oos/RESULT_LOCATION.json', alpha, ['Table7']))
    pairs, summaries, direct_pairs, direct = [], [], [], []
    for location, alpha, tables in sources:
        print(f'[WTL] Checking alpha={alpha}: {", ".join(tables)}', flush=True)
        pp, ss, dp, ds = load_source(location, alpha, tables, retained)
        pairs.extend(pp); summaries.extend(ss); direct_pairs.extend(dp); direct.extend(ds)
    for path, expected in retained.items():
        require(digest(path) == expected, 'Source changed while reading: '+path)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    dest = diag/('final_oos_wtl_raw001_'+stamp)
    dest.mkdir(exist_ok=False)
    csv_write(dest/'ALL_SCENARIO_SUMMARY.csv', summaries)
    csv_write(dest/'PER_PAIR_HV.csv', pairs)
    for n in (100, 1000, 5000):
        csv_write(dest/f'RESULTS_{n}.csv', [r for r in summaries if r['scenario_group'] == f'fresh_{n}'])
    csv_write(dest/'WTL_OLD_NEW.csv', [{k:r[k] for k in ('alpha','table','configuration','method',
        'reference_method','scenario_group','runs','WTL_previous','WTL','W','T','L')} |
        dict(network=network(r), reference_network=reference_network(r)) for r in summaries])
    if direct:
        csv_write(dest/'DIRECT_COMPARISONS.csv', direct)
        csv_write(dest/'DIRECT_COMPARISONS_PER_PAIR.csv', direct_pairs)
    output = display(summaries)
    (dest/'REPORT.txt').write_text(output, encoding='utf-8')
    try:
        commit = subprocess.check_output(['git','rev-parse','HEAD'], cwd=Path(__file__).parent, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    manifest = dict(completed=True, protocol='final-oos-wtl-raw001-v1', alphas=args.alphas,
        raw_hv_tolerance=RAW_TOL, reported_hv_tolerance=TOL, hv_divisor=DIVISOR,
        definition='W: delta>tol; T: abs(delta)<=tol; L: delta<-tol; raw HV units, not relative percent',
        source_files=retained, commit=commit, script_sha256=digest(__file__),
        new_searches=0, new_evaluations=0, hv_recalculations=0, bootstrap_resamples=0,
        unchanged='All non-classification summary metrics are preserved exactly from their source CSV',
        sources_modified=False, files={str(p):digest(p) for p in dest.iterdir() if p.is_file()})
    (dest/'REPORT.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(output)
    print('[WTL] COMPLETE', dest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diag', type=Path, default=Path(__file__).resolve().parent/'transformer_ppo_runs/diagnostics')
    parser.add_argument('--alphas', type=float, nargs='+', choices=(.8,.9), default=[.8,.9])
    main(parser.parse_args())
