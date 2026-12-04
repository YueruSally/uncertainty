"""Summarise matched existing searches; no hypothesis tests or fitted data."""
import csv
import statistics as st
from pathlib import Path

CONFIGS = [('S2', 10), ('S0', 20), ('S7', 30)]
METHODS = ('EV', 'CCP', 'WORST')
OBJECTIVES = ('cost', 'emission', 'makespan')
TOL = 0.01


def csv_write(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError('Empty table: ' + str(path))
    with Path(path).open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def average(rows, field):
    instances = sorted({r['instance'] for r in rows})
    return st.mean(st.mean(r[field] for r in rows if r['instance'] == i) for i in instances)


def make_hv_report(root, rows):
    """Requested four outputs; distinguish strict exceedances from tolerance wins."""
    # Reuse the existing complete-panel checks; no statistical test is performed.
    summary, all_pairs = summarise(rows)
    per_run = [dict(configuration=r['configuration'], instance=r['instance'], seed=r['seed'],
                    method=r['method'], evaluation_scenarios=1000, hv=r['HV_P80'],
                    final_plans=r['final_plans'], source_front=r['source_front'],
                    scenario_source=r['scenario_source'], scenario_digest=r['scenario_digest'],
                    bounds_source=r['bounds_source']) for r in rows]
    pairs = [dict(r, strictly_exceeds_EV=r['absolute_difference'] > 0)
             for r in all_pairs if r['statistic'] == 'P80' and r['method'] != 'EV']
    output = []
    for s in summary:
        pp = [p for p in pairs if p['configuration'] == s['configuration'] and p['method'] == s['method']]
        reference = s['method'] == 'EV'
        output.append(dict(configuration=s['configuration'], batches=s['batches'], method=s['method'],
            runs=6, mean_HV=s['HV_P80'], paired_delta_HV_percent='' if reference else s['delta_P80_percent'],
            strict_exceedances_EV='' if reference else sum(p['strictly_exceeds_EV'] for p in pp),
            wins_tolerance_0p01='' if reference else s['wins_P80'],
            ties_tolerance_0p01='' if reference else s['ties_P80'],
            losses_tolerance_0p01='' if reference else s['losses_P80']))
    csv_write(root / 'PER_RUN_HV.csv', per_run)
    csv_write(root / 'PAIRED_HV.csv', pairs)
    csv_write(root / 'SUMMARY.csv', output)
    lines = ['Configuration | Formulation | Mean HV | Paired Delta HV % | Strictly above EV /6 | Wins at tolerance 0.01 /6']
    for r in output:
        ref = r['method'] == 'EV'
        d = '—' if ref else f"{r['paired_delta_HV_percent']:+.2f}"
        strict = '—' if ref else f"{r['strict_exceedances_EV']}/6"
        win = '—' if ref else f"{r['wins_tolerance_0p01']}/6"
        lines.append(f"{r['configuration']} | {r['method']} | {r['mean_HV']:.4f} | {d} | {strict} | {win}")
    lines.extend(['', '80th percentiles: the 800th smallest of the same saved 1,000 scenario outcomes, separately by objective.',
                  'Existing per-instance EV/CCP bounds; reference (1.1,1.1,1.1); HV divided by 1.331.',
                  'Paired delta: 100*(HV_method/HV_EV-1), averaged over seeds, then development instances.',
                  'Strict exceedance: HV_method > HV_EV. Tolerance win: HV_method-HV_EV > 0.01.',
                  'No optimisation, training, new scenarios or changes to old results.'])
    (root / 'REPORT.txt').write_text('\n'.join(lines) + '\n')


def summarise(rows):
    keys = [(r['configuration'], r['instance'], int(r['seed']), r['method']) for r in rows]
    if len(keys) != 54 or len(set(keys)) != 54:
        raise ValueError('Expected 54 unique runs: 3 methods x 6 instances x 3 seeds')
    summary, pairs = [], []
    for cfg, batches in CONFIGS:
        panel = [r for r in rows if r['configuration'] == cfg]
        for method in METHODS:
            selected = [r for r in panel if r['method'] == method]
            seeds = {i: {int(r['seed']) for r in selected if r['instance'] == i}
                     for i in {r['instance'] for r in selected}}
            if len(selected) != 6 or len(seeds) != 2 or any(v != {993001, 993002, 993003} for v in seeds.values()):
                raise ValueError('Missing paired panel: ' + cfg + '/' + method)
            times = [r['search_seconds'] for r in selected]
            s = dict(configuration=cfg, batches=batches, method=method, runs=6,
                     HV_P80=average(selected, 'HV_P80'), HV_mean=average(selected, 'HV_mean'),
                     search_seconds_mean=st.mean(times), search_seconds_sd=st.stdev(times))
            for statistic in ('P80', 'mean'):
                field = 'HV_' + statistic
                pp = []
                for r in selected:
                    ev = next(x for x in panel if x['method'] == 'EV' and
                              x['instance'] == r['instance'] and x['seed'] == r['seed'])
                    if ev[field] <= 0:
                        raise ValueError('Undefined relative HV: EV <= 0')
                    d = r[field] - ev[field]
                    pp.append(dict(configuration=cfg, instance=r['instance'], seed=r['seed'],
                                   method=method, statistic=statistic, EV_HV=ev[field], HV=r[field],
                                   absolute_difference=d, delta_percent=100 * d / ev[field],
                                   outcome='win' if d > TOL else 'loss' if d < -TOL else 'tie'))
                pairs.extend(pp)
                s['delta_' + statistic + '_percent'] = average(pp, 'delta_percent')
                s['wins_' + statistic] = sum(r['outcome'] == 'win' for r in pp)
                s['ties_' + statistic] = sum(r['outcome'] == 'tie' for r in pp)
                s['losses_' + statistic] = sum(r['outcome'] == 'loss' for r in pp)
            for obj in OBJECTIVES:
                for statistic in ('P80', 'mean'):
                    field = 'minimum_' + statistic + '_' + obj
                    s[field] = average(selected, field)
            summary.append(s)
    return summary, pairs


def make_report(root, rows):
    summary, pairs = summarise(rows)
    csv_write(root / 'SUMMARY.csv', summary)
    csv_write(root / 'PAIRED_HV.csv', pairs)
    differences = []
    for r in rows:
        if r['method'] == 'EV':
            continue
        ev = next(x for x in rows if x['method'] == 'EV' and
                  x['instance'] == r['instance'] and x['seed'] == r['seed'])
        for obj in OBJECTIVES:
            for statistic in ('P80', 'mean'):
                field = 'minimum_' + statistic + '_' + obj
                if min(ev[field], r[field]) <= 0:
                    raise ValueError('Undefined relative objective minimum')
                differences.append(dict(configuration=r['configuration'], instance=r['instance'], seed=r['seed'],
                    method=r['method'], statistic=statistic, objective=obj,
                    EV_minimum=ev[field], method_minimum=r[field],
                    EV_relative_to_method_percent=100 * (ev[field] / r[field] - 1),
                    method_relative_to_EV_percent=100 * (r[field] / ev[field] - 1)))
    csv_write(root / 'PAIRED_OBJECTIVE_MINIMA.csv', differences)
    compact = []
    for cfg, _ in CONFIGS:
        for method in ('CCP', 'WORST'):
            for statistic in ('P80', 'mean'):
                for obj in OBJECTIVES:
                    rr = [r for r in differences if (r['configuration'], r['method'], r['statistic'], r['objective']) ==
                          (cfg, method, statistic, obj)]
                    compact.append(dict(configuration=cfg, method=method, statistic=statistic, objective=obj,
                        EV_relative_to_method_percent=average(rr, 'EV_relative_to_method_percent'),
                        method_relative_to_EV_percent=average(rr, 'method_relative_to_EV_percent')))
    csv_write(root / 'OBJECTIVE_MINIMA_SUMMARY.csv', compact)
    lines = ['Configuration | Method | HV (80th percentile) | HV (mean) | Delta HV % | Wins/6 | Runtime s']
    for r in summary:
        delta = '—' if r['method'] == 'EV' else f"{r['delta_P80_percent']:+.2f}"
        wins = '—' if r['method'] == 'EV' else str(r['wins_P80']) + '/6'
        lines.append(f"{r['configuration']} | {r['method']} | {r['HV_P80']:.4f} | {r['HV_mean']:.4f} | "
                     f"{delta} | {wins} | {r['search_seconds_mean']:.2f} ± {r['search_seconds_sd']:.2f}")
    lines.extend(['', 'All three formulations: same saved 1,000 independent scenarios and Section 6.4 bounds.',
                  'Delta HV is paired against EV; win tolerance is absolute normalised HV difference 0.01.',
                  'Original search wall times; offline training and this evaluation excluded.',
                  'Objective minima can correspond to different plans; they do not decompose the HV gain.'])
    (root / 'REPORT.txt').write_text('\n'.join(lines) + '\n')
    tex = [r'\begin{table}[tbp]\centering',
           r'\caption{Comparison of uncertainty formulations on the development instances.}',
           r'\begin{tabular}{llrrrrr}\toprule',
           r'Configuration & Formulation & HV (80th percentile) & HV (mean) & $\Delta$HV (\%) & Wins/6 & Runtime (s) \\ \midrule']
    for r in summary:
        label = {'EV': 'EV', 'CCP': 'CCP', 'WORST': 'Scenario-based worst case'}[r['method']]
        delta = '--' if r['method'] == 'EV' else f"{r['delta_P80_percent']:+.2f}"
        wins = '--' if r['method'] == 'EV' else str(r['wins_P80'])
        tex.append(f"{r['configuration']} & {label} & {r['HV_P80']:.4f} & {r['HV_mean']:.4f} & {delta} & {wins} & "
                   f"${r['search_seconds_mean']:.2f} \\pm {r['search_seconds_sd']:.2f}$" + r' \\')
    tex.extend([r'\bottomrule\end{tabular}', r'\label{tab:uncertainty-formulations}', r'\end{table}'])
    (root / 'Table_12.tex').write_text('\n'.join(tex) + '\n')
    return summary
