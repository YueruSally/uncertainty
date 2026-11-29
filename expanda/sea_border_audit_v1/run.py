"""Read-only sea-border audit and saved P80 shared-SL compromise-plan counts.

No search, objective evaluation, training, parameter change, or old-file write.
"""
import argparse
from collections import Counter, defaultdict
import contextlib
from datetime import datetime, timezone
import io
import math
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys

sys.dont_write_bytecode = True
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP / 'cv_sensitivity_s0_p80_v1'))
from cv_common import (DATA, ENGINE, PROFILE, DIAG, read, require, digest,
                       canonical, csv_write, freeze, profile_check)
sys.path.insert(0, str(EXP))
import plot_cv_shapes_v1 as shapes
from cv_evidence_audit_v1 import read_profile


def pin(path, files):
    path = Path(path).resolve()
    files[str(path)] = digest(path)
    return path


def verify(files):
    for name, expected in files.items():
        require(digest(name) == expected, 'Input changed: ' + name)


def workbook_audit(out, files):
    # Use the actual frozen loader, mode normalisation and event resolver.
    import openpyxl
    for p in (DATA, ENGINE, PROFILE, Path(__file__), HERE / 'plot.py'):
        pin(p, files)
    base = shapes.load_engine(ENGINE)
    u = read_profile(PROFILE)
    profile_check(u)
    pin(base.DEFAULT_BORDER_EVENT_DATA_FILE, files)
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        loaded = base.load_network_from_extended(str(DATA))
        border = base.load_border_delay_map_from_workbook(DATA, include_customs=u['border_include_customs'])
        definitions = base.load_border_event_definitions(base.DEFAULT_BORDER_EVENT_DATA_FILE)
    (out / 'LOADER_LOG.txt').write_text(log.getvalue())
    arcs, trans = loaded[5], loaded[13]
    wb = openpyxl.load_workbook(DATA, read_only=True, data_only=True)

    def sheet(name):
        it = iter(wb[name].values)
        heads = next(it)
        return [dict(zip(heads, row), workbook_row=i) for i, row in enumerate(it, 2)]

    raw_arcs, nodes, transfers = sheet('Arcs_All'), sheet('Node_Border'), sheet('Transshipment')
    arc_rows = defaultdict(list)
    for r in raw_arcs:
        arc_rows[(r['OriginEN'], r['DestEN'], base.normalize_mode(r['Mode']))].append(r['workbook_row'])
    node_map = {r['EnglishName']: r for r in nodes}
    records = []
    for a in arcs:
        key = (a.from_node, a.to_node, a.mode)
        event = base.resolve_border_event(a, border, definitions, mean_source=u['border_mean_source'])
        records.append(dict(origin=a.from_node, destination=a.to_node, mode=a.mode,
            origin_region=a.from_region, destination_region=a.to_region,
            is_border_arc=a.is_border_arc, regions_differ=base._regions_differ(a),
            has_delay_event=event is not None, event_mean_h=event[1] if event else 0.,
            from_border_mean_h=border.get((a.from_node, a.mode), 0.),
            to_border_mean_h=border.get((a.to_node, a.mode), 0.),
            configured_border_cv=u['border_delay_cv'][a.mode],
            configured_cap_factor=u['border_delay_max_factor'],
            workbook_rows=';'.join(map(str, arc_rows[key]))))
    water = [r for r in records if r['mode'] == 'water']
    require(water and not any(r['has_delay_event'] for r in water),
            'Sea delay event exists: stop; five-panel removal is not applicable')
    ports = sorted({r[k] for r in water for k in ('origin', 'destination')})
    csv_write(out / 'ALL_WATER_ROUTES.csv', water)
    csv_write(out / 'PORT_NODE_PARAMETERS.csv', [node_map[n] for n in ports])
    port_trans = []
    for n in ports:
        for a, b in [('road','water'), ('water','road'), ('rail','water'), ('water','rail')]:
            rows = [r for r in transfers if r['Node'] == n
                    and base.normalize_mode(r['FromMode']) == a and base.normalize_mode(r['ToMode']) == b]
            actual = trans.get((n, a, b))
            port_trans.append(dict(node=n, from_mode=a, to_mode=b, defined=actual is not None,
                applied_time_h=actual['time_h'] if actual else 0.,
                applied_cost_usd_per_teu=actual['cost_per_teu'] if actual else 0.,
                workbook_rows=';'.join(str(r['workbook_row']) for r in rows),
                meaning='Fixed transfer at mode change only; not identified as customs in workbook'))
    csv_write(out / 'PORT_TRANSFERS.csv', port_trans)
    incoming = [r for r in records if r['mode'] in ('road', 'rail')
                and r['destination_region'] in ('EE', 'WE') and r['origin_region'] not in ('EE', 'WE')]
    csv_write(out / 'EU_INCOMING_ROAD_RAIL.csv', incoming)
    csv_write(out / 'WORKBOOK_NOTES.csv', sheet('Notes'))
    wb.close()
    summary = {m: dict(arcs=sum(r['mode'] == m for r in records),
        crossing_arcs=sum(r['mode'] == m and r['regions_differ'] for r in records),
        flagged_crossing_arcs=sum(r['mode'] == m and r['regions_differ'] and r['is_border_arc'] for r in records),
        active_events=sum(r['mode'] == m and r['has_delay_event'] for r in records),
        event_means_h=sorted({r['event_mean_h'] for r in records if r['mode'] == m and r['has_delay_event']}))
        for m in ('road','rail','water')}
    freeze(out / 'MODEL_AUDIT.json', dict(workbook=str(DATA), uncertainty=u, network=summary,
        sea_border_customs_included=False, transfer_times_documented_as_customs=False,
        sea_event_rows_in_directional_csv=sum(k[2] == 'water' for k in definitions),
        sea_crossing_arcs_unflagged=[r for r in water if r['regions_differ'] and not r['is_border_arc']]))
    return u, summary, {(a.from_node,a.to_node,a.mode) for a in arcs}


def sea_teu(row, entry, arc_keys):
    batches = {(b['origin'], b['destination'], int(b['batch_id'])): b for b in entry['batches']}
    total = sum(float(b['quantity']) for b in batches.values())
    require(total > 0, 'Zero total cargo')
    sea = 0.
    ocean = 0.
    # Distinguish all model water links from international links to/from China.
    cn_ports = {'Ningbo','Shanghai','Lianyungang','Tianjin','Qingdao','Dalian'}
    for block in row['decision']:
        b = batches[(block['origin'], block['destination'], int(block['batch_id']))]
        for a in block['allocations']:
            legs = list(zip(a['nodes'], a['nodes'][1:], a['modes']))
            require(all(k in arc_keys for k in legs), 'Saved path has an unknown arc')
            q = float(b['quantity']) * float(a['share'])
            if any(k[2] == 'water' for k in legs):
                sea += q  # Count this allocated cargo once, not once per water leg.
            if any(k[2] == 'water' and ((k[0] in cn_ports) != (k[1] in cn_ports)) for k in legs):
                ocean += q
    require(-1e-8 <= ocean <= sea + 1e-8 and sea <= total + 1e-8, 'Cargo fraction out of range')
    return dict(total_teu=total, water_teu=sea, water_teu_percent=100*sea/total,
                china_international_water_teu=ocean, china_international_water_percent=100*ocean/total)


def usage_audit(parent, out, u, arc_keys, files):
    sys.path.insert(0, str(EXP / 'sensitivity_phase2_v1'))
    from preparation import source_front, uncertainty_parameters
    from phase2_common import own_selection
    from importlib.util import spec_from_file_location, module_from_spec
    import numpy as np
    spec = spec_from_file_location('sea_border_inventory', EXP / 'final_front_oos_hv_v1/inventory.py')
    inv = module_from_spec(spec); spec.loader.exec_module(inv)
    p = read(pin(parent / 'PLAN.json', files))
    require(canonical({k:v for k,v in p.items() if k != 'sha256'}) == p['sha256'], 'Parent plan hash differs')
    require(p['alpha'] == .8 and p['settings']['confidence'] == .8, 'Not the P80 experiment')
    verify(p['code_files'])
    files.update(p['code_files'])
    require(p['code_files'].get(str(DATA)) == digest(DATA), 'Workbook not pinned by main experiment')
    bundle = read(pin(parent/'shared_model/BUNDLE.json', files))
    selection = read(pin(parent/'SL_SELECTION.json', files))
    require(digest(parent/'shared_model/BUNDLE.json') == selection['shared_bundle_sha256'], 'Selected model differs')
    require(bundle['settings']['confidence'] == .8 and len(bundle['checkpoints']) == 1, 'Wrong model/member count')
    jobs = read(pin(parent/'EVALUATION_TASKS.json', files))['tasks']
    jobs = [t for t in jobs if t.get('table') == 'Table5' and t['arm'] == 'ICM_SHARED_SUPERVISED']
    entries = p['tables']['Table5']
    require(Counter(e['configuration'] for e in entries) == {f'S{i}':2 for i in range(9)}, 'Not all 18 instances')
    expected = {(e['instance_id'],s) for e in entries for s in (993001,993002,993003)}
    require(len(jobs) == 54 and {(t['instance'],t['seed']) for t in jobs} == expected, 'Not all 54 runs')
    rows = []
    for t in sorted(jobs, key=lambda t:(t['entry']['configuration'],t['instance'],t['seed'])):
        require(t['entry'] in entries, 'Task instance differs')
        src = source_front(t, parent, files, inv)
        cfg = read(src['config_path'])
        profile_check(cfg['uncertainty'])
        expected_u = dict(u, scenario_count=100)
        actual_u = uncertainty_parameters(cfg['uncertainty'])
        # read_profile is the declaration, whereas resolved configuration adds name/size.
        for k in ('mode_time_cv','mode_time_max_factor','border_delay_cv','border_delay_max_factor',
                  'border_mean_source','border_include_customs'):
            require(actual_u[k] == expected_u[k], 'Plot/main profile differs: ' + k)
        front = read(src['front_path'])
        chosen = own_selection(np, front, inv)['compromise']
        row = front[chosen]
        values = sea_teu(row, t['entry'], arc_keys)
        rows.append(dict(configuration=t['entry']['configuration'], instance=t['instance'], seed=t['seed'],
            method=t['arm'], final_front_size=len(front), selected_index=chosen,
            decision_fingerprint=row['decision_fingerprint'], **values,
            P80_cost=inv.vector(row)[0], P80_emission=inv.vector(row)[1], P80_makespan=inv.vector(row)[2]))
        print('[SEA-AUDIT] saved compromise plans', len(rows), '/54', flush=True)
    # Check saved OOS event metadata, without evaluating plans or generating samples.
    metadata = []
    for e in entries:
        folder = parent/'oos/instances/Table5'/e['instance_id']
        packet = read(pin(folder/'INPUTS.json', files))
        require(packet['instance'] == e and packet['alpha'] == .8, 'OOS instance/alpha differs')
        profile_check(packet['source_config']['uncertainty'])
        for n in (100,1000,5000):
            path = folder/'scenarios'/f'fresh_{n}.json'
            m = read(pin(path, files))
            require(m['size'] == n and not any(k[2] == 'water' for k in m['border_keys']), 'OOS sea event differs')
            metadata.append(dict(instance=e['instance_id'], evaluation_scenarios=n, seed=m['seed'],
                sea_border_events=0, scenario_digest=m['scenario_digest']))
    csv_write(out/'COMPROMISE_SEA_TEU_PER_RUN.csv', rows)
    keys = ('water_teu_percent','china_international_water_percent')
    grouped = []
    for c in [f'S{i}' for i in range(9)]:
        rr = [r for r in rows if r['configuration'] == c]
        grouped.append(dict(configuration=c, instances=2, runs=6,
            **{k:mean(mean(r[k] for r in rr if r['instance'] == n) for n in sorted({r['instance'] for r in rr})) for k in keys},
            pooled_water_teu_percent=100*sum(r['water_teu'] for r in rr)/sum(r['total_teu'] for r in rr),
            plans_using_water=sum(r['water_teu'] > 0 for r in rr)))
    allrow = dict(configuration='ALL_configuration_equal', instances=18, runs=54,
        **{k:mean(r[k] for r in grouped) for k in keys},
        pooled_water_teu_percent=100*sum(r['water_teu'] for r in rows)/sum(r['total_teu'] for r in rows),
        plans_using_water=sum(r['water_teu'] > 0 for r in rows))
    csv_write(out/'COMPROMISE_SEA_TEU_SUMMARY.csv', grouped+[allrow])
    csv_write(out/'OOS_EVENT_METADATA_CHECK.csv', metadata)
    return grouped+[allrow]


def main(args):
    out = args.out.resolve()
    require(not out.exists(), 'Use a new output directory')
    if not args.model_only:
        require((args.parent/'EVALUATION_TASKS.json').exists(), 'Main saved runs missing; no search will be launched')
        require(args.parent.resolve() not in out.parents, 'Do not write inside original results')
    out.mkdir(parents=True)
    files = {}
    try:
        u, audit, arc_keys = workbook_audit(out, files)
        usage = None if args.model_only else usage_audit(args.parent.resolve(), out, u, arc_keys, files)
        if args.figure_source:
            from plot import make_five
            make_five(args.figure_source.resolve(), out/'figure3', files)
        verify(files)
        lines = ['只读核对：新增搜索0、方案评价0、训练0；旧文件未修改。',
            f"海运弧{audit['water']['arcs']}条；跨区域{audit['water']['crossing_arcs']}条；标记边境弧{audit['water']['flagged_crossing_arcs']}条；活动海运延误事件0。",
            'Node_Border.BorderDelay_water_h为0；主实验border_include_customs=False，未叠加CustomsClearance_h。',
            'Transshipment固定时间仅在途中换方式时添加；工作簿没有声明它包含清关。',
            '折中方案按各运行原100优化场景的P80前沿逐目标范围归一化，再取等权理想点距离最小值；不看复评结果。',
            'water包括模型中的所有水运弧（含欧洲内河）；另列经中国国际海运弧的TEU比例；一份货物跨多条水运弧只计一次。']
        if usage:
            lines += ['配置 | 折中方案数 | 水运TEU比例% | 中国国际海运TEU比例%']
            lines += [f"{r['configuration']} | {r['runs']} | {r['water_teu_percent']:.6f} | {r['china_international_water_percent']:.6f}" for r in usage]
        else:
            lines.append('仅完成本机模型及绘图核对；S0–S8的54次原始运行未读取，使用比例留空。')
        (out/'REPORT.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')
        freeze(out/'COMPLETE.json', dict(completed=True, model_audit_complete=True,
            usage_audit_complete=usage is not None, commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=EXP,text=True).strip(),
            source_files=files, new_searches=0, new_objective_evaluations=0, training_updates=0))
        print('\n'.join(lines)); print('[SEA-AUDIT] Output:', out)
    except Exception as exc:
        freeze(out/'STOP.json', dict(completed=False,error=f'{type(exc).__name__}: {exc}',new_searches=0))
        raise


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--parent', type=Path, default=DIAG/'ccp_alpha08_single_full_v1')
    ap.add_argument('--out', type=Path, default=DIAG/('sea_border_readonly_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')))
    ap.add_argument('--figure-source', type=Path)
    ap.add_argument('--model-only', action='store_true', help='Explicitly omit unavailable run records; never report an estimated usage rate')
    main(ap.parse_args())
