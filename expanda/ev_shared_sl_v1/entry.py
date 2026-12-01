#!/usr/bin/env python3
"""Train and run EV only; completed CCP experiments are never relaunched."""
from ev_common import *
import argparse
import fcntl
import signal
import subprocess
import time
from collections import deque


def retryable_preflight(root):
    """Only the EV entry's pre-plan failure, with no task/model/data outputs."""
    allowed = {'.lock', 'logs', 'STATUS.json', 'README.md', 'PREFLIGHT_ATTEMPTS'}
    if not (root / 'STATUS.json').is_file() or any(f.name not in allowed for f in root.iterdir()):
        return False
    previous = read(root / 'STATUS.json')
    return (previous.get('protocol') == 'ev-shared-sl-v1' and
            previous.get('stage') == 'stopped' and previous.get('completed') is False)


def archive_failed_preflight(root):
    # Called only while holding the EV output lock. Logs remain at their paths;
    # the previous status and README are moved byte-for-byte, never discarded.
    if not retryable_preflight(root):
        return
    archive = root / 'PREFLIGHT_ATTEMPTS' / (str(time.time_ns()) + '_' + str(os.getpid()))
    archive.mkdir(parents=True)
    moved = {}
    for name in ('STATUS.json', 'README.md'):
        source = root / name
        if source.exists():
            expected = digest(source)
            source.rename(archive / name)
            require(digest(archive / name) == expected, 'Preflight backup changed: ' + name)
            moved[name] = expected
    freeze(archive / 'ARCHIVE.json', dict(archived_utc=stamp(), files=moved,
        logs_retained_at=str(root / 'logs'), new_searches=0, training_updates=0))
    print('[EV] Previous failed preflight preserved:', archive, flush=True)


def schedule(root, tasks, workers, stage):
    pending = deque(t for t in tasks if not completed(t))
    done = len(tasks) - len(pending); reused = done; running = []; durations = []; last = 0.
    started = time.monotonic()
    try:
        while pending or running:
            while pending and len(running) < workers:
                t = pending.popleft(); folder = Path(t['folder'])
                require(root in folder.parents, 'Output outside EV directory')
                if folder.exists():
                    folder.rename(folder.with_name(folder.name + '.incomplete-' + str(time.time_ns())))
                folder.mkdir(parents=True)
                tp = root / 'tasks' / (canonical(t) + '.json'); freeze(tp, t)
                log = root / 'logs' / (stage + '_' + canonical(t) + '_' + str(time.time_ns()) + '.log')
                f = log.open('x')
                proc = subprocess.Popen([sys.executable, '-B', '-u', str(HERE / 'worker_ev.py'), '--task', str(tp)],
                    stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
                running.append(dict(proc=proc, stream=f, task=t, log=str(log), start=time.monotonic()))
            for r in list(running):
                code = r['proc'].poll()
                if code is None:
                    continue
                r['stream'].close(); running.remove(r)
                require(code == 0 and completed(r['task']), 'EV worker stopped: ' + r['log'])
                done += 1; durations.append(time.monotonic() - r['start'])
            now = time.monotonic()
            if now - last > 15 or not (pending or running):
                avg = sum(durations) / len(durations) if durations else None
                remaining = ((len(pending) + len(running)) * avg / workers / 3600) if avg else None
                status(root, stage, done=done, total=len(tasks), reused_at_start=reused,
                       elapsed_seconds=now - started, estimated_remaining_stage_hours=remaining,
                       eta_scope='Current stage only; training/search/evaluation have separate durations',
                       running=[dict(pid=r['proc'].pid, kind=r['task']['kind'], instance=r['task'].get('instance'),
                                     log=r['log'], elapsed_seconds=now - r['start']) for r in running])
                last = now
            if running:
                time.sleep(1)
    finally:
        for r in running:
            if r['proc'].poll() is None:
                os.killpg(r['proc'].pid, signal.SIGTERM)
                try:
                    r['proc'].wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(r['proc'].pid, signal.SIGKILL); r['proc'].wait()
            r['stream'].close()
        with (root / 'STAGE_TIMES.jsonl').open('a') as f:
            f.write(json.dumps(dict(stage=stage, seconds=time.monotonic() - started, finished_utc=stamp())) + '\n')


def documentation(root, p, complete=False):
    text = f'''# EV 学习引导 NSGA-II

状态：{'全部完成，见 COMPLETE.json。' if complete else '已通过预检；运行进度见 STATUS.json，尚不能作为完整结果。'}

## 运行前自查

1. EV 为 f(E[时长])：运输乘数的分布期望是 1（无封顶对数正态的 mu=-sigma²/2；有限封顶使用原均值校准）。因此运输期望恰好等于代码中的 distance/speed，这不是把中位数当均值。口岸使用原事件解析函数确定的期望（node_border 时按原事件规则组合节点均值）；零均值口岸仍为零。期望与 deterministic 入口逐数组核对一致；每次方案评价只有一个场景，并审计每次目标聚合调用。没有使用对 100 个随机场景目标取平均的 ev 聚合模式。
2. 实例、训练/验证划分、搜索种子、种群、预算、操作概率、最大代数、修复、训练架构/优化器/轮数/检查点选择规则及固定门控直接读取置信水平实验配置。正式配置为 {sorted({e['configuration'] for e in p['entries']})}，{len(p['entries'])} 个实例，种子 {p['seeds']}，共 {p['formal_searches']} 次正式搜索。种群 {p['settings']['population']}，正式预算上限 {p['settings']['budget']}，最大代数 {p['generations']}；保留原原子双子代停止规则，可为预算或预算减一。训练数据重新采集：{len(p['training_entries'])} 个训练/验证实例，每实例 I 初始化采集及 C/M 轨迹各一次；C/M 预算 {p['protocol']['budget']}。仅重新训练一个共享 SL 模型，不运行 PPO。门控（包括 disabled）保持原值：{json.dumps(p['fixed_gates'], ensure_ascii=False)}。API 配置中的 confidence 为兼容保留，在 EV 搜索中不参与目标聚合。
3. 置信水平实验原复评是 5000 场景；本次按要求直接复用其母实验 α=0.8 主实验同实例的 fresh_1000.json/.npz，使用完整相同数组和种子，不取 fresh_5000 的前1000条，也不重新生成。所有 EV 搜索种子共用同实例这组1000场景。路径/种子/摘要见 PLAN.json.inputs。HV 边界读取主实验（含标准NSGA-II）的既有逐实例共同边界，不加入 EV 重新定界：{p['bounds_source']}。

原置信水平实验：{p['confidence_root']}；原版本：{p['source_confidence_commit']}。
参考组核对状态：{json.dumps(p.get('confidence_source_status', {}), ensure_ascii=False)}。仅要求P80、P100各组已完成及配置一致；不要求27组最后汇总的总完成标记，不据此声称整个置信水平实验已完成。
本入口版本：{p['commit']}；当前环境：{json.dumps(p['environment'], ensure_ascii=False)}。
各项来源文件/哈希在 PLAN.json.files；期望值函数位置在 PREFLIGHT.json。

## 文件

- metadata/EV_ARC_EXPECTATIONS.csv：每条网络弧的运输期望小时数、口岸事件及事件均值。
- metadata/EV_NODE_BORDER_EXPECTATIONS.csv、EV_BORDER_EVENTS.csv：节点口岸均值与实际使用的事件均值（分别列出，不重复相加）。
- metadata/expected_inputs.json/.npz：实际单场景期望输入；NETWORK_PARAMETERS.json 保存时刻表及固定换装时间。
- collection/：EV 重新采集的 I、C、M 状态、候选标签输入、采集记录及耗时；不复用旧标签或权重。
- shared_model/：所有原协议检查点、优化器状态、标准化文件、标签尺度、选中模型与 VALIDATION.json；TRAINING_CURVE.csv 为逐轮损失，不画图；EV_TRAINING.json 为实际样本数和耗时。
- searches/实例/seed_种子/：完整最终可行非支配解、EV计划目标、运行配置与实际评价次数。FINAL_PLANS_WITH_SERVICES.json 保留路径、份额、运输方式及所用弧的全部时刻表条目。原染色体不含独立班次选择变量；实际班次由到达时刻与原最早可行发车规则确定，不能虚构一个服务决策ID。
- searches/.../CONVERGENCE.csv/jsonl：初始化、每代和最终的计划EV目标HV、已用评价次数、耗时；jsonl同时保存该代可行种群的原始三目标。采用同实例固定主实验边界。它是搜索过程记录，不是样本外HV。运行时间包含新增记录开销，单列 convergence_instrumentation_seconds。
- evaluations/实例/raw/决策ID.npz：所有最终解在同一1000场景的 objectives（3×1000，USD/g CO2/h）、planned_objectives、batch_arrivals（批次×1000）、batch_ids、batch_deadlines、scenario_indices。相同决策去重存储，MEMBERSHIP.csv恢复每次运行的完整归属。
- evaluations/实例/SOLUTION_SUMMARY.csv：计划EV目标，复评均值、样本标准差(ddof=1)、P50/P80/P90/P95、最大值、逐目标可靠度及三目标同时可靠度。分位数严格取 ceil(q*n) 第k小，不插值。可靠度用实际值<=计划EV值，无浮点阈值放宽。
- BATCH_WINDOW_VIOLATIONS.csv：各方案逐批时间窗违反比例；整批到达是正份额路径的最晚到达。SOLUTION_SUMMARY 同时保存批次-场景违反比例、任一批迟到的场景比例和准时率。
- PLANNED_SERVICES.csv、EV_PATH_ARRIVALS.csv：观测原仿真函数在EV期望环境下实际选择的计划发车时刻、对应时刻表条目（并列条目全部保存）及逐分配路径到达时刻；这是派生服务记录，不是新加的优化变量。公路没有班次条目。
- SOLUTION_STRUCTURE.csv、ROUTE_METRICS.csv：各方式TEU比例、TEU-km比例、标记口岸节点及数量、逐口岸货量、海运弧货量、拆分比例与平均路径数。TEU方式比例每份货在每个用过的方式计一次，联运方式比例之和可大于1；TEU-km份额之和为1。口岸按原网络 is_border_arc 标记统计，包括零随机延误的标记节点。
- RUN_SUMMARY.csv：各运行在1000场景上分别按均值和P80计算的HV；参考点(1.1,1.1,1.1)，除以1.331。主实验边界不变，超出边界的点不截断；超过参考点的解不贡献HV；优于原下界可能使HV超过1，均记录越界计数。
- UNNORMALIZED_OBJECTIVES.csv：计算HV前的原始均值/P80目标。
- summary/：合并以上逐解、逐运行CSV；TASK_TIMES.csv为每项采集、训练及复评的实际耗时。
- logs/、STATUS.json、STAGE_TIMES.jsonl、TASK_COMPLETE.json：原始日志、实时状态、阶段墙钟时间及任务完整性哈希。

不重跑 (0.8,0.8,0.8)、(1,1,1) 或其他CCP组；不做方法比较、显著性检验或画图。源结果只读，全部新增数据在本目录。
完整性确认只认 COMPLETE.json；部分输出不可称为完整实验。重新启动只复用哈希通过的任务，不完整任务移到 .incomplete-时间戳 目录，保留原文件。
若此前只在创建PLAN前失败、目录中没有任何采集/模型/评价数据，重新启动会将旧状态和说明移入PREFLIGHT_ATTEMPTS，日志保持原路径；不接管其他实验目录。
'''
    (root / 'README.md').write_text(text, encoding='utf-8')


def run(root, p, workers):
    collects = [dict(root=str(root), kind='collection', instance=e['instance_id'], entry=e,
        seed=e['algorithm_seed'], arm=arm, folder=str(root / 'collection' / e['instance_id'] / arm))
        for e in p['training_entries'] for arm in ('COLLECT_I', 'COLLECT_CM')]
    schedule(root, collects, workers, 'EV_collection')
    ft = dict(root=str(root), kind='fit', folder=str(root / 'shared_model'))
    schedule(root, [ft], 1, 'EV_shared_SL_training')
    bundle = root / 'shared_model/BUNDLE.json'
    searches = [dict(root=str(root), kind='search', entry=e, instance=e['instance_id'], seed=seed, arm=SL,
        model=str(bundle.parent), bundle_sha256=digest(bundle),
        folder=str(root / 'searches' / e['instance_id'] / f'seed_{seed}')) for e in p['entries'] for seed in p['seeds']]
    freeze(root / 'SEARCH_TASKS.json', searches)
    schedule(root, searches, workers, 'EV_formal_searches')
    evals = [dict(root=str(root), kind='evaluate', entry=e, instance=e['instance_id'],
        sources=[t for t in searches if t['instance'] == e['instance_id']],
        folder=str(root / 'evaluations' / e['instance_id'])) for e in p['entries']]
    schedule(root, evals, workers, 'EV_final_front_1000_reevaluation')
    status(root, 'exporting')
    output = root / 'summary'
    if output.exists():
        output.rename(output.with_name('summary.incomplete-' + str(time.time_ns())))
    output.mkdir()
    for name in ('SOLUTION_SUMMARY.csv', 'SOLUTION_STRUCTURE.csv', 'ROUTE_METRICS.csv',
                 'BATCH_WINDOW_VIOLATIONS.csv', 'MEMBERSHIP.csv', 'RUN_SUMMARY.csv', 'UNNORMALIZED_OBJECTIVES.csv',
                 'PLANNED_SERVICES.csv', 'EV_PATH_ARRIVALS.csv'):
        rows = []
        fields = None
        for t in evals:
            with (Path(t['folder']) / name).open(encoding='utf-8-sig', newline='') as f:
                reader = csv.DictReader(f); fields = reader.fieldnames
                for r in reader:
                    rows.append(dict(r, configuration=t['entry']['configuration'], instance=t['instance']))
        if rows:
            csv_write(output / name, rows)
        else:
            with (output / name).open('x', encoding='utf-8-sig', newline='') as f:
                csv.writer(f).writerow(['configuration', 'instance'] + list(fields or []))
    times = []
    for t in collects + [ft] + searches + evals:
        rec = read(Path(t['folder']) / 'TASK_TIMING.json')
        times.append(dict(instance=t.get('instance'), seed=t.get('seed'), arm=t.get('arm'),
                          folder=t['folder'], **rec))
    csv_write(output / 'TASK_TIMES.csv', times)
    verify(p['files']); documentation(root, p, True)
    freeze(root / 'COMPLETE.json', dict(completed=True, commit=p['commit'], plan_sha256=p['sha256'],
        formal_searches=len(searches), training_runs=1, evaluation_scenarios=1000,
        comparisons=False, statistical_tests=False, plots=False, finished_utc=stamp(),
        result_files={str(f): digest(f) for f in output.iterdir() if f.is_file()}))
    status(root, 'complete', completed=True, results=str(output))


def main(a):
    root = a.out.resolve(); confidence = a.confidence.resolve()
    require(root != confidence and confidence not in root.parents and root not in confidence.parents,
            'EV output must be separate from confidence results')
    require(root != EXP and root not in EXP.parents, 'Invalid output root')
    if root.exists() and any(f.name not in ('.lock', 'logs', 'STATUS.json') for f in root.iterdir()):
        require(((root / 'PLAN.json').exists() and
                 read(root / 'PLAN.json').get('protocol_name') == 'ev-shared-sl-v1') or retryable_preflight(root),
                'Existing directory is not a resumable EV run; use a new --out directory')
    root.mkdir(parents=True, exist_ok=True); (root / 'logs').mkdir(exist_ok=True)
    with (root / '.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('EV is already running in this directory')
        try:
            archive_failed_preflight(root)
            from preflight_ev import prepare
            status(root, 'preflight')
            p = prepare(root, confidence, a.bounds.resolve() if a.bounds else None)
            if (root / 'COMPLETE.json').exists():
                verify(read(root / 'COMPLETE.json')['result_files'])
                status(root, 'complete', completed=True); return
            documentation(root, p)
            status(root, 'preflight_complete', formal_searches=p['formal_searches'], collection_jobs=p['new_collection_jobs'])
            if not a.prepare_only:
                run(root, p, a.workers)
        except Exception as exc:
            status(root, 'stopped', error=f'{type(exc).__name__}: {exc}')
            if not (root / 'README.md').exists():
                (root / 'README.md').write_text(
                    '# EV 预检未通过\n\n尚未启动 EV 采集、训练或正式搜索。\n\n'
                    f'来源：{confidence}\n\n实际错误：`{type(exc).__name__}: {exc}`\n\n'
                    '保留本目录及日志；不能把此目录称为已完成结果。\n', encoding='utf-8')
            raise

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=EXP / 'results/ev')
    ap.add_argument('--confidence', type=Path, default=DIAG / 'ccp_confidence_grid_shared_sl_phase2_v1')
    ap.add_argument('--bounds', type=Path)
    ap.add_argument('--workers', type=int, choices=(1, 2), default=2)
    ap.add_argument('--prepare-only', action='store_true')
    main(ap.parse_args())
