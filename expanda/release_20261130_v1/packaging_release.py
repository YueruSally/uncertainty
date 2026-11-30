"""Copy runtime dependency closure and write provenance, never modify sources."""
import ast
from datetime import datetime, timezone
import importlib.metadata
import os
from pathlib import Path
import platform
import subprocess
import sys
import zipfile
from release_common import *


def prune(source, remove=(), substitutions=()):
    """Remove driver functions/CLI blocks in the COPY, keep runtime definitions verbatim."""
    lines = source.splitlines(keepends=True)
    excluded = set()
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in remove or (
                isinstance(node, ast.If) and '__name__' in ast.get_source_segment(source, node.test)):
            first = min([node.lineno]+[d.lineno for d in getattr(node, 'decorator_list', [])])
            excluded.update(range(first-1, node.end_lineno))
    text = ''.join(line for i, line in enumerate(lines) if i not in excluded)
    for old, new in substitutions:
        require(old in text, 'Source adapter expected text missing: '+old)
        text = text.replace(old, new)
    ast.parse(text)
    return text


def runtime_sources(b):
    from build import EXP, HERE, extract
    files = [p for p in (EXP/'formal_icm_s0_v1/src').rglob('*') if p.suffix in ('.py', '.csv')]
    others = {
        'component_screen_b20_v1': ['common.py', 'controller.py', 'learning.py'],
        'component_joint_b5000_v1': ['search_b5000.py'],
        'joint_icm_multiscale_v1': ['bootstrap.py', 'shared.py', 'collection.py'],
        'joint_icm_multiscale_terminal_v1': ['bridge.py', 'policy.py', 'search.py'],
        'ppo_joint_b5000_pilot_v2': ['policy_pilot.py'],
        'standard_nsga2_alpha08_v1': ['kernel.py'],
        'shared_sl_ablations_b5000_v2': ['policy_v2.py'],
        'network_transfer_b5000_v1': ['inputs.py'],
        'fixed_q90_s0_s11_v1': ['evaluate.py', 'common.py'],
    }
    files += [EXP/folder/name for folder, names in others.items() for name in names]
    removed = {
        'component_joint_b5000_v1/search_b5000.py': ['run_search'],
        'joint_icm_multiscale_terminal_v1/search.py': ['run_search'],
        'joint_icm_multiscale_terminal_v1/bridge.py': ['fit_independent', 'files'],
        'joint_icm_multiscale_v1/collection.py': ['work', 'jobs', 'completed_dataset'],
        'joint_icm_multiscale_v1/bootstrap.py': ['runtime_files'],
    }
    only = {
        'formal_icm_s0_v1/src/support/run_ev_ccp_oos_pilot.py': ['scenario_digest', 'candidate_rows', 'json_candidate'],
        'formal_icm_s0_v1/src/support/run_ccp_candidate_pool.py': ['decision_signature', 'decision_representation', 'nondominated_indices'],
        'network_transfer_b5000_v1/inputs.py': ['read', 'load_paths', 'load_scenarios', 'scenario_kwargs'],
        'fixed_q90_s0_s11_v1/evaluate.py': ['Evaluator'],
    }
    # Preserve default values in frozen kernels; release entry passes alpha=.8 explicitly.
    adaptations = []
    for path in sorted(files):
        rel = path.relative_to(EXP).as_posix(); target = Path('code/expanda')/rel
        if path.suffix != '.py':
            b.copy(path, target); continue
        source = b.pin(path).read_text()
        remove = removed.get(rel, [])
        if rel in only:
            remove = [n.name for n in ast.parse(source).body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name not in only[rel]]
        substitutions = [('import run as legacy_runner\n', '')] if rel == 'joint_icm_multiscale_v1/bootstrap.py' else []
        # The evaluator common module needs only paths and IO; no obsolete P90 protocol.
        if rel == 'fixed_q90_s0_s11_v1/common.py':
            text = ('from pathlib import Path\nfrom release_common import canonical, digest, read, write, require\n'
                'HERE=Path(__file__).resolve().parent\nEXP=HERE.parent\nENGINE=EXP/"formal_icm_s0_v1/src"\n'
                'DATA=EXP/"formal_icm_s0_v1/assets/data/data_expanded.xlsx"\nOBJECTIVES=("cost","emission","makespan")\n'
                'def verify(files):\n    for p,h in files.items(): require(digest(p)==h,"Input hash mismatch: "+str(p))\n')
        else:
            text = prune(source, remove, substitutions)
        if text == source:
            b.copy(path, target)
        else:
            b.generated(target, text, str(path)+' [runtime-only copy; driver removed]')
            adaptations.append(dict(path=str(target), source=str(path), source_sha256=digest(path),
                                    release_sha256=digest(b.out/target), removed_functions=remove))
    for rel in ('formal_icm_s0_v1/assets/data/data_expanded.xlsx', 'formal_icm_s0_v1/assets/reward_normalization.json'):
        b.copy(EXP/rel, Path('code/expanda')/rel)
    # Reuse original workbook-aware evaluator and projection functions verbatim.
    source = b.pin(EXP/'final_front_oos_hv_v1/full_io.py')
    text = extract(source, ['evaluator', 'project_scenarios'],
                   'from release_common import require\n')
    b.generated(Path('code/evaluation_adapter.py'), text, str(source)+' [two runtime functions]')
    source = b.pin(EXP/'final_front_oos_hv_v1/inventory.py')
    text = extract(source, ['vector', 'exact_id', 'saved_fingerprint', 'validate_decision'],
        'import math, hashlib, json\nfrom release_common import *\nOBJECTIVES=("cost","emission","makespan")')
    b.generated(Path('code/validation_adapter.py'), text, str(source)+' [decision validation only]')
    for name in ('release_common.py', 'reporting.py', 'runtime.py', 'search.py', 'reevaluate.py', 'reproduce.py'):
        b.copy(HERE/name, Path('code')/name)
    write(b.out/'code/SOURCE_ADAPTATIONS.json', adaptations)


def package_runtime(b):
    from build import EXP, ROOTS
    runtime_sources(b)
    root = b.diag/ROOTS['main']
    selected = b.get(root/'ppo/SELECTION.json')
    sources = dict(shared=root/'shared_model', independent=root/'independent_model', ppo=Path(selected['model']))
    models = {}
    for kind, folder in sources.items():
        bundle = b.get(folder/'BUNDLE.json')
        require(bundle['settings']['confidence'] == .8, 'Non-P80 selected model')
        if kind == 'shared':
            require(digest(folder/'BUNDLE.json') == b.root_plans['network']['model_bundle_sha256'], 'Network model not the same frozen SL')
        if kind == 'ppo':
            require(digest(folder/'BUNDLE.json') == selected['bundle_sha256'], 'Selected PPO bundle changed')
        for records in b.groups.values():
            for group, original_folder, packet in records:
                for run in packet['runs']:
                    arm = run['method']
                    key = ('ppo' if arm == 'ICM_TERMINAL_PPO' else
                           'independent' if arm.endswith('_LEARN') or arm == 'ICM_INDEPENDENT' else
                           'shared' if arm in (SHARED, 'ICM_SHARED_ZERO_THRESHOLD') else None)
                    if key == kind:
                        require(run['source_model_bundle_sha256'] == digest(folder/'BUNDLE.json'),
                                'Packaged model differs from actual source run: '+run['source_run'])
        target = Path('code/models')/kind
        b.copy(folder/'BUNDLE.json', target/'BUNDLE.json')
        for name in bundle['checkpoints']:
            p = b.pin(folder/name, bundle['checkpoint_sha256'][name])
            require(not Path(name).is_absolute() and '..' not in Path(name).parts, 'Nonportable checkpoint name')
            if p.stat().st_size > 200*1024**2:
                b.exclusions.append(dict(path=str(p), reason='Model file exceeds 200 MiB; restore to '+str(target/name), sha256=digest(p)))
            else:
                b.copy(p, target/name)
        models[kind] = str(target.relative_to('code'))
    config = dict(alpha=[.8]*3, sizes=list(SIZES), quantile_ranks=[80, 800, 4000],
        search_budget=5000, population=250, optimization_scenarios=100,
        reference=[1.1]*3, hv_divisor=1.331, wtl_absolute_tolerance=.01,
        release_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=EXP, text=True).strip(),
        models=models, normalization=b.get(sources['shared']/'BUNDLE.json')['normalization'],
        random_targets=b.get(root/'RANDOM_TARGETS.json')['targets'],
        standard_protocol=b.root_plans['main_standard']['protocol'],
        main_alpha08=dict(settings=b.root_plans['main']['settings']),
        network=dict(settings=b.root_plans['network']['settings'], network_profile=b.root_plans['network']['network_profile']))
    config['main_alpha08']['settings'] = dict(config['main_alpha08']['settings'], milestones=[5000])
    config['network']['settings'] = dict(config['network']['settings'], milestones=[5000])
    write(b.out/'code/REPRODUCE.json', config)
    # Instance catalogs and exact optimization seed choices are preserved in each INPUTS.json.
    for kind, label in (('main', 'main_alpha08'), ('network', 'network')):
        rows = []
        for g, folder, p in b.groups[kind]:
            for run in p['runs']:
                rows.append(dict(dataset=label, group_folder=str(Path(g['table'])/g['instance']),
                                 instance=g['instance'], method=run['method'], seed=run['seed']))
        write(b.out/'code/inputs'/label/'SEARCH_TASKS.json', rows)
    # Historical training settings, not checkpoint-HV result reports.
    for rel in ('SL_SELECTION.json', 'RANDOM_TARGETS.json', 'ppo/SELECTION.json'):
        b.copy(root/rel, Path('code/configuration')/rel)
    packages = {}
    for name in ('numpy', 'scipy', 'pandas', 'openpyxl', 'torch', 'matplotlib', 'networkx'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            # Only required imports are pinned. networkx is optional in some frozen versions.
            require(name == 'networkx', 'Missing installed dependency: '+name)
    b.generated(Path('code/requirements.txt'), ''.join(f'{p}=={v}\n' for p, v in sorted(packages.items())),
                'importlib.metadata from packaging environment')
    write(b.out/'code/ENVIRONMENT.json', dict(python=platform.python_version(), platform=platform.platform(),
        hostname=platform.node(), packages=packages, captured_utc=datetime.now(timezone.utc).isoformat(),
        qualification='Installed packaging environment; source search commits and runtimes are retained separately'))
    # Import only, instantiate one frozen policy, and audit all packaged Python syntax.
    check = subprocess.run([sys.executable, '-B', str(b.out/'code/reproduce.py'), '--check'],
                           cwd=b.out/'code', text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    require(check.returncode == 0, 'Portable runtime import check failed:\n'+check.stdout)
    write(b.out/'code/LIGHTWEIGHT_CHECK.json', dict(passed=True, output=check.stdout,
        new_searches=0, objective_evaluations=0, training_updates=0))


def finish(b):
    from build import EXP, HERE
    b.exclusions += [dict(path=str(b.diag/name), reason='Raw per-scenario objective chunks/logs omitted; compact final decisions and P80 arrays included',
                         sha256='') for name in ('ccp_alpha08_single_full_v1/oos', 'ccp_standard_nsga2_alpha08_v1/oos',
                                                'ccp_alpha08_network_scale_s0_s7_s10_v1/oos', 'ccp_standard_nsga2_network_scale_p80_v1/oos')]
    csv_write(b.out/'EXCLUDED_FILES.csv', b.exclusions)
    provenance = dict(completed=True, release_commit=read(b.out/'code/REPRODUCE.json')['release_commit'],
        source_experiment_commits={k: p['commit'] for k, p in b.root_plans.items()},
        source_files=b.sources, new_searches=0, objective_evaluations=0, training_updates=0,
        main_searches=864, network_searches=108, original_results_modified=False)
    # Verify all sources again before completing the release.
    for path, expected in b.sources.items():
        require(digest(path) == expected, 'Source changed during release: '+path)
    write(b.out/'PROVENANCE.json', provenance)
    readme = '''# P80 final-front release — 2026-11-30

## 内容

- `code/`：冻结搜索内核、I/C/M共享/独立SL及PPO策略、标准NSGA-II内核、精确解码与复评程序、HV汇总入口。
- `code/models/`：实际选用的P80共享SL、独立SL、PPO模型及BUNDLE（含特征标准化和最终阈值）。
- `code/inputs/main_alpha08/`：Table5的18实例、Table6的9实例；全部最终决策、成员关系、原始搜索时间、紧凑P80数组、优化/复评种子、网络数据。
- `code/inputs/network/`：S0/S7/S10（20/30/50批，窗口1.0）、大小网络各2实例；三方法共108次搜索的相同数据，另附固定路径库与优化抽样缓存。
- `results/main_alpha08/`：S0–S8、S9–S11；逐运行HV、汇总、相对改进/标准NSGA-II的结果、95%区间、时间均值±样本标准差、胜平负。
- `results/network/`：共同边界下的三方法结果、迁移/扩展比较、18个大网络SL折中方案的路径和新增弧TEU统计。
- `PROVENANCE.json`、`MANIFEST.csv`、`FILE_LIST.txt`：版本、源文件核验、包内完整列表；MANIFEST不包含其自身哈希，避免循环。

## 评估和统计

默认置信水平(0.8,0.8,0.8)。种群250，优化100场景，预算5000方案评价；沿用原停止规则，实际4999或5000，不补搜索。
每次运行只取终点最终可行非支配决策集。100/1000/5000是独立复评场景数，每组固定不同种子，与优化场景独立且非嵌套。
同一实例所有方法/搜索种子共用抽样；大小网络配对实例的共有弧与口岸数组逐项相同。
P80取第80/800/4000小值。主实验按实例定界；网络按配置合并两个网络、三方法、所有实例/种子和三组P80定界。
参考点(1.1,1.1,1.1)，HV除1.331；全部最终解参与，无筛除、剪裁或结果挑选。
提升先算同实例同种子配对百分比，再平均种子、实例、配置；不是平均HV之比。
95%区间：配置固定，配置内重抽实例、实例内重抽配对种子，50000次；逐表bootstrap种子见CSV。
W/T/L以归一化HV绝对差±0.01判定，相对提升分母为0时留空并保留该运行。时间是原完整搜索秒数，不包含复评。
折中解用原100优化场景P80前沿逐目标范围归一化、等权理想点欧氏距离选取；同一份TEU跨多条新增弧仅计一次。

## 使用（解压后）

```bash
cd release_20261130
python3 -m pip install -r code/requirements.txt
python3 -B code/reproduce.py --check
# 仅从随包紧凑P80数据重算报告，无搜索和方案评价：
python3 -B code/reproduce.py --dataset main_alpha08 --mode report --out reproduced_main
python3 -B code/reproduce.py --dataset network --mode report --out reproduced_network
# 如需重新复评已保存最终决策；同一冻结采样器，逐项核验场景digest：
python3 -B code/reproduce.py --dataset main_alpha08 --mode reevaluate --out reevaluated_main
python3 -B code/reproduce.py --dataset network --mode reevaluate --out reevaluated_network
# 如需未来从头重做搜索，使用随包已冻结模型、实例、种子；不会覆盖随包结果：
python3 -B code/reproduce.py --dataset main_alpha08 --mode search --out rerun_main
python3 -B code/reproduce.py --dataset main_alpha08 --mode reevaluate --search-results rerun_main --out rerun_main_oos
python3 -B code/reproduce.py --dataset network --mode search --out rerun_network
python3 -B code/reproduce.py --dataset network --mode reevaluate --search-results rerun_network --out rerun_network_oos
```

打包阶段没有执行上述搜索或方案复评命令。搜索入口采用冻结模型，不重新训练；实例生成原函数在`expanda/formal_icm_s0_v1/src/support/transformer_ppo/instance_catalog.py`，复现本研究直接使用保存的实例。
部署相关依赖从实际服务器环境读取并锁定；原实验commit和本次发布commit分开记录。运行内核保持原样；删除旧CLI/旧汇总函数的发布副本详见`code/SOURCE_ADAPTATIONS.json`。
原始运行目录不会被改写。超过200MiB的模型文件及大体积逐场景数据的精确来源见下方及`EXCLUDED_FILES.csv`；缺少的大模型需恢复到其中指定位置才能重新搜索。
场景原数组未全量打包；随包元数据含种子、摘要和原路径，复评入口用原采样器重建后先核对摘要，不符即停止。
随机种子逐实例记录在`INPUTS.json`；搜索种子在`SEARCH_TASKS.json`，不是统一假定所有表相同。
标准NSGA-II是Deb等(2002, DOI:10.1109/4235.996017)框架，运输编码和随机路径/份额算子是明确的问题适配；改进版BASE单独标注。
'''
    readme += '\n## 版本与未打包数据来源\n\n'
    readme += '- 发布构建commit：`'+provenance['release_commit']+'`\n'
    for kind, commit in provenance['source_experiment_commits'].items():
        readme += '- '+kind+' 原实验commit：`'+commit+'`\n'
    readme += '\n下列文件仍保留在41；可在VS Code Remote SSH文件栏访问这些准确路径并下载。大模型按标注的相对路径放回包内；逐场景数据可选，报告重算只需随包P80数据。\n\n'
    for row in b.exclusions:
        readme += '- `'+row['path']+'`：'+row['reason']+'\n'
    b.generated(Path('README.md'), readme)
    files = sorted(p for p in b.out.rglob('*') if p.is_file())
    bad = [p for p in files if '__pycache__' in p.parts or '.ipynb_checkpoints' in p.parts or p.suffix in ('.pyc', '.log')
           or p.name.startswith('test_') or p.name == 'checks.py']
    require(not bad, 'Excluded files leaked into release: '+repr(bad))
    names = sorted([str(p.relative_to(b.out)) for p in files]+['MANIFEST.csv', 'FILE_LIST.txt'])
    b.generated(Path('FILE_LIST.txt'), '\n'.join(names)+'\n')
    files = sorted(files+[b.out/'FILE_LIST.txt'])
    rows = [dict(path=str(p.relative_to(b.out)), bytes=p.stat().st_size, sha256=digest(p),
                 source=b.origins.get(str(p.relative_to(b.out)), str(HERE)+' [generated; input source hashes in PROVENANCE.json]')) for p in files]
    csv_write(b.out/'MANIFEST.csv', rows)
    archive = b.out.with_suffix('.zip')
    temporary = archive.with_suffix('.zip.building')
    require(not archive.exists() and not temporary.exists() and not archive.with_suffix('.zip.sha256').exists(), 'Archive destination exists')
    with zipfile.ZipFile(temporary, 'x', zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as z:
        for p in sorted(b.out.rglob('*')):
            if p.is_file(): z.write(p, str(Path(b.out.name)/p.relative_to(b.out)))
    with zipfile.ZipFile(temporary) as z:
        require(z.testzip() is None, 'ZIP CRC validation failed')
        require(len(z.namelist()) == len(names), 'ZIP member count differs')
    temporary.rename(archive)
    sha = digest(archive)
    with archive.with_suffix('.zip.sha256').open('x', encoding='utf-8') as f:
        f.write(sha+'  '+archive.name+'\n')
    print('[RELEASE] COMPLETE', archive, flush=True)
    print('Bytes:', archive.stat().st_size, '| MiB:', round(archive.stat().st_size/1024**2, 2), flush=True)
    print('SHA256:', sha, flush=True)
    print('Files:', len(names), '| Complete list:', b.out/'FILE_LIST.txt', flush=True)
    for name in names:
        print(name, flush=True)
