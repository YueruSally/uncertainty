# 完整训练与实验仓库

这是完整训练流程的发布包。它保留监督数据采集、监督训练、PPO 微调、搜索、最终解复评和统计程序，以及这些流程实际读取的数据、实例、模型和校验记录。`repository/` 是展开的源码目录，不需要解开另一个源码 ZIP。

## 与此前精简发布包的区别

- 此包保留 `collection.work`、`training.fit`、`bridge.fit_independent` 等训练函数及训练入口，没有为了减小体积删掉它们。
- 包含全部 54 个训练实例、18 个验证实例、开发/泛化评价实例、两个网络的数据和冻结路径库；同时包含原流程必需的来源计划、哈希记录、预处理参数和模型权重。
- 主实验默认三个目标均为 α=0.8。包含标准 NSGA-II、改进版 NSGA-II、I/C/M 启发式与学习组件、独立/共享 SL、PPO、随机替换和零阈值消融。
- 包含 S0/S7/S10 网络规模实验、S0 CV 敏感性实验，以及 27 种置信水平组合的完整程序。**置信水平组合的未完成结果没有伪装为完成结果**；运行 `confidence` 才会继续生成新实验。
- 为保证可独立训练，此包不应用“模型超过 200 MB 就省略”的精简规则。必需的大模型和数据必须实际在包内，否则打包停止。

## 目录

| 路径 | 内容 |
|---|---|
| `repository/expanda/` | 原始程序和配置，计算逻辑保持原文件字节不变 |
| `repository/expanda/formal_icm_s0_v1/` | 冻结求解器、数据、特征与组件底层代码 |
| `repository/expanda/alpha08_main_v1/` | 新 P80 标签采集、共享/独立 SL、PPO、全部正式搜索和复评 |
| `repository/expanda/standard_nsga2_alpha08_v1/` | 标准 NSGA-II 及共同边界比较 |
| `repository/expanda/network_scale_p80_v1/`、`network_standard_p80_v1/` | 两个网络的三种方法 |
| `repository/expanda/cv_sensitivity_s0_p80_v1/`、`sensitivity_phase2_v1/` | CV 与置信水平组合实验 |
| `repository/expanda/transformer_ppo_runs/diagnostics/` | 必需的训练数据、实例、冻结模型、原始已完成结果及来源依赖 |
| `external/` | 位于原仓库之外、但被程序引用的项目文件；按绝对路径映射到容器 |
| `results/main_alpha08/`、`results/network/` | 已完成实验的正式表格、共同边界和逐运行 HV |
| `results/cv/` | 若源实验已完整结束，收录其现有结果表 |
| `run.py` | 新电脑的统一入口 |
| `Dockerfile`、`requirements.lock.txt` | Linux/Python 环境及源机器实际安装的依赖版本 |
| `REPOSITORY.json`、`ENVIRONMENT.json` | 原代码 commit、路径、环境与实验范围 |
| `MANIFEST.csv`、`SOURCE_FILES.csv` | 包内文件大小/哈希，以及来源文件/复制原因 |
| `FILE_LIST.txt` | 完整文件清单，无需在终端打印成千上万行 |
| `ARCHIVAL_REFERENCE_NOTES.csv` | 旧归档记录中的历史引用差异；不替代当前入口的严格依赖检查 |
| `preflight_checks/` | 打包时只读检查的记录，不是新实验结果 |

旧训练入口中存在绝对路径和不可更改的来源哈希。容器在内部恢复这些路径，因而无需连接原服务器、登录 41 或单独复制其他项目文件。程序和数据仍可直接阅读、审查和修改；**建议通过统一入口运行，直接在 macOS 上执行旧 Linux 脚本不属于此包验证的运行方式**。

本包创建一份新的 Git 源码快照，记录 `source_commit` 和 `snapshot_commit`。它不包含原 Git 仓库的完整提交历史；该历史不参与训练或求解。

## 安装与检查

需要 Python 3、Docker，以及首次构建时下载 Python 镜像和依赖的网络连接。Linux、Windows 的 Docker Desktop/WSL2、macOS Docker Desktop 均可作为宿主；容器固定为 Linux amd64 / Python 3.10.9。Apple Silicon 会使用 amd64 模拟，耗时不能按 41 的速度外推。安装依赖只发生在容器里。

在解压后的本目录执行：

```bash
python3 run.py verify
python3 run.py build
python3 run.py check
```

- `verify` 校验包内文件，不启动实验。
- `build` 安装锁定的实际依赖版本，不启动实验。
- `check` 在容器内核对全部文件、导入训练/求解/复评模块、加载选中模型，并执行原流程的只读准备检查。只在新临时目录写检查记录，不采集标签、不训练、不搜索、不重新评价方案。
- 打包器只通过源码/输入/语法/ZIP 检查时，会明确记录 `container_execution_checked=false`；不能把它当成在新电脑上已经完成了 `check` 或长实验。

## 从头完成训练和全部当前实验

```bash
python3 run.py all --workers 2
```

此命令会执行长实验，顺序为：P80 主实验（重新采集标签 → 共享/独立监督训练 → PPO → 正式搜索 → 复评）、标准 NSGA-II、网络两种网络三种方法、共同边界正式表、CV、置信水平组合。不会复用原模型来冒充“从头训练”。

也可以分阶段运行，默认共同写入本目录 `work/reproduction/`：

```bash
python3 run.py main --workers 2
python3 run.py standard
python3 run.py network --workers 2
python3 run.py report
python3 run.py cv --workers 2
python3 run.py confidence --workers 2
```

`main` 中完整监督流程包括 72 条 C/M 采集搜索和 72 组初始化采集、共享与独立监督、验证选择、PPO 配对训练与验证，再运行 810 次正式搜索。`standard` 新增 81 次。网络实验新跑 72+36 次；CV 第二阶段新跑 96 次。置信水平实验只用共享 SL，(0.8,0.8,0.8) 复用该工作目录的基准模型和结果，另外 26 种组合重新采集、训练和搜索；先处理三种等水平组合，再处理其余组合。它可能远比主实验耗时，程序不会声称几分钟能完成。

如果只想利用包内现成的 P80 模型与结果，独立做后续实验，必须明确加参数：

```bash
python3 run.py network --reference-parent --workers 2
python3 run.py report --reference-parent
python3 run.py cv --reference-parent --workers 2
python3 run.py confidence --reference-parent --workers 2
```

`--reference-parent` 的意义是使用包内完成的基准，不是连接服务器。`report` 优先读取本工作目录中新完成的实验；缺少某项时，仅在显式指定此参数后才读取包内对应基准，并在新报告中记录来源。

各次从头复现可用独立目录：`--work /你的路径/run_02`。已有输出默认拒绝覆盖；确认要恢复同一轮时加 `--resume`。恢复会执行原来的任务/文件哈希检查。重新训练后的选中阈值如果与既定敏感性协议要求不符，原检查会停止报告，不会自动改门控来强行继续。

## 进度与输出

```bash
python3 run.py status
```

需要持续观察时，在另一个终端运行（Ctrl+C 仅退出观察）：

```bash
python3 -u -c 'import subprocess,time; exec("while True:\n subprocess.run([\"python3\",\"run.py\",\"status\"])\n time.sleep(10)")'
```

实际任务日志、`STATUS.json`、数据和模型均在 `work/reproduction/<阶段>/`。正式主实验及网络共同边界表在 `work/reproduction/reports/release/results/`。网络底层脚本自身生成的按网络分界诊断报告不是跨网络比较的正式表；统一用 `report` 的结果。时间受 CPU、容器资源和并发影响；源机器历史运行秒数不会替代新运行时间。

## 统计与随机数口径

1. 搜索种群为 250，方案评价预算上限 5,000；保留原停止规则，实际可能为 4,999 或 5,000。每次只采用搜索结束时的最终可行非支配解，保存每批货的路径和份额。
2. 表中的 100、1,000、5,000 是独立复评场景数，不是搜索检查点。优化使用的 100 个场景不参与这些三组独立复评；三组也采用不同固定种子。同一实例下所有方法和搜索种子共用对应场景。
3. 主实验三个目标均取 P80，即排序后的第 80、800、4,000 小值。主实验边界按实例合并所有方法、种子、三组场景确定。
4. 正式网络表按配置合并两个网络、三种方法、全部实例/种子和三组复评结果确定共同边界；配对大小网络共有弧和口岸的随机实现逐项校验。
5. 参考点为归一化后的 (1.1,1.1,1.1)，HV 除以 1.331。正式 `results/` 和 `report` 的 W/T/L 使用这个归一化 HV 绝对差容差 0.01：大于 0.01 为胜，小于 -0.01 为负，其余为平。旧来源记录仍按原样归档，不改写成新口径。
6. 同实例同种子配对，先种子平均，再实例平均，再配置等权平均。95% 区间采用配置固定、配置内重抽实例、实例内重抽配对种子的 50,000 次层级 bootstrap；直接与旧固定实例区间混用是不正确的。
7. 开发集种子为 993001、993002、993003；泛化种子直接读取保存的计划，不改为开发种子。训练成员 seed=991001。各实例的优化 `ccp100_seed`、复评种子和 PPO 种子完整记录在包内及新输出的 `PLAN.json`、`INPUTS.json`、场景元数据中。

## 原件保护和完整性边界

构建 ZIP 只读取源项目，并在新目录复制。宿主运行入口只把新 `work/` 挂载为输出，包内旧实验、旧权重和源服务器文件不会被覆盖。不要同时对同一个工作目录启动同一种实验；原程序还会检查活动锁。

必需文件缺失、来源哈希不符或仍在变化时，打包程序写 `BUILD_FAILED.json` / `MISSING_OR_CHANGED.csv` 并停止，不交付一个标为完整的 ZIP。当前训练、CV、置信水平和报告入口的原始准备检查必须全部通过，选中 P80 模型的权重也必须逐项通过哈希校验。旧归档记录可能引用已淘汰的版本；这类不被当前入口读取的历史引用单独列入 `ARCHIVAL_REFERENCE_NOTES.csv`，不冒充原历史版本，也不因此跳过当前入口的检查。

普通测试、缓存、无关日志不会主动收录；如果原冻结计划把某个文件列为运行必需依赖，则保留该文件并在 `SOURCE_FILES.csv` 中记录原因，避免删掉后原校验无法通过。

置信水平实验的程序完备与结果完成是两件事。包内 `REPOSITORY.json` 明确记录未收录完整 27 组合结果；同样，文件校验或成功导入不能代替完整训练/搜索结果的验证。
