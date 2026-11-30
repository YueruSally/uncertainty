# 发布包更新：置信水平程序与用户提供的α＝0.8表格

本更新没有新增任何实验。原Desktop下载包、源码、模型和结果均保留未改。

- **置信水平组合实验（0.5/0.8/1）仅包含程序，不包含未完成结果或新模型。** 入口和数据前提见code/CONFIDENCE_README.md。
- **α＝0.8已完成主实验**：results/main_alpha08/中四张表按用户2026-11-30截图整理。Excel包含四表及核对页。
- **截图数据与原逐运行记录存在差异**：该层明确标为用户提供版本；不能声明已按0.01容差统一核验。原报告和逐运行数据完整保存在source_records/，没有修改。
- **网络结果**：沿用原发布包共同边界结果，本更新未更改。

主实验配置中的alpha=(0.8,0.8,0.8)表示已完成主实验；100/1000/5000表示独立复评场景数。
置信水平组合实验中.8基准复用该主实验，不代表整个27组合已经完成。
原报告的W/T/L为归一化HV绝对差容差0.01；用户截图中的W/T/L尚未确认同一口径，详见差异表。

下面保留原发布包的复现说明。其results/main_alpha08/原报告路径在本更新中移至results/main_alpha08/source_records/。
原PROVENANCE.json记录原包来源；UPDATE_PROVENANCE.json记录本次复制与用户转录。MANIFEST.csv覆盖本包实际文件。

---
# P80 final-front release — 2026-11-30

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

## 版本与未打包数据来源

- 发布构建commit：`f28ee3d5cc8040d6a8f9f32f046e1814682553fd`
- main 原实验commit：`f370f285add8f493b3e152ae36ce9e69c426a269`
- main_standard 原实验commit：`1d0917b31ea7b4b19cd5106a9068cbb136c32f80`
- network 原实验commit：`b181c85907b1cc9833ff5776a083f8695c6fbf88`
- network_standard 原实验commit：`86918afbef882a77e23c30a3581371ad4d7bd4cc`

下列文件仍保留在41；可在VS Code Remote SSH文件栏访问这些准确路径并下载。大模型按标注的相对路径放回包内；逐场景数据可选，报告重算只需随包P80数据。

- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S0-001/scenarios/fresh_100.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S0-001/scenarios/fresh_1000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S0-001/scenarios/fresh_5000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S0-002/scenarios/fresh_100.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S0-002/scenarios/fresh_1000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S0-002/scenarios/fresh_5000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S1-001/scenarios/fresh_100.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S1-001/scenarios/fresh_1000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S1-001/scenarios/fresh_5000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S1-002/scenarios/fresh_100.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S1-002/scenarios/fresh_1000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S1-002/scenarios/fresh_5000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S2-001/scenarios/fresh_100.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S2-001/scenarios/fresh_1000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S2-001/scenarios/fresh_5000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S2-002/scenarios/fresh_100.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S2-002/scenarios/fresh_1000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S2-002/scenarios/fresh_5000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S3-001/scenarios/fresh_100.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S3-001/scenarios/fresh_1000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S3-001/scenarios/fresh_5000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S3-002/scenarios/fresh_100.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S3-002/scenarios/fresh_1000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S3-002/scenarios/fresh_5000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S4-001/scenarios/fresh_100.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S4-001/scenarios/fresh_1000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S4-001/scenarios/fresh_5000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S4-002/scenarios/fresh_100.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S4-002/scenarios/fresh_1000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S4-002/scenarios/fresh_5000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S5-001/scenarios/fresh_100.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S5-001/scenarios/fresh_1000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S5-001/scenarios/fresh_5000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S5-002/scenarios/fresh_100.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S5-002/scenarios/fresh_1000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S5-002/scenarios/fresh_5000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S6-001/scenarios/fresh_100.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S6-001/scenarios/fresh_1000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S6-001/scenarios/fresh_5000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S6-002/scenarios/fresh_100.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S6-002/scenarios/fresh_1000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S6-002/scenarios/fresh_5000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S7-001/scenarios/fresh_100.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S7-001/scenarios/fresh_1000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S7-001/scenarios/fresh_5000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S7-002/scenarios/fresh_100.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S7-002/scenarios/fresh_1000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S7-002/scenarios/fresh_5000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S8-001/scenarios/fresh_100.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S8-001/scenarios/fresh_1000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S8-001/scenarios/fresh_5000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S8-002/scenarios/fresh_100.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S8-002/scenarios/fresh_1000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5/joint-confirm-S8-002/scenarios/fresh_5000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table6/single-large-S10-001/scenarios/fresh_100.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table6/single-large-S10-001/scenarios/fresh_1000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table6/single-large-S10-001/scenarios/fresh_5000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table6/single-large-S10-002/scenarios/fresh_100.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table6/single-large-S10-002/scenarios/fresh_1000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table6/single-large-S10-002/scenarios/fresh_5000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table6/single-large-S10-003/scenarios/fresh_100.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table6/single-large-S10-003/scenarios/fresh_1000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table6/single-large-S10-003/scenarios/fresh_5000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table6/single-large-S11-001/scenarios/fresh_100.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table6/single-large-S11-001/scenarios/fresh_1000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table6/single-large-S11-001/scenarios/fresh_5000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table6/single-large-S11-002/scenarios/fresh_100.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table6/single-large-S11-002/scenarios/fresh_1000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table6/single-large-S11-002/scenarios/fresh_5000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table6/single-large-S11-003/scenarios/fresh_100.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table6/single-large-S11-003/scenarios/fresh_1000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table6/single-large-S11-003/scenarios/fresh_5000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table6/single-large-S9-001/scenarios/fresh_100.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table6/single-large-S9-001/scenarios/fresh_1000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table6/single-large-S9-001/scenarios/fresh_5000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table6/single-large-S9-002/scenarios/fresh_100.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table6/single-large-S9-002/scenarios/fresh_1000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table6/single-large-S9-002/scenarios/fresh_5000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table6/single-large-S9-003/scenarios/fresh_100.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table6/single-large-S9-003/scenarios/fresh_1000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table6/single-large-S9-003/scenarios/fresh_5000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_network_scale_s0_s7_s10_v1/oos/instances/network-p80-S0-001-small/scenarios/fresh_100.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_network_scale_s0_s7_s10_v1/oos/instances/network-p80-S0-001-small/scenarios/fresh_1000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_network_scale_s0_s7_s10_v1/oos/instances/network-p80-S0-001-small/scenarios/fresh_5000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_network_scale_s0_s7_s10_v1/oos/instances/network-p80-S0-001-large/scenarios/fresh_100.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_network_scale_s0_s7_s10_v1/oos/instances/network-p80-S0-001-large/scenarios/fresh_1000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_network_scale_s0_s7_s10_v1/oos/instances/network-p80-S0-001-large/scenarios/fresh_5000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_network_scale_s0_s7_s10_v1/oos/instances/network-p80-S0-002-small/scenarios/fresh_100.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_network_scale_s0_s7_s10_v1/oos/instances/network-p80-S0-002-small/scenarios/fresh_1000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_network_scale_s0_s7_s10_v1/oos/instances/network-p80-S0-002-small/scenarios/fresh_5000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_network_scale_s0_s7_s10_v1/oos/instances/network-p80-S0-002-large/scenarios/fresh_100.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_network_scale_s0_s7_s10_v1/oos/instances/network-p80-S0-002-large/scenarios/fresh_1000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_network_scale_s0_s7_s10_v1/oos/instances/network-p80-S0-002-large/scenarios/fresh_5000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_network_scale_s0_s7_s10_v1/oos/instances/network-p80-S7-001-small/scenarios/fresh_100.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_network_scale_s0_s7_s10_v1/oos/instances/network-p80-S7-001-small/scenarios/fresh_1000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_network_scale_s0_s7_s10_v1/oos/instances/network-p80-S7-001-small/scenarios/fresh_5000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_network_scale_s0_s7_s10_v1/oos/instances/network-p80-S7-001-large/scenarios/fresh_100.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_network_scale_s0_s7_s10_v1/oos/instances/network-p80-S7-001-large/scenarios/fresh_1000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_network_scale_s0_s7_s10_v1/oos/instances/network-p80-S7-001-large/scenarios/fresh_5000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_network_scale_s0_s7_s10_v1/oos/instances/network-p80-S7-002-small/scenarios/fresh_100.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_network_scale_s0_s7_s10_v1/oos/instances/network-p80-S7-002-small/scenarios/fresh_1000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_network_scale_s0_s7_s10_v1/oos/instances/network-p80-S7-002-small/scenarios/fresh_5000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_network_scale_s0_s7_s10_v1/oos/instances/network-p80-S7-002-large/scenarios/fresh_100.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_network_scale_s0_s7_s10_v1/oos/instances/network-p80-S7-002-large/scenarios/fresh_1000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_network_scale_s0_s7_s10_v1/oos/instances/network-p80-S7-002-large/scenarios/fresh_5000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_network_scale_s0_s7_s10_v1/oos/instances/network-p80-S10-001-small/scenarios/fresh_100.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_network_scale_s0_s7_s10_v1/oos/instances/network-p80-S10-001-small/scenarios/fresh_1000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_network_scale_s0_s7_s10_v1/oos/instances/network-p80-S10-001-small/scenarios/fresh_5000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_network_scale_s0_s7_s10_v1/oos/instances/network-p80-S10-001-large/scenarios/fresh_100.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_network_scale_s0_s7_s10_v1/oos/instances/network-p80-S10-001-large/scenarios/fresh_1000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_network_scale_s0_s7_s10_v1/oos/instances/network-p80-S10-001-large/scenarios/fresh_5000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_network_scale_s0_s7_s10_v1/oos/instances/network-p80-S10-002-small/scenarios/fresh_100.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_network_scale_s0_s7_s10_v1/oos/instances/network-p80-S10-002-small/scenarios/fresh_1000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_network_scale_s0_s7_s10_v1/oos/instances/network-p80-S10-002-small/scenarios/fresh_5000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_network_scale_s0_s7_s10_v1/oos/instances/network-p80-S10-002-large/scenarios/fresh_100.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_network_scale_s0_s7_s10_v1/oos/instances/network-p80-S10-002-large/scenarios/fresh_1000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_network_scale_s0_s7_s10_v1/oos/instances/network-p80-S10-002-large/scenarios/fresh_5000.npz`：Raw scenario arrays omitted; seeds, exact digest, sampler and regeneration command included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos`：Raw per-scenario objective chunks/logs omitted; compact final decisions and P80 arrays included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_standard_nsga2_alpha08_v1/oos`：Raw per-scenario objective chunks/logs omitted; compact final decisions and P80 arrays included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_network_scale_s0_s7_s10_v1/oos`：Raw per-scenario objective chunks/logs omitted; compact final decisions and P80 arrays included
- `/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_standard_nsga2_network_scale_p80_v1/oos`：Raw per-scenario objective chunks/logs omitted; compact final decisions and P80 arrays included
