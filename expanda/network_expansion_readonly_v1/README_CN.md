# 网络扩大效果：共同边界下的只读重算

本入口只读已完成的 `ccp_alpha08_network_scale_s0_s7_s10_v1`；不搜索、不训练、不生成场景、不调用方案评价函数，不修改原模型、参数或结果。新增报告写入 diagnostics 下新的带时间戳目录。

## 口径

- 原 `network_scale_p80_v1/network_report.py` 按网络×配置，合并 Base/SL、全部种子和三种复评场景数定界。基础 NSGA-II 扩展报告也仍按网络×配置定界。这些旧 HV 不能直接跨网络比较。
- 新报告仅用 SL：S0/S7/S10（20/30/50 批），每配置合并小/大网络、两实例、三个种子的全部最终解，在已存 fresh_5000 上的 P80 目标值确定一组边界。所有已存最终解保留；复评后被支配点自然不贡献 HV。
- 按原顺序统计量定义 P80（5000 场景中第4000小）。本脚本读取已经计算的 P80，不重新评价。用原 exact_hv_3d，参考点 (1.1,1.1,1.1)，除以1.331。
- 每个实例独立生成场景；同一实例的两个网络共有弧/口岸的5000个实现逐项精确相等。检查数组、键、事件映射、均值、哈希和种子；不只比较种子。
- 货物数据逐字段比较；不确定性配置除 `sampling_diagnostics` 外所有字段严格比较。该字段由原 `episode.py::_scenario_sampling_diagnostics` 汇总全网络实际抽样的样本数、均值、CV和最大值；大小网络弧数不同，统计值不要求相等。原诊断值不改写，差异另存 `PAIR_INPUT_CHECKS.json`。CV、封顶、均值来源或任何其他配置字段不同仍停止，共有场景数组不同也仍停止。
- 配对百分比为 `100*(large-small)/small`，先对三个种子平均，再对两个实例平均。95%区间沿用原层级 bootstrap：配置固定，重抽实例，再实例内重抽配对种子，50000次。小网络HV为零则停止，不删除配对或添加分母偏移。
- 每个大网络SL搜索前沿选一个折中方案：按原100优化场景上的P80目标值，前沿内逐目标范围归一化，等权理想点欧氏距离最小；并列按成本、时间、排放、exact ID 排序，与既有 own_selection 相同。
- 新增弧定义为大网络有、小网络没有的有向 `(起点,终点,运输方式)`，包括旧节点之间新增弧。每份分配货物即使经过多条新增弧也只计一次；拆分份额按 TEU 加权。先每方案算比例，再种子/实例等权平均，不对不同运行的货量直接混池。

## 41运行

```bash
cd /home/lunet/cokt2/uncertainty-learning-components/expanda &&
git pull --ff-only origin codex/m-transformer-ppo-threeway &&
python3 -B -u network_expansion_readonly_v1/analyze.py
```

每次运行都创建独立新目录，重复运行不会覆盖。原来源未完成、决策或场景不匹配、哈希变化、旧边界下36次SL的HV不能复现时均停止，在新目录记录 STOP.json。

主要输出：

- `SUMMARY.csv` / `REPORT.txt`：三配置的共同边界HV、配对变化及95%区间、新增弧TEU占比和四句总结。
- `COMMON_CONFIGURATION_BOUNDS.json`：三组共同边界。
- `PER_RUN_HV.csv`：36个SL运行的新HV、旧HV复现误差、最终解数量、原搜索时间。
- `PAIRED_HV.csv`：18组配对明细，保留异常大/小提升。
- `SCENARIO_PAIR_CHECKS.csv`：6个实例的共有随机实现核对。
- `PAIR_INPUT_CHECKS.json` 和逐实例 `PAIR_INPUT_CHECK_*.json`：参数/货物检查及实际样本诊断差异；真正不一致时先保存明细再停止。
- `COMPROMISE_ADDED_ARCS.csv` / `COMPROMISE_ALLOCATIONS.csv`：18个折中解的来源、ID及逐批路径货量核算。
- `ADDED_ARCS.csv` / `SOURCE_MANIFEST.json` / `REPORT.json`：新增弧清单、文件哈希、代码commit和完成证明。

本机验证（全部人工构造数据；不代表实验数值）：

```bash
python3 -B network_expansion_readonly_v1/checks.py
```
