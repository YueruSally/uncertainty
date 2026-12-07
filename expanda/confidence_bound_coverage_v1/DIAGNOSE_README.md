# 已有 5,000 情景的后续诊断

`diagnose.py` 只读取已有 NPZ、JSON、CSV，进行数组统计和哈希核对。
它不导入求解器、情景生成器或评价器，不训练、不优化、不重新评价方案。
输出放在新的 `analysis_check/pooled/coverage_diagnostics_5000_<UTC>/`，并生成同名 ZIP。

## 输入

- 置信水平实验的原始 `PLAN.json`、最终前沿、批次资料及已完成的评价包。
- 已有覆盖率结果 `bound_coverage_5000_20261207T115642630347Z/PER_PLAN.csv`。
- 同目录 `EXPECTED_FRONTS.csv`（54 份对称组合前沿的来源与 SHA-256）。
- 各方案原始 5,000 情景目标值、批次到达时间和已有运输方式统计。

输入文件缺失、哈希不符或统计与已有指标不符时停止，不回退到重新评价。
`--coverage` 可以指定之前覆盖率结果的实际目录；其余输入默认指向服务器 41。

## 分析

1. 每次运行取原优化 makespan bound 最小的方案；并列选择与之前覆盖率分析完全一致。
2. 对全 0.8 与全 1 的 36 个方案，按实例与种子形成 18 对。
3. 从批次最后到达时间计算正延误、迟到批次数、准时批次比例及所有批次同时准时的情景比例。
4. 比较保存的路径及 TEU 份额，读取原有各方式 TEU-km 比例，不重新模拟路线。
5. 对 S2 三种对称组合的全部最终方案统计精确 `<`、`==`、`<=` bound 比例。
6. 核对另外两组的 36 份前沿已完成同组 5,000 情景复评，并照录已有计时。不运行计时实验。

## 输出

- `report.md`：定义、18 对结果、路线差异、额外组合复评状态及 S2 相等值分析。
- `SELECTED_PER_RUN.csv` / `PAIRED_RUNS.csv`：36 个方案和 18 对指标。
- `BATCH_DELAYS.csv` / `BATCH_PAIRED.csv`：逐批期限、到达、正延误和迟到概率。
- `SELECTED_ALLOCATIONS.csv` / `ROUTE_DIFFS.csv` / `ROUTE_PAIR_SUMMARY.csv`：路径与方式对比。
- `S2_EQUALITY_PER_PLAN.csv` / `S2_EQUALITY_PER_RUN.csv` / `S2_EQUALITY_SUMMARY.csv`：精确相等值统计。
- `EXISTING_EXTRA_EVALUATIONS.csv`：两组现成复评数据、共同情景证明及原计时来源。
- `SOURCE_MANIFEST.csv`：读入文件的准确路径、大小、SHA-256。
- `COMPLETE.json`：全部检查通过后才生成。失败写入新目录的 `FAILED.json`。

所有原始输入只读；每次调用创建新目录。生成的 ZIP 只含报告、表格及诊断脚本，不包含大型原始数组。

本机检查已验证数组算术、36 份真实前沿的代表方案选择与路径读取、额外两组的 18+18 份完整前沿清单。
本机没有服务器原始 NPZ；没有用模拟数据产生实验统计或报告。
