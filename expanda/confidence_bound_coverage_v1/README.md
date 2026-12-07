# 三个对称置信水平组合的既有 5,000 情景覆盖率统计

该入口只读取已经保存的 JSON/NPZ，不导入求解器，不生成情景，不重新评价、不优化、不训练。

范围为 a50_50_50、a80_80_80、a100_100_100，S2/S0/S7 每配置两个开发实例、三个种子，共54份前沿。`EXPECTED_FRONTS.csv` 的54组前沿/运行/配置哈希来自用户下载的 `confidence_final_fronts_486_20261204T153630254863Z.zip`，用于防止计算时换入别的运行。

在41执行（Python只需已有的NumPy）：

```bash
cd /home/lunet/cokt2/uncertainty-learning-components/expanda &&
python3 -B -u confidence_bound_coverage_v1/analyze.py
```

默认输入：

`/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_confidence_grid_shared_sl_phase2_v1/`

默认新输出：

`/home/lunet/cokt2/uncertainty-learning-components/expanda/analysis_check/pooled/bound_coverage_5000_<UTC时间>/`

脚本拒绝覆盖现有输出；成功后自动生成同名ZIP，末尾打印绝对路径和三张表。只有 `COMPLETE.json` 表示全部成功；缺文件或校验不一致时写入新目录的 `FAILED.json` 并停止，不补数。

## 统计口径

- 每方案逐目标计算 `count(actual <= original_optimisation_bound) / 5000`，输出百分数，同时保留整数计数。采用原目标单位，不舍入bound，不加比较容差。
- 整批准时率直接使用已有 `ontime_percent`，定义为batch–情景对中整批按期到达的比例。
- 主表：每运行先取全部前沿方案指标的中位数，再对六个运行值报告中位数和Q25/Q75。
- 两张补充表：按原100个优化情景上的最小完工时间bound/最小成本bound选择代表方案，再汇总六次运行。并列时按决策哈希、方案ID、原行号选择，不看样本外指标；所有并列方案另外输出。
- 汇总IQR采用Hyndman–Fan type 7线性插值。原计划bound不插值：alpha=.5/.8/1分别取100值中第50/80/100小值。
- `k/101` 对应49.504950%、79.207921%、99.009901%，是固定方案、连续iid样本下的边际概率参照，不是经过相同训练样本选优后的方案保证，也不等于每次实际5,000情景覆盖率。离散点/并列值也可能使等式不再精确成立。
- 使用原 `fresh_5000`，与第6.9节 `fresh_1000` 不是同一组。

## 输出文件

- `PER_PLAN.csv`：3,507条原前沿方案记录及来源、原bound、覆盖计数/比例和准时率。
- `PER_RUN.csv`：54运行×3种取法，共162行。
- `SELECTED_PLANS.csv`、`REPRESENTATIVE_TIES.csv`：选中方案及全部最小值并列候选。
- `SUMMARY.csv`：27行完整精度汇总。
- `TABLE_front_median.csv/.tex`、`TABLE_minimum_makespan_bound.csv/.tex`、`TABLE_minimum_cost_bound.csv/.tex`：三张表，各9行，展示为中位数[Q25,Q75]。
- `SCENARIO_CHECKS.csv`、`SOURCE_MANIFEST.csv`、`THEORETICAL_REFERENCE.csv`：情景身份、来源哈希和理论定义。
- `report.md`：统计定义、完整表格、来源说明和已知训练流程差异。

## 本机验证范围

已核对真实ZIP中54份前沿及运行/配置，3,507条方案，前沿内没有重复决策。覆盖计数边界、type 7四分位数、并列选择规则通过小型算术检查；没有用这些检查数据制作实验表。

本机没有服务器NPZ，真实覆盖率尚未计算。不能把脚本准备完成当作服务器统计已完成。

代码位置：原求解器 `formal_icm_s0_v1/src/baseline_uncertainty.py:393`（顺序统计量）；`sensitivity_phase2_v1/adapter.py:9`（分目标置信水平）；`sensitivity_phase2_v1/evaluation.py:97`（既有逐方案评价记录）、`:105`（原始数组保存）；本脚本仅读取这些既有产物。
