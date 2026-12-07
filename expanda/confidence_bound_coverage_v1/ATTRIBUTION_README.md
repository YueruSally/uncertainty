# 置信水平单因素归因：既有数据统计

`attribute.py` 仅依赖 Python 标准库、NumPy 和已有只读辅助模块 `analyze.py`。
不导入评价器、求解器或训练模块；不生成情景，不调用任何评价、优化或训练函数。

默认读取服务器41已完成的置信水平实验，使用新目录
`analysis_check/pooled/confidence_attribution_5000_<UTC>/`，不修改或覆盖已有文件。

## 数据核对

- `EXPECTED_ATTRIBUTION_FRONTS.csv` 固定4个组合、72份前沿及对应RUN/config文件的原路径和SHA-256，来源为用户下载的486前沿归档。
- 逐项读取27组VARIANT_COMPLETE与EVALUATION元数据，核对每组6实例包、18次运行、同一fresh_5000来源、随机种子与摘要。
- 对全0.8、仅时间升至1、仅成本升至1、全1读取现存目标数组，核对NPZ哈希、原bound及方案身份。
- 三种汇总保持原口径：运行内前沿中位数；最小原time-bound方案；最小原cost-bound方案。并列按决策哈希、方案ID、原行号选取。
- 配置内6次运行取中位数和IQR（Hyndman–Fan type 7）。配对变化为百分点，新组减全0.8；同时直接比较时间组与成本组。

## 不重新评价也能读取优化最大值

主实验已有文件
`ccp_alpha08_single_full_v1/oos/instances/Table5/<instance>/evaluations/optimization_100/*.npz`
保存 `decision_ids`、`quantiles`、`means`、`maxima`。
脚本按全0.8选中方案的决策ID读取 `maxima[:,2]`，核对原100情景摘要、对应P80和可行性。
它不把P80、平均值或最大延误当作最大完工时间，也不根据fresh_5000反推优化最大值。
αT=1两组的原time bound本身就是100情景最大值。
优化块缺失时相关字段留空并列入MISSING_DATA，不触发补算。

## 输出

- `report.md`：三项请求的统计、判读及缺失说明。
- `PER_PLAN.csv`、`PER_RUN.csv`、`COVERAGE_SUMMARY.csv`：逐方案、逐运行及三种选择汇总。
- `PAIRED_CHANGES.csv`、`PAIRED_SUMMARY.csv`：相对全0.8的配对百分点差异。
- `TIME_VS_COST_PAIRED.csv`、`ATTRIBUTION_SUMMARY.csv`：两个单因素的准时率对比。
- `OPTIMISATION_OOS_PAIRED.csv`：36对方案的100情景最大值与fresh_5000均值、P80、最大值，含准确文件和行号。
- `EVALUATED_VARIANTS_27.csv`：全部27组复评清单与来源。
- `SOURCE_MANIFEST.csv`：全部读入文件的路径、大小、SHA-256。
- `COMPLETE.json`：全部字段齐备才标记completed=true。缺优化最大值则completed=false、statistics_finished=true并明确列出缺项；哈希或身份不一致时停止并写FAILED.json。

完成后另生成同名ZIP，只含新报告、表格和脚本，不包含大型原始情景数组。
