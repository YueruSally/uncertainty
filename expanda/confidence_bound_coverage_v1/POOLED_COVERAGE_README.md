# 27组已有 fresh_5000 数据：9对合并的覆盖率和准时率变化

只读计算，不导入或调用评价器、优化器、训练程序，不生成情景。需要 Python 3 和 NumPy。

## 运行

在41的 `expanda` 目录运行：

```bash
python3 -B -u confidence_bound_coverage_v1/pooled_coverage.py
```

默认输入是 `transformer_ppo_runs/diagnostics/ccp_confidence_grid_shared_sl_phase2_v1`。
默认输出新建在 `analysis_check/pooled/coverage_pooled54_<UTC时间>/`，并生成同名ZIP。
也可以将 `pooled_coverage.py`、`analyze.py`、`EXPECTED_POOLED_FRONTS.csv` 放到同一新目录执行。
`--out` 必须指定不存在的目录；旧输出不会覆盖。缺少任何来源或核对失败即停止，不补数。

## 数据与口径

- 27组合×3配置×2实例×3种子，共486份最终前沿；S2、S0、S7各10、20、30批。
- 按用户的486前沿归档锁定全部前沿、运行元数据、配置的原路径和SHA-256。
- 核对各组合的 `VARIANT_COMPLETE.json`、`EVALUATION.json`、原始NPZ及其metadata。
  同一实例各组合和种子必须共用fresh_5000，原100优化情景亦核对一致。
- 覆盖率逐方案计数：5,000次实际目标值不超过原计划bound的比例，不加容差。
- 整批准时率：整个批次按期到达的批次–情景对占全部批次–情景对的比例，批次等权。
  从已存到达数组重新计数，并核对原metadata；不是所有批次同时准时的概率。
- 三种统计对象：运行内所有前沿方案指标的中位数、最小原完工时间bound方案、最小原成本bound方案。
  极值并列时依次按精确决策哈希、source_solution_id、原前沿行号选取；与已有覆盖率报告一致。
- 每格只改变一个alpha（0.5或1，对比0.8），另两alpha组成9种匹配背景。
  每背景2实例×3种子配对，共54个差；差为目标组减参照组，单位百分点。
- 报告54差的中位数和[第25,第75百分位]，以及各实例27差的中位数和IQR。
  分位数采用Hyndman–Fan type 7线性插值；不是置信区间。
- 覆盖率、准时率保留整数计数和共同分母。先在整数计数上做运行内中位数和相减，
  避免浮点舍入造成虚假的准时率下降；下降计数严格使用差<0，相等另计。
- 原基准那一对的6差中位数，与其余8对的6差中位数[min,max]相比。
  严格低于/高于范围才是outside，等于端点算within。
- 54差共享算例、种子和部分参照，不是54个独立算例。合并9对不消除原全0.8训练选择流程差异。

## 最大值的区分力

使用**原100优化情景的时间bound**，不使用fresh_5000的最大值来替代。
alpha_T=0.8和1各9组合×18运行，共324前沿。

每份前沿报告N方案数、U不同bound数、U/N、并列方案数及占比、(N-U)/N、最大并列组、最小bound并列组、不同决策数。
不同bound按存储浮点数精确相等计数，不先四舍五入。
“并列方案占比”指其bound在该前沿出现至少两次的全部方案数/N，不是(N-U)/N。
另列所有不同时间bound的频数、每组合6运行汇总和每配置54运行汇总，以及相同另外两alpha、实例、种子匹配的差。

## 输出

| 文件 | 内容 |
| --- | --- |
| `report.md` | 统计定义、三种对象的全格子结果、基准检查数量、时间bound区分力和证据范围 |
| `PER_PLAN_COUNTS.csv` | 每个最终方案的原bound、四项整数计数/分母、原始来源路径 |
| `PER_RUN_METRICS.csv` | 486运行×3对象=1458行，每项百分数及精确计数表达 |
| `PAIRED_CHANGES_2916.csv` | 3对象×3配置×3被改alpha×2水平×54配对；每行含4指标 |
| `POOLED_SUMMARY.csv` | 54行；每行4指标的中位数/IQR及准时率下降/相等对数 |
| `INSTANCE_SUMMARY.csv` | 按实例分开的108行，每格27对 |
| `NINE_PAIR_SUMMARIES.csv` | 各格子9背景逐对统计，486行 |
| `BASELINE_PAIR_CHECKS.csv` | 全部216指标格子的原基准对位置和其他8对范围 |
| `TABLE_POOLED_*.csv/.tex` | 三种对象的汇总表 |
| `TABLE_INSTANCES_*.tex` | 实例001/002的中位数 |
| `TABLE_BASELINE_CHECKS_*.tex` | 全部格子的原基准范围检查 |
| `TIME_BOUND_*.csv` | 324前沿、不同取值频数、组合/配置汇总及162配对差 |
| `TABLE_TIME_BOUND_*.tex` | 时间bound区分力的配置和组合表 |
| `EVALUATED_VARIANTS_27.csv` | 27组复评完整性核对 |
| `SOURCE_MANIFEST.csv` | 所有读入文件的原路径、大小、SHA-256和mtime |
| `EXPECTED_POOLED_FRONTS.csv` | 已锁定的486份前沿来源 |
| `COMPLETE.json` | 全部统计成功后才写入；失败时为FAILED.json |

LaTeX表使用 `booktabs` 和 `longtable`；完整统计精度保存在CSV，表格显示两位小数。
原始数组只读取，不复制到输出ZIP。

## 本机仅计算第3项

```bash
python3 -B pooled_coverage.py --archive /path/confidence_final_fronts_486.zip --out /path/new_output
```

该归档不含27组fresh_5000原始数组，归档模式只产生第3项真实结果及来源清单。
它写 `STATUS.json` 明确第1、2项未完成，不伪造覆盖率或准时率表。
