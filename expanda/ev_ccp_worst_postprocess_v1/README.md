# EV / CCP / scenario-based worst-case comparison

只使用已完成的54份最终前沿：S2、S0、S7各2个development instances × 3 seeds × 3 formulations。
不调用搜索、标签采集或训练入口，不修改已有模型、结果或场景。

在41的expanda目录执行：

```bash
bash ev_ccp_worst_postprocess_v1/launch.sh
```

预检而不复评：`python3 -B ev_ccp_worst_postprocess_v1/run.py --check-only`。
输出写到新的 `results/ev_ccp_worst_1000_时间戳/`，原文件均保留。
脚本不依赖整个27组最终报告，但逐一要求a80_80_80和a100_100_100的18次搜索完整。

2026-12-04：`launch.sh`默认使用`--hv-only`，只输出用户最新指定的HV比较，不做路径分析。
先完整核对54份运行配置的实例摘要、算法种子，以及六个实例的原场景数组和归一化界值，任何不一致立即停止。
`INPUT_PAIRING_CHECK.csv`和`SCENARIO_AND_BOUNDS_CHECK.csv`保存核对明细。
主要结果为`PER_RUN_HV.csv`（54行）、`SUMMARY.csv`（9行）、`PAIRED_HV.csv`（36行）和`REPORT.txt`。
“超过EV”单列严格条件HV_method>HV_EV的次数；另列此前采用的绝对差>0.01的胜次，不混用两者。

## 数据和统计口径

- EV复用 `results/ev/` 的最终前沿、原始1000场景数组和原搜索时间。
- CCP和worst-case分别读取置信水平实验的a80_80_80、a100_100_100已有最终前沿。
- 逐实例读取EV PLAN中记录的原主实验fresh_1000数组，核对文件哈希和场景digest。不生成场景，不截取5000场景。
- EV原始目标数组按SHA-256核对后复用；CCP读取原主实验fresh_1000评价包中已保存的means和quantiles，不重新评价。仅对不在以上两种缓存中的worst-case方案做1000场景复评。
- 所有最终方案保留；按方案的3个目标各自第800小值计算HV，另对各目标场景均值计算HV。
- 原主实验（含Standard NSGA-II）Section 6.4的逐实例边界保持固定，路径由EV PLAN.bounds_source读取。EV/worst-case不加入重定界。
- 不截断超界点，另列低于下界、超过上界、超过参考点的方案数。参考点(1.1,1.1,1.1)，HV除以1.331。
- EV两种HV及CCP第80百分位HV必须复现原值（绝对误差<=1e-10），否则立即停止。
- ΔHV相对同实例同种子的EV计算，先平均种子，再平均实例。胜次采用绝对归一化HV差>0.01，平局为绝对差<=0.01。
- 搜索时间照录RUN_COMPLETE.optimisation_seconds；不含本次复评或离线训练。EV额外收敛记录耗时单列，不据历史墙钟时间推断算法运算复杂度。
- 输出前沿各目标的最小复评值及配对变化。三个最小值可以来自不同方案，不能当作一个共同方案或HV的贡献分解。
- 路径解释使用共同1000场景第80百分位下的最小成本/最小完成时间方案，逐目标分别选取，平局依次按三个目标和决策ID确定。ROUTE_METRICS保留各运输方式TEU-km比例、口岸量、拆分比例等；SELECTED_PLANS保留路径和份额。此选择仅用于事后描述，不作为独立测试集上的选优保证。

## 输出

`PER_RUN.csv`、`PER_SOLUTION_OBJECTIVES.csv`、`SUMMARY.csv`、`PAIRED_HV.csv`、
`PAIRED_OBJECTIVE_MINIMA.csv`、`OBJECTIVE_MINIMA_SUMMARY.csv`、
`ROUTE_METRICS.csv`、`ROUTE_SUMMARY.csv`、`SELECTED_PLANS.json`、
`SOURCE_HV_CHECK.csv`、`SOURCE_FILES.json`、`BOUNDS.json`、`Table_12.tex`、`REPORT.txt`。

`new_evaluations/`仅保存缺失的1000场景逐解目标数组；原EV数组不复制。
PER_SOLUTION_OBJECTIVES和目标最小值表中的排放单位为t，原始数组排放单位为g CO2；成本USD、时间h。
只有`COMPLETE.json`和STATUS.completed=true才表示整轮完成。`--check-only`不生成完成标记。

本地验证仅覆盖代码语法、统计计算和读取协议；服务器的54份原始数据、复评一致性及最终数值必须在41实际通过后才能声称完成。
