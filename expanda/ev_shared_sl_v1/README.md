# EV 单模型共享监督实验

本目录为新入口，不修改任何原求解器、采样器、模型或结果。默认输出 `expanda/results/ev/`。
它读取已完成的27组合置信水平实验设置，重新采集 EV 标签、训练一个共享SL模型，并进行同一6实例×3种子的18次搜索。
EV 是直接把运输和口岸时长设为分布期望后评价一次，明确区别于随机场景目标平均。
原 (0.8,0.8,0.8) 和 (1,1,1) 不重跑；不做方法比较、统计检验或画图。

## 在41运行

```bash
cd /home/lunet/cokt2/uncertainty-learning-components/expanda
bash ev_shared_sl_v1/launch.sh
python3 -B ev_shared_sl_v1/monitor_ev.py --watch
```

后台入口先验证来源、完整性和设定；只有预检通过才采集/训练。任何不符都会停止并记录错误。
置信水平实验原复评使用5000场景。本次按用户要求复用其母实验同实例的完整 `fresh_1000` 数据，不从5000截取。
默认 HV 边界读取 `ccp_standard_nsga2_alpha08_v1/RESULT_LOCATION.json` 指向的 `INSTANCE_BOUNDS.json`，即含标准NSGA-II的主实验共同边界；如需显式指定另一份已确认边界，用 `entry.py --bounds 完整路径`，不可静默替代。
EV 若优于原下界，HV可能超过1；若有坐标超过参考点，其盒体不贡献HV。输出原目标及越界计数，不截断、不扩大边界。

只检查不运行：`python3 -B ev_shared_sl_v1/entry.py --prepare-only`。
恢复：重复运行启动命令；独占锁防止重复任务。任务完成文件经过哈希验证后复用；未完成任务移入新 `.incomplete-*` 目录后重做该任务，旧数据保留。
若预检在创建 PLAN.json 前失败并已产生元数据，应保留该目录，修复对齐问题后用 `--out` 指定新目录。

## 文件职责

- `preflight_ev.py`：读取原配置/版本/实例/种子/边界/1000场景，导出逐弧和逐口岸EV期望时长。
- `ev_search.py`：调用原标签采集、训练和学习引导搜索；只在新进程选择 deterministic 模式并添加只读记录。
- `ev_evaluation.py`：复现原EV目标、导出所有最终解的1000场景目标和逐批到达时间、汇总及结构。
- `entry.py`、`worker_ev.py`：调度、断点复用、完整性检查及合并；`monitor_ev.py`为只读监控。
- 每代损失来自原训练循环实际 `losses`，不改梯度、随机流或优化器。
- 最终方案保留原路径/模式/份额，另附时刻表。复评入口还观测原仿真函数，在期望环境下导出实际计划发车时刻、对应时刻表条目及各分配路径到达时刻。原模型没有独立服务ID决策，不虚构服务选择变量。

运行目录 README.md 在预检后自动生成，列出自查结论、实际读取参数和每项输出含义。只有 COMPLETE.json 表示全部完成。
