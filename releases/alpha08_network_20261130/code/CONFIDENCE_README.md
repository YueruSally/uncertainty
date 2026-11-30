# 0.5 / 0.8 / 1 置信水平组合实验：仅程序

用户确认这轮尚未完成。本包不含其部分结果、正式结果或26组新模型，也未启动或续跑41上的任务。
results/main_alpha08/是已完成P80主实验的用户表格，不是27组合实验。

入口：python3 -B code/confidence.py --help
轻量检查：python3 -B code/confidence.py --check
实际实现：code/expanda/sensitivity_phase2_v1/。
共享监督SL，不含PPO；27种组合，(0.8,0.8,0.8)复用主实验，26种新采集、新训练和新搜索。
先(0.5,0.5,0.5)，再(1,1,1)，后24种混合组合；S2/S0/S7，2实例×3种子。
固定P80门控：I=.02启用、C=.02启用、M=0禁用学习替换。保留原采集/训练/验证选择规则。
100优化场景的三个分位数分别取第50/80/100小值；全部最终解共用每实例原5000个独立复评场景。
保存逐场景三个目标与逐批到达时间；两种代表方案、鲁棒有效点、路径结构按原协议汇总。

本次只做依赖导入和语法检查，不运行训练、搜索、采样或复评。
发布副本仅调整依赖导入、来源版本记录和文件哈希覆盖；计算函数保留原实现。
具体文件及原路径见CONFIDENCE_SOURCE_ADAPTATIONS.json。

## 外部数据前提

训练和复评需41上的已完成P80完整目录及第一阶段审核记录；原始训练记录和逐场景数组未打包。
原P80目录：/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1
原审核目录：/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/confidence_grid_stage1_20261128T174143796945Z
来源计划含绝对路径和SHA256，运行时须可访问原路径，不能仅凭本ZIP在无数据的电脑上完成重训。
本包未改变正在运行的任务或其配置。不要为了查看结果重复启动。

将来需要独立复现时，在41上使用已安装依赖的环境，传入上述parent和audit以及一个不存在的新out：
python3 -B code/confidence.py --prepare-only --parent /完整P80目录 --audit /第一阶段审核目录 --out /新的输出目录
正式执行改用--run并另选新out；--check不需这些外部记录。
依赖沿用code/requirements.txt。Numba仅为可选加速，无Numba时采用相同的Python非支配算法。
