# α＝0.8 主实验与网络实验发布包

本次发布复制自本机 `0.8 network` 文件夹，发布到独立 Git 分支。原文件夹不变；没有搜索、训练、重新抽样或方案评价。

## 保留内容

- `code/reproduce.py`：主实验/网络实验的报告、冻结模型搜索、最终解复评入口。
- `code/confidence.py`：0.5/0.8/1 置信水平实验程序入口；尚未完成的结果没有打包。
- `code/expanda/`：上述入口实际使用的底层模块。目录名是历史名称，不能按名字直接删除。
- `code/inputs/`：最终决策、路径与份额、运行归属、紧凑 P80 数组、场景种子和网络固定路径库。
- `code/models/`：共享 SL、独立 SL 和 PPO 的原始冻结模型。
- `results/main_alpha08/`：本次提供文件夹中的主实验正式汇总和逐运行记录，包含 `Table5.csv`、`Table6.csv`、`PER_RUN_HV.csv` 等；当前文件夹不包含先前的截图转录表或 `source_records/` 子目录。结果文件按本地原文件原样发布。
- `results/network/`：共同边界网络结果、逐运行 HV、折中决策和新增弧统计，全部保留原字节。
- `provenance/SOURCE_README.md`：原包的版本、原始数据位置和完整使用说明。
- `MANIFEST.csv`、`PUBLISH_INFO.json`：当前包文件校验和、复制来源及检查范围。旧清单保存在 `provenance/SOURCE_MANIFEST.csv`，仅作历史记录。

## 实际删减

39 份每实例网络表合并为两份：大网络保留在 `code/expanda/formal_icm_s0_v1/assets/data/data_expanded.xlsx`，小网络在 `code/data/small_network.xlsx`。入口只调整读取路径，网络文件字节完全相同。
39 份大型 `INPUTS.json` 只压缩空白并更新网络文件路径；方案、数值、场景种子及原结果均保持不变，数据集哈希已更新。
删除机器相关字体缓存、旧文件清单和旧检查摘要，使用本包的新清单。没有按历史目录名删除运行依赖。

## 能做什么，缺什么

这两个来源 ZIP 本来就是冻结模型搜索/复评发布包，**不是可在空电脑独立完成所有训练的完整仓库**。原始 P80 训练记录、置信水平第一阶段审核记录及其引用数据没有包含在来源 ZIP 中。置信水平重训仍需 `code/CONFIDENCE_README.md` 所列外部输入；本包没有伪造或替代这些数据。
无需重新下载旧的 `release_20261130.zip` 来运行本包；本次选择的原始报告位于 `results/main_alpha08/`。

## 运行

在解压后的本目录使用与原实验兼容的 Python 环境，安装 `code/requirements.txt` 中的依赖；该文件保留服务器原版本，没有为当前电脑擅自替换。

```bash
python3 -m pip install -r code/requirements.txt
python3 -B code/reproduce.py --check
python3 -B code/reproduce.py --dataset main_alpha08 --mode report --out reproduced_main
python3 -B code/reproduce.py --dataset network --mode report --out reproduced_network
python3 -B code/confidence.py --help
```

`report` 只从现有紧凑 P80 数组重算统计；`search` 才启动搜索；`reevaluate` 才重新评价最终解。所有输出必须使用新目录。完整命令见 `provenance/SOURCE_README.md`（其中旧包名替换为本包目录即可）。
主实验 α=(0.8,0.8,0.8)；100/1000/5000 为独立复评场景数，P80 秩为 80/800/4000。本包原始记录报告的 W/T/L 容差为归一化 HV 绝对差 0.01。

## 本次轻量检查

已通过全部 Python 语法、搜索/复评入口导入、三份冻结模型加载及置信水平采集/训练程序导入检查；39 个实例输入及 P80 校验和核对通过。未执行新搜索、训练或方案复评。

## GitHub 与 VS Code

仓库：`YueruSally/uncertainty`；分支：`codex/publish-alpha08-network-20261130`。
本包位于 `releases/alpha08_network_20261130/`。在 VS Code 中打开该目录即可查看代码和结果。运行上面的命令时，终端工作目录应为本包目录。
本次仅更新发布副本的说明和文件清单；全部代码、模型、实验输入及结果文件与上传前的本地文件逐字节一致。
