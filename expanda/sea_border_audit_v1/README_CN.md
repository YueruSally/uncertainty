# 图3海运边境只读检查

本入口不启动搜索、训练或方案评价，不生成随机场景，不写入原模型、工作簿、配置、图或实验目录。
只新增带时间戳的核对目录。任何来源核对失败均停止，不以缺失记录推算使用比例。

在41执行：

```bash
cd /home/lunet/cokt2/uncertainty-learning-components/expanda
python3 -B -u sea_border_audit_v1/run.py \
  --figure-source transformer_ppo_runs/diagnostics/ccp_cv_s0_p80_stage1_v1/figure3
```

默认读取 `ccp_alpha08_single_full_v1` 的S0–S8主实验，筛选共享监督单模型的54次运行。
核对主实验代码/工作簿哈希、任务完成标记、模型身份、方案指纹、优化配置及已存复评场景元数据。
每次运行从最终可行非支配前沿选择一个折中方案，沿用 `sensitivity_phase2_v1/phase2_common.py:own_selection`：
用原优化场景的P80目标，各目标以前沿范围归一化，取等权理想点欧氏距离最小；并列按成本、时间、排放、决策ID。
没有用复评结果或海运占比来选择代表方案。

TEU比例为所有使用至少一条water弧的路径分配货量除以该实例总货量；同一份货物经过多条water弧只计一次。
water包括模型中的内河和沿海服务。因此另列使用中国国际water弧的货量比例，不把内河自动称为远洋海运。
先按搜索种子平均，再按实例平均，再对9个配置等权平均；另存货量加权的总比例，二者不混称。

主要输出：

- `ALL_WATER_ROUTES.csv`：全部40条有向water弧、边境标记、实际事件和工作簿行号。
- `PORT_NODE_PARAMETERS.csv`：所有水运端点的原Node_Border参数。
- `PORT_TRANSFERS.csv`：每个港口road/rail与water之间四个方向的实际换装时间，含未定义项。
- `EU_INCOMING_ROAD_RAIL.csv`：进入EE/WE的所有公路和铁路弧，包括未触发事件的弧。
- `COMPROMISE_SEA_TEU_PER_RUN.csv`：54个折中方案的ID、目标值、海运货量及比例。
- `COMPROMISE_SEA_TEU_SUMMARY.csv`：S0–S8分配置及总体比例。
- `OOS_EVENT_METADATA_CHECK.csv`：18实例×3组复评场景的海运事件核对。
- `figure3/FIGURE3_FIVE_PANELS.png`、PDF、SVG：沿用原图(a)-(e)样本和密度数值，仅删除(f)及其说明。

`--model-only`仅供没有服务器结果的本机检查，使用比例明确留空，不等同于全任务完成。
绘图读取原图数据，不重新抽样；保留前五个面板的坐标、位置、图例前三项和绘制样式。

可验证的边界：`CustomsClearance_h`在主实验明确关闭；`Transshipment`的3/12小时是换装默认值，
没有资料证明它们包括清关时间。新增部分跨区域弧的`IsBorderArc=0`也只报告、不修正。
