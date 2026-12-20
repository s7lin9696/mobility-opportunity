# 实验结果与数据字典

[论文](../paper/main.pdf) · [模型与公式](../docs/method.md) · [作图指南](../figures/README.md) · [表格复算](../tables/README.md)

直接取用图中数值可下载[图 4](../figures/figure4.csv)和[图 5](../figures/figure5.csv)。要换分组、参照或图形，请从以下统计层级中选择。CSV 首行为字段名。比率在源表中采用 0 到 1 的单位，论文图表中的百分数或百分点已乘 100。加速比是倍数。

## 空间留出测试

| 需要的量 | 数据与使用方法 |
|---|---|
| 模型预测表现 | [scores.csv](scores.csv) 按州、模型、种子排列。MFG 的 0 是确定性拟合占位。合并时按流量 `mass` 加权 `cpc`、`nll`，按起点数 `n` 加权 `macro`，最后对种子平均。[任意模型比较](../examples/compare.py) |
| 近邻分组与空间块 | [groups.csv](groups.csv) 包含起点数、涉及块数及流量份额。[test_blocks.csv](test_blocks.csv) 列出各州留出块规模。组名表示 10 km 内的其他候选区数量。0–10 和 11+ 是合并组，不能与细组累加。同一块可跨组。全部 232 个测试块中，231 个含有正流出起点。空间重抽样仍以全部 232 个块为抽样框。 |
| 配对差与区间 | [contrasts.csv](contrasts.csv) 中 `contrast` 按左减右，`estimate` 为点估计。`q025`、`q975` 是州内空间块配对重抽样分位数，`usable` 为有效次数。[paired.csv](paired.csv) 提供三州合并 SO-3 相对 DG 的 CPC 差，编号 0 为原样本，其后为 5,000 次配对抽样。 |
| 专家分化 | [alignment.csv](alignment.csv) 为验证集匹配编号。[expert_seeds.csv](expert_seeds.csv) 的三个距离段在各专家内部加总为 1，`gate` 为起点门控均值。[bands.csv](bands.csv) 给出跨种子均值、标准差和空间区间。[匹配与加权](../docs/experts.md) |

在同一抽样中保留两方案的配对关系。不能由各自边际区间相减得到差值区间。若需要新的空间划分或逐起点比较，需凭相应数据重跑[评价](../docs/models.md)，再按研究问题调整[空间重抽样程序](resample.py)。汇总文件不能还原逐路线记录。

## CPU 推理

同一档次 `scale` 和轮次 `rep` 对齐不同方案 `arm`。32、256 是得州验证子集，all 为三州完整验证，stress 为得州全州压力任务，后者使用真实地理和恒定模拟总量。部署种子固定为 42。

| 文件 | 读法 |
|---|---|
| [times.csv](times.csv) | 4 档 × 6 方案 × 8 轮。按 `seconds` 读取实测端到端秒数。`keys` 为有向点对数。各阶段存在并行和嵌套，不宜直接相加。`host` 是单机参照的匿名主机分层。`control_bytes` 只计作业控制消息。 |
| [summary.csv](summary.csv) | 耗时中位数与四分位数以秒计。`Mkeys_s` 为逐轮计算吞吐量后的中位数，单位为百万点对每秒。 |
| [effects.csv](effects.csv) | 同轮 a 耗时除以 b 耗时，再取中位数。大于 1 表示 b 更快。`wins` 是 b 更快的轮数。区间在主机内分层重抽样，枚举全部 65,536 种有序抽法。 |
| [errors.csv](errors.csv) | D1 每轮两端各一条记录。点对概率与流量对照参考，行概率和与行流量和分别对照 1 和已知流出量。[运行条件](../docs/distributed.md) |

从仓库根目录运行 `python results/check.py` 核对配对区间、专家均值、各轮性能统计与两幅结果图的 56 条记录。运行 `python tables/build.py` 复算四表。程序与正式数据核对时保留 Python 断言。
