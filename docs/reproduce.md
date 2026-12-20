# 研究复现与运行环境

[研究概述](../README.zh-CN.md) · [数据来源与版本](../data/README.md) · [计算方法](method.md) · [论文编译](../paper/README.md)

## 1　统计复算与图件生成

从仓库根目录创建虚拟环境。下例使用 macOS 或 Linux。可选 Python 3.11，制图核对环境为 macOS、Python 3.9.6、NumPy 2.0.2、Matplotlib 3.9.4。建议使用新输出目录，保留原版作对照。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r figures/requirements.txt
python data/check.py
python results/check.py
python tables/build.py
python examples/compare.py --models MFG DG SO3 --width-mm 130
python figures/render.py --out runs/figures
```

前两项检查覆盖 69,221,258 个候选点对的汇总、5,000 次空间重抽样、192 条计时记录、专家均值和图 4、图 5。表格程序输出四份 CSV 和四个三线表片段。独立比较示例可直接使用英文标签。论文五图需要中文字体，选图、换色、换字体与数据引用见[制图指南](../figures/README.md)。不同字体与渲染器可能改变文字位置。数值以[底表](../results/README.md)为准。

## 2　合成数据示例

继续安装完整依赖，使用 CPU。下面的 test 指合成数据的测试划分。全部命令在仓库根目录运行。若已生成同名目录，请改用新的路径。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m src.models synthetic --out runs/demo/data
python -m src.models train --data runs/demo/data --out runs/demo/weights
python -m src.models predict --data runs/demo/data --weights runs/demo/weights --split val --out runs/demo/pred
python -m src.models evaluate --data runs/demo/data --weights runs/demo/weights --split test --out runs/demo/test
python results/resample.py --rows runs/demo/test/rows.csv --blocks runs/demo/test/blocks.csv --out runs/demo/draws.csv
python -m src.models.experts --data runs/demo/data --weights runs/demo/weights --split test --out runs/demo/experts
python -m src.distributed pack --data runs/demo/data --weights runs/demo/weights --out runs/demo/job.npz
python -m src.distributed local --job runs/demo/job.npz --out runs/demo/local
```

这套小样本检验涉及候选屏蔽、严格同距、稀疏损失与梯度、标签隔离、权重校验和分片一致性。八种模型在三州共拟合 66 组参数。检查 `runs/demo/test/` 下的逐行结果和 `runs/demo/local/` 下的系统记录。若要验证双进程通信，另运行 `python -m src.distributed pair --job runs/demo/job.npz --out runs/demo/pair`，需要本机回环通信权限。仅在两台独立机器上完成的测量才能解释为跨节点性能。

## 3　原始数据与实验复现

1. 按[数据来源与校验方法](../data/README.md)准备 GeoDS 的 20 个分片、2019 地理资料、人口及历史道路和设施数据。九份预处理文件中，一份名册供审计，模型实际读取八份。缺少历史特征时可核对名册、划分与观测文件，无法重建相同的八模型结果。原始路线、流出总量与拟合权重均未分发。
2. 按[训练参数和评价流程](models.md)分州拟合，先检查验证结果，再按固定规则评价空间留出测试。不能用测试集更改种子、轮次、门控结构或分组。神经网络在 CPU 上以单精度训练，独立推理与评价使用双精度，跨平台复现应检查误差和数值容差。
3. 按[专家对应](experts.md)在验证集确定编号，用给定起点总量加权分段概率与门控权重。按[结果说明](../results/README.md)核对图 4，区分分组差异与独立因果效应。
4. 按[分布式实验](distributed.md)打包三州部署权重和推理输入，先核对单机结果，再比较双节点。保留任务范围、运行环境、分片、预热、计时边界与误差核验。原实验耗时只代表当时的硬件及系统状况。

## 验证范围

| 环节 | 独立复算依据 | 核对结果 |
|---|---|---|
| 数据构建 | 本地保存的原始分片、已核验地理资料与历史分表 | 九份文件逐字节匹配。地理归档采用已有版本，未逐包重新下载 |
| 预测 | 固定权重，三州验证数据，66 组模型参数 | 66 份验证预测文件摘要一致，指标最大绝对差约 1.78 × 10⁻¹⁵ |
| 专家解释 | 固定权重、验证集对应与已知总量 | 9 个排列、288 行逐种子记录、132 行区间表均一致 |
| 推理 | 真实部署输入，本地按两端分片重新核验 | 6,604,963 个验证键，概率最大绝对差约 1.72 × 10⁻¹⁵ |
| 图表 | 随库汇总与地理点位 | 原制图环境下五图的 PDF、SVG、PNG 和四张表的 TeX 均逐文件一致 |

上述验证包含既有权重回放。合成示例只验证运行流程，真实数据的重新训练与双节点重新计时需另备数据和计算环境。
