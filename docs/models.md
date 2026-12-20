# 复现人口流动估计

研究任务是在已知普查区州内对外流出总量时，估计流向同州其他合格普查区的条件概率。在每一行上，所有目的地共享归一化分母。起点自身排除。单位为周度估计流量。

## 先用合成数据跑通

在仓库根目录执行 `python -m pip install -r requirements.txt` 安装[完整依赖](../requirements.txt)。所有输出目录均须尚不存在。示例为每州 48 个虚拟普查区，包含零人口、零流出、已发布零值和未发布路线，仅用于检查程序。模型按州独立训练。

```sh
python -m src.models synthetic --out runs/demo/data
python -m src.models train --data runs/demo/data --out runs/demo/weights
python -m src.models predict --data runs/demo/data --weights runs/demo/weights --split val --out runs/demo/pred
python -m src.models evaluate --data runs/demo/data --weights runs/demo/weights --split test --out runs/demo/test
python -m unittest discover -s tests -p test_models.py -v
```

三个检验分别覆盖严格同距、稀疏损失与稠密损失的数值及梯度、八模型分州训练和标签隔离。最后一项在移走验证和测试文件后训练，随后只恢复起点总量即可预测，再恢复测试标签进行评价。两次预测文件必须逐字节相同。改动权重后程序须拒绝继续预测。

## 用正式输入复算表 2

将准备好的八份 CSV 放在同一目录。以下命令假设它们位于 `data/canonical`。分割依据为地理网格，所有州共用同一周。输入必须来自同一份地理名册及固定划分，标识符保持字符串形式。

|文件|字段及用途|
|---|---|
|`destinations.csv`|`id,state,lat,lon`，三个州的独立地理名册，州代码 NY、FL、TX|
|`features.csv`|`id,pop,poi,road`，历史人口、五类设施数合计、道路总长度。允许真实零值，缺失须在数据准备阶段处理|
|`train_origins.csv`、`val_origins.csv`、`test_origins.csv`|`id,total`，含零流出起点，给出该集合内每个起点的州内异区总量|
|`train.csv`、`val.csv`、`test.csv`|`origin,destination,pop_flows`，仅保留已发布的州内异区键，含已发布零值。评分时未发布键的评价目标置零，候选资格仍由名册确定|

```sh
python -m src.models train --data data/canonical --out runs/weights
python -m src.models evaluate --data data/canonical --weights runs/weights --split val --out runs/val
python -m src.models evaluate --data data/canonical --weights runs/weights --split test --out runs/test
python results/resample.py --rows runs/test/rows.csv --blocks runs/test/blocks.csv --out runs/test/draws.csv
```

先检查验证输出，保持模型、训练预算和划分固定，再复算留出集。完整实验拟合 66 组参数，每州 1 组 MFG 和 7 × 3 组神经模型。仅为分布式部署生成权重时，将训练命令限制为 `--models SO --seeds 42`。单州可加 `--states TX`。训练和评价都要指定对应的子集。重抽样要求三州、三个种子及 DG、SO3 全部在场。

训练在 CPU 上逐州执行，保留地理特征和训练行的完整目的地维。评价用双精度直接拼接输入，独立于训练时的首层投影分解。完整验证和测试的所有概率矩阵各约占 1.16 和 2.45 GB 磁盘。输出为本机复现用文件，含逐起点结果，需按输入数据授权范围保存。

## 模型与训练参数

|命令标识|论文模型|评分或混合规则|
|---|---|---|
|MFG|对数距离 MFG|对数距离和标准化目的地属性的线性组合。距离系数非正，阻尼牛顿法最多 10 步，确定性模型记种子 0|
|DG|轻量 Deep Gravity|起点与目的地各三项属性及对数距离输入 7→16→16→1 网络|
|Rank|Rank-DG|在 DG 评分加上可训练系数乘对数排名|
|Joint|Joint-DG|在 Rank-DG 基础上另加标准化近邻数量与对数距离的交互项|
|Context|Context|单专家，9→16→17→1 网络加入两项起点邻域特征，另有三维线性空间响应|
|Score|Score|三专家，先对评分按门控权重加权，再做一次全行 Softmax|
|SO2|SO-2|两专家分别全行归一化，按概率加权|
|SO|SO-3|三专家分别全行归一化，按概率加权。权重名用 SO，评价名用 SO3|

地理属性依次为人口、设施、道路。分别取加一自然对数后按本州全部训练起点的均值和总体标准差变换。邻域用严格小于 10 km 的其他候选数量和设施总数，两者取加一自然对数后按本州正流出训练起点标准化。球面半径 6,371.0088 km，起点自身始终排除。距离变换为 $\log(\max(0.1,d)/10)$，MFG 使用 $\log(\max(0.1,d))$。空间排名和设施累积依据原始距离，严格同距的候选共享组前缀。三个空间响应量依次为对数距离、对数排名、$\log(1+u/\bar m)$，其中 $\bar m$ 为州内全部候选名册的平均设施数。

SO-3 与 Score 共用 7→16→16→3 结构。末层无偏置，三个专家的空间响应初值为 $(-1.6,0,0)$、$(-0.6,-0.35,0)$ 和 $(-0.25,0,0)$，SO-2 取首尾两个。门控以起点三项属性和两项邻域特征为输入，权重及偏置初始化为零。Context 仅保留一个响应初值 $(-0.8,-0.1,0)$，不使用门控。

所有隐藏层使用负半轴斜率 0.01 的 LeakyReLU。神经模型在 CPU 上以单精度训练，随机种子 42、314、2718，Adam 共 8 轮，前四轮学习率 0.01，随后两轮为 0.003，最后两轮为 0.001。每轮随机打乱正流出训练起点，每批最多 32 行。目标为按流量加权的负对数似然，每批除以本州训练正流出起点平均流量的 32 倍，末批也相同。仅用第 8 轮参数。不同硬件与算子库可能产生浮点差异。

## 文件与指标

- [输入与特征](../src/models/data.py)、[训练](../src/models/fit.py)、[预测与评价](../src/models/evaluate.py)、[单元测试](../tests/test_models.py)。
- 训练写出每个拟合的 `.npz` 参数、`.json` 损失轨迹及统一 `manifest.json`。训练只读地理、训练起点及训练标签。推理检查地理输入、训练起点和权重摘要，并以 EPSG:5070 的 25 km 网格检验分割互斥。
- `predict` 写出 `predictions/{州}_{模型}_{种子}.npy` 概率矩阵。行顺序对应同目录上一级的 `{州}_origins.csv`，列顺序对应 `{州}_destinations.csv`。对角位置保留零占位，导出路线时排除起讫 ID 相同的键。逐行乘以起点总量即为估计流量。此命令无需任何逐路线表。
- `evaluate` 先完成全部预测并落盘，再读指定分割的逐路线标签，核对起点总量。输出 `rows.csv` 正流出起点明细、`blocks.csv` 全部留出网格及起点数、`scores.csv` 分州及合并指标、`means.csv` 合并后种子均值。表 2 的 CPC 和起点等权 CPC 需将后两个文件对应的 `cpc`、`macro` 乘 100，`nll` 按自然对数报告。对照底表见 [scores.csv](../results/scores.csv)。
- 每个起点的重合量是观测流量和估计流量逐目的地取小再求和。全局 CPC 将重合量总和除以总流量，起点等权 CPC 先逐行除以起点总量再取平均。给定总量为零的起点保留预测，其估计流量为零，排除于训练和三个质量指标。合并时先按种子跨州计算，最后取种子均值。
- [空间网格重抽样](../results/resample.py)的第 0 行是原样本点估计，其余为 5,000 次配对抽样。主比较取 `all` 列 SO-3 减 DG 的 CPC 差，抽样行的 2.5% 和 97.5% 分位数乘 100 后以百分点报告。
