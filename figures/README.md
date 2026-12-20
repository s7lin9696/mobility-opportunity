# 科研图件与独立制图

[中文导读](../README.zh-CN.md) · [论文 PDF](../paper/main.pdf) · [题名与原注](../paper/captions.json) · [四表](../tables/README.md) · [字段与统计口径](../results/README.md)

**可以直接重画全部五图。** 下列命令仅使用仓库内的地理点位和汇总结果。无需训练模型、读取原始流量或连接计算集群。默认写入独立的 `runs/` 目录。保留论文版原件，修改前指定新的输出路径。

## 三种使用方式

| 目的 | 从哪里开始 |
|---|---|
| 只改字、调整标注或拆出一个面板 | 用 Inkscape 或 Illustrator 打开下方 SVG，另存副本。图 1 每州和距离组单独成组。字体替换后对照 PDF 检查上下标与箭头。 |
| 改颜色、分辨率、字体和布局 | [绘制入口](render.py)选图，复制[论文配色](paper.json)修改，或传入第二套[蓝绿色方案](ocean.json)。布局在 [draw_map.py](draw_map.py) 和 [panels.py](panels.py) 的各图函数中。 |
| 重新组织统计图、换指标或参照 | 直接读取本页列出的 CSV，可在 R、Python、Excel 中使用。先跑[独立示例](../examples/compare.py)，从分州及种子精度绘制新的比较图。 |

```bash
python -m pip install -r figures/requirements.txt
python figures/render.py --out runs/paper
python figures/render.py --only 4 5 --palette figures/ocean.json --dpi 600 --out runs/alternate
python figures/render.py --only 4 --accent '#643D86' --out runs/purple
python examples/compare.py --models DG SO3 --metric cpc --out runs/by_state
python examples/compare.py --models DG Context SO2 SO3 --metric nll --states TX ALL --width-mm 120 --out runs/nll
```

绘制中文图需已安装的中文字体。自动寻找黑体、思源黑体、微软雅黑等，或传入 `--font "/path/to/font.ttf"`。原图在 macOS 用 STHeiti Medium、Matplotlib 3.9.4、NumPy 2.0.2 制作。独立比较示例支持同时选 1 至 4 个模型，宽度范围为 90 至 420 mm，输出 PDF、SVG、PNG 和绘图数值 CSV。若缺字体，先用英文示例验证作图环境。使用不同字型可能改变字宽与 SVG 换行，应以实际渲染为准。PNG 默认地图 900 dpi、其余 540 dpi，`--dpi` 不改变矢量宽度。各单栏图原宽约 83 mm，双栏约 170 mm。放大印刷优先用矢量 PDF，按原比例放大。

## 逐图取数与编辑

### 图 1　三州普查区代表点与示例起点的候选范围

<p align="center"><img src="figure1.png" width="570" alt="三州普查区代表点与示例起点的候选范围"></p>

[SVG](figure1.svg) · [PDF](figure1.pdf) · [PNG](figure1.png) · [render 函数](draw_map.py)

[14,352 个投影点](source/map_points.csv) · [示例起点与分档](source/map_summary.csv)。按字符串读 id。east_km 和 north_km 以州内示例起点为原点，分别向东和向北，等距方位投影仅保持从中心出发的距离。band 依次为 −1 起点、0 不足 100 km、1 为 [100,300) km、2 至少 300 km。三州独立比例尺。底图来自 2019 TIGER/Line 内部代表点，无观测路线或流量。对照 [投影核对程序](check_projection.py)，提供原始 destinations.csv 后可独立验算。若改变距离阈值，须同步修改色标、图例、分档断言和样本数。

### 图 2　专家独立归一化与起点条件门控

<p align="center"><img src="figure2.png" width="570" alt="专家独立归一化与起点条件门控"></p>

[SVG](figure2.svg) · [PDF](figure2.pdf) · [PNG](figure2.png) · [fig2 函数](panels.py)

结构图对应式（4）–（7），参见[模型实现](../src/models/fit.py)。自下向上读。三条路径接收相同起讫特征和机会响应，逐专家在目的地轴做 softmax，门控在专家轴做 softmax。先混概率，后乘已知流出总量。若改为先混分数，图示的就会是 Score 对照。

### 图 3　整行分片及双节点推理中的控制通信

<p align="center"><img src="figure3.png" width="570" alt="整行分片及双节点推理中的控制通信"></p>

[SVG](figure3.svg) · [PDF](figure3.pdf) · [PNG](figure3.png) · [fig3 函数](panels.py)

对应[分片和控制通信](../docs/distributed.md)。六行是交错分片示意。灰格排除自身，每端有完整州域名册。8 B 与 48 B 分别为任务号和完成回执，56 B 仅为应用层控制消息，不含文件访问与底层协议。并排的颜色对应两个工作进程。

### 图 4　近邻候选区数量、专家距离响应与门控权重

<p align="center"><img src="figure4.png" width="860" alt="近邻候选区数量、专家距离响应与门控权重"></p>

[SVG](figure4.svg) · [PDF](figure4.pdf) · [PNG](figure4.png) · [fig4 函数](panels.py)

[直接绘图长表](figure4.csv) · [分组差异](../results/contrasts.csv) · [专家指标](../results/bands.csv)。A 的 value、lower、upper 单位均为百分点。B 和 C 的 value 是百分数。C 横向错位避免两个接近 27% 的点重叠。B 与 C 的线只连接类别，不拟合连续曲线。改用别的区间时，需同时修改图注。若要采用其他距离分段或近邻划分，需要重新聚合原始预测，不能把分组均值直接相加。

**原注**　A中横线表示州内空间网格配对重抽样得到的95%区间。B为各专家的目的地选择概率在不同距离区间的分布，未乘门控权重。C为两组起点的平均门控权重。B和C均按起点的州内对外流动总量加权，再对三个随机种子的结果取算术平均。各州不同随机种子下的专家对应关系在验证集上确定。

### 图 5　四种工作规模下的吞吐量与配对加速比

<p align="center"><img src="figure5.png" width="860" alt="四种工作规模下的吞吐量与配对加速比"></p>

[SVG](figure5.svg) · [PDF](figure5.pdf) · [PNG](figure5.png) · [fig5 函数](panels.py)

[直接绘图长表](figure5.csv) · [各轮计时](../results/times.csv) · [配对区间](../results/effects.csv)。A 的 median 单位为百万点对/秒，B 为配对耗时比。若要比较 S0/S1，用 effects.csv 筛选 a=S0、b=S1。在同一 scale 和 rep 内相除，再取中位数。D1 对 P2 在最小两档的区间覆盖 1，重绘时保留等时线。

**原注**　A为每秒处理的候选起讫点对数。B分别以S1、S2和P2为参照，虚线表示两方案耗时相同。按单节点参照方案所在主机分层，在每台主机对应的4轮配对记录中有放回抽取4轮，以配对加速比中位数的重抽样分布计算95%区间。横轴的32和256表示得克萨斯州验证起点数，三州和全州分别表示三州完整验证任务与得克萨斯州全州压力测试。

## 扩展与检查

- 颜色在 JSON 中集中配置。图 2、3 的灰色模块样式在 `unit`，箭头在 `arr`。坐标单位为 1/72 英寸，原点在左上角。图 4、5 用 `frame(left,top,width,height)` 创建轴。在 `fig4` 和 `fig5` 中可以分别重排面板、改变标记和坐标轴。
- [compare.py](../examples/compare.py)读取三州分种子指标，支持 `cpc`、`macro`、`nll`，输出 SVG、PDF、PNG 及包含均值、种子极值和拟合次数的 CSV。种子极值不能用作空间区间。示例不改动论文的五幅图。
- 如果采用新的拟合结果，在另一个工作副本中替换统计输入，对照[专家编号规程](../docs/experts.md)和[配对抽样](../results/resample.py)重算。本文脚本中的样本量、种子与覆盖检查针对原始研究。请将扩展结果单列，不为适配新样本关闭原研究的校验。
- 阅读 [Deep Gravity 绘图笔记本](https://github.com/scikit-mobility/DeepGravity/blob/8693536dac5046f7c484711b3665d73610d83e4b/plots.ipynb)和[原架构图](https://github.com/scikit-mobility/DeepGravity/blob/8693536dac5046f7c484711b3665d73610d83e4b/imgs/architecture.png)可了解视觉参照。本文采用自己的数据、机制和误差定义。
