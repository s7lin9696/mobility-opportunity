# 文献与数据来源

[全文](../paper/main.pdf)末尾为正式引文。复用本项目时请给出中文或英文题名、所用代码版本、数据周、模型标识及所引用的图表编号。论文题目为《大规模人口流动估计中的空间机会建模与分布式计算》（Spatial Opportunity Modeling and Distributed Computation for Large-Scale Mobility Flow Estimation）。

|论文序号|原始文献|对应关系|
|---|---|---|
|1|Stouffer (1940), [Intervening Opportunities](https://doi.org/10.2307/2084520)|介入机会|
|2|Simini et al. (2012), [A universal model for mobility and migration patterns](https://www.nature.com/articles/nature10856)|辐射模型|
|3|Noulas et al. (2012), [A tale of many cities](https://doi.org/10.1371/journal.pone.0037027)|目的地排名|
|4|Simini et al. (2021), [A Deep Gravity model for mobility flows generation](https://doi.org/10.1038/s41467-021-26752-4) · [配套代码](https://github.com/scikit-mobility/DeepGravity)|神经引力模型和图形表达。本文轻量 DG 的具体输入和训练见[参数说明](models.md)。|
|5|Liu et al. (2026), [OpFlow](https://arxiv.org/abs/2607.03200)|相关工作，未列入八模型实验|
|6|Jacobs et al. (1991), [Adaptive mixtures of local experts](https://doi.org/10.1162/neco.1991.3.1.79)|混合专家与条件门控|
|7|Milakov & Gimelshein (2018), [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867)|稳定归一化|
|8|Shoeybi et al. (2019), [Megatron-LM](https://arxiv.org/abs/1909.08053)|计算分区与通信|
|9|Kang et al. (2020), [Multiscale dynamic human mobility flow dataset](https://www.nature.com/articles/s41597-020-00734-5)|观测数据的研究背景。实际取数以 [GeoDS 的 2019 分表](https://github.com/GeoDS/COVID19USFlows-WeeklyFlows-Ct2019/tree/a9f91700a1298c5ff8d0553e15327cc5b3ad8baa/weekly_flows/ct2ct/2019_01_07)为准。|

地理名册使用 [U.S. Census Bureau 2019 TIGER/Line](https://www2.census.gov/geo/tiger/TIGER2019/TRACT/)。地图为普查区内部代表点投影，人口为 2010 年历史代理。道路和设施派生自 © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) 的历史快照，参见 [ODbL](https://opendatacommons.org/licenses/odbl/1-0/)。数据版本、必要分表、获取方式、人口校正及已知限制见[数据说明](../data/README.md)。

本仓库没有附加授予第三方数据、字体或软件的再分发权。使用者应依据原始发布者的条款取得所需数据和软件。未随库分发受限原料、拟合权重及任务输入包。
