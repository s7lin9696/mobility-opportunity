# 从机会集合到整行推理

[论文及编号公式](../paper/main.pdf) · [训练细节](models.md) · [分布式协议](distributed.md) · [数据](../data/README.md)

## 1　估计对象

在单个州的有陆地普查区集合 $V$ 中，$D_i=V\setminus\{i\}$。对每个起点给定州内异区流出总量 $O_i$。模型产生一行条件概率，估计流量为 $\widehat F_{ij}=O_i\widehat p_{ij}$。零流出时估计流量全为零。未发布和发布零在评价目标里同取零，在原始数据中保留不同状态。已知总量不提供流量流向、目的地入度或实际发布集合。

## 2　更近的选择与整体选择环境

$d_{ij}$ 为球面距离，$m_j$ 是设施记录总数。用严格更近的候选计算排名和累计设施量。

$$
A_{ij}=\{l\in D_i:d_{il}<d_{ij}\},\qquad
r_{ij}=1+|A_{ij}|,\qquad u_{ij}=\sum_{l\in A_{ij}}m_l .
$$

|候选地|距离 km|设施数|排名|严格更近的设施数|
|---|---:|---:|---:|---:|
|甲|2|4|1|0|
|乙|5|6|2|4|
|丙|5|7|2|4|
|丁|10|3|4|17|

乙和丙共享同一前缀。按顺序直接累加到上一项会让第二个 5 km 候选错误地看到第一个 5 km 候选。10 km 邻域严格不含边界，这里有三个近邻，设施数合计 17。前者逐目的地变化，后者每个起点只有一组值。[同距测试](../tests/test_models.py)

设 $\ell_{ij}=\log(\max(0.1,d_{ij})/10)$，$v_{ij}=[\ell_{ij},\log r_{ij},\log(1+u_{ij}/\bar m)]$。空间排名先用原始距离求出。$x_i$ 是人口、设施数、道路长度的变换和标准化结果。$c_i$ 是 10 km 内候选数和设施数的变换和标准化结果。

![三个专家分别按目的地归一化](../figures/figure2.png)

$$
s_{ij}^{(e)}=w_e^\top h_{ij}+\beta_e^\top v_{ij},\qquad
p_{ij}^{(e)}=\frac{\exp s_{ij}^{(e)}}{\sum_{k\in D_i}\exp s_{ik}^{(e)}} .
$$

$$
\alpha_i=\operatorname{softmax}(G[x_i;c_i]+b_g),\qquad
\widehat p_{ij}=\sum_{e=1}^3\alpha_{ie}p_{ij}^{(e)} .
$$

共享网络将 $[x_i;x_j;\ell_{ij}]$ 映射到 $h_{ij}$。三个专家分别对目的地归一化，门控对专家归一化，故混合分布行和为 1。训练最小化 $-\sum F_{ij}\log\widehat p_{ij}/\sum_i O_i$。只有正流量项进入分子，归一化分母仍需全部候选。Score 先加权分数再归一化，一般产生不同的概率。

## 3　计算结构

首层可严格写成 $W_o x_i+(W_d x_j+b_1)+w_\ell\ell_{ij}$。前两项分别按起点和目的地计算，同一个端点向量无需为每个点对重投影。在非线性激活之后不能再随意作相同拆分。对于每个起点，先排序后取严格前缀，空间机会从逐路线遍历的 $O(N^2)$ 降为 $O(N\log N)$。固定隐藏层宽度时，整州排序仍需 $O(N^2\log N)$。端点复用减少重复计算，所有候选仍须评分。

~~~text
for each state and each worker in parallel
    compute reusable projections for all destinations
    for each batch of assigned complete origin rows
        mask the diagonal and sort the remaining physical distances
        locate the start of every tied run and read its exclusive prefix
        compute shared features and the three scores for each pair
        normalize each expert over destinations, mix by the origin gate
        scale by origin outflows, write and verify the local shard
    report completion and local maxima
~~~

每批至多 16 行。排序和行归一化都在本地完成。分片避免跨节点传输完整评分矩阵，输出体积仍按键数线性增长。论文压力负载若每键写出 20 字节，则两端共写 551,775,120 字节。计算期间的控制载荷为 56 字节，两者有不同的计量边界。

## 4　解读约束

式（3）表达优化目标，实测比较有限方案。式（15）中速度按起点/秒计，同州点对吞吐量除以行宽 $N_s-1$ 得到对应速度。式（16）里的 25% 对应扣除共同固定项后的工期。若固定项为 $b>0$，总耗时增幅为 $0.25T_c^*/(b+T_c^*)$。论文两项主性能表使用均分策略。单机与双机还涉及存储、硬件和通信方式差异。
