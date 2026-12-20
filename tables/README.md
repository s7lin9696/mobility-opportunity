# 统计表与计算方法

[全文](../paper/main.pdf) · [制图](../figures/README.md) · [表注原文](../paper/captions.json) · [计算程序](build.py) · [排版样式](style.tex)

| 表 | 可复算数据 | 排版源文件 | 单表 PDF |
|---|---|---|---|
| 1　研究区域及人口流动数据基本情况 | [CSV](table1.csv) | [LaTeX](table1.tex) | [PDF](table1.pdf) |
| 2　三州空间留出测试的流量估计结果 | [CSV](table2.csv) | [LaTeX](table2.tex) | [PDF](table2.pdf) |
| 3　不同进程布局下的端到端执行时间中位数（s） | [CSV](table3.csv) | [LaTeX](table3.tex) | [PDF](table3.pdf) |
| 4　双节点方案D1的数值一致性检验 | [CSV](table4.csv) | [LaTeX](table4.tex) | [PDF](table4.pdf) |

![四张表的版面预览](preview.png)

## 精度与分母

1. [州与空间划分](../data/split.csv)按州汇总。三州候选规模为各州有向异区组合数之和。正值占比以全部候选为分母，显示至百分数小数点后两位。候选点对为州内不同普查区之间的有向组合。正流量点对指数据集中人口流量估计值大于零的候选点对。估计人口流量合计为相应范围内pop_flows字段之和。
2. [逐州逐种子结果](../results/scores.csv)先在同一种子下合并三州，CPC 与 NLL 按流量加权，宏观 CPC 按起点数加权。CPC 以百分数显示，差以百分点显示，均保留三位小数，NLL 保留四位。ΔCPC为各模型的三州合并CPC与轻量DG之差，按未舍入的结果计算。CPC越高、NLL越低，表明相应指标下的估计表现越好。除MFG外，表中各项均为三个随机种子的平均结果。
3. [逐轮耗时](../results/times.csv)以秒计，显示三位小数。配置依次为节点数、每节点工作进程数和每进程算子线程数。表中列出各方案8轮端到端耗时的中位数。正文中的加速比按式（18）逐轮计算耗时之比后取中位数，直接将表中两项耗时相除所得结果可能与之不同。
4. [分节点误差](../results/errors.csv)按四种误差分别计算。每种任务规模运行8轮。各项误差均取四种任务规模下两节点全部正式轮次的最大值，向上保留三位有效数字。 CSV 保留实测最大值和向上取整后的上界。

## 重新生成

在仓库根目录执行 `python tables/build.py`。标准库即可复算，将结果与论文版逐项比对后写到 `runs/tables/`。需要单表 PDF 时运行 `python tables/build.py --pdf`，环境要求见[论文排版说明](../paper/README.md)。用于其他文档时将样式放在导言区，将各表的 TeX 片段放入正文。表题、编号和表注在论文中单独排版。
