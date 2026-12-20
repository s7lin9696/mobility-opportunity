# Models and distributed computation

[Study](../README.md) · [研究概述](../README.zh-CN.md) · [Equations](../docs/method.md) · [Environment](../docs/reproduce.md)

The estimation unit is one origin and its full set of eligible destinations. Features use geography and the training split. Route labels enter training and evaluation separately. The deployment path takes fitted weights, geographic attributes and origin totals.

| Component | Implementation | Scientific specification |
|---|---|---|
| Geography | [Preprocessing](../data/prepare.py), [model inputs](models/data.py) | [Source versions and schemas](../data/README.md) |
| Estimation | [Fitting](models/fit.py), [prediction and metrics](models/evaluate.py) | [Eight models and optimization](../docs/models.md) |
| Inference on expert behavior | [Expert alignment](models/experts.py), [spatial resampling](../results/resample.py) | [Distance bands and gate weights](../docs/experts.md) |
| Parallel inference | [Row partitioning and projections](distributed/inference.py), [process launch](distributed/launch.py) | [Execution protocol](../docs/distributed.md) |
| System measurements | [Benchmark](distributed/benchmark.py), [summaries](distributed/summary.py) | [Timings and error fields](../results/README.md) |

## Command-line interfaces

Run from the repository root with the [full dependencies](../requirements.txt) installed. The following commands display options without starting a training run.

```bash
python -m src.models --help
python -m src.models.experts --help
python -m src.distributed --help
```

[Tests](../tests/) cover tie handling, row sums, loss gradients, information separation, expert alignment and output verification. The full test suite includes fitting on synthetic data. [Statistical checks](../results/check.py) and [table reconstruction](../tables/build.py) use archived aggregates without fitting.

## 计算流程

模型分州拟合，训练、预测和评价分别读取所需数据。部署时只使用拟合参数、地理特征和给定流出总量。每个工作进程处理完整起点行。各专家按目的地独立归一化，门控按专家维度归一化。分片输出可逐键对照单机实现。

[合成示例和真实数据复现](../docs/reproduce.md)分别列出两类实验条件。本机双进程回环用于通信验证，跨节点性能测量需两台独立机器。
