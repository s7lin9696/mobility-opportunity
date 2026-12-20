# Spatial Opportunity Modeling and Distributed Computation for Large-Scale Mobility Flow Estimation

**大规模人口流动估计中的空间机会建模与分布式计算**

[中文导读](README.zh-CN.md) · [Full paper · PDF](paper/main.pdf) · [Editable manuscript](paper/paper.docx) · [Figures & source data](figures/README.md) · [Reproduction](docs/reproduce.md) · [References](docs/references.md)

Given how much mobility leaves a census tract, how should that flow be distributed across *all* other eligible destinations in its state? A ten-kilometre trip can span hundreds of nearby alternatives in one region and none in another. We model both physical distance and intervening opportunities. The same geography that defines the model also determines how to divide the computation between machines.

<p align="center"><img src="figures/figure1.png" width="620" alt="Eligible tracts in New York, Florida and Texas, colored by distance to an example origin in each state"></p>

**14,352 tracts · 69,221,258 directed pairs · 3 independent state models.** The examples above use separate scales. Each red star is an illustrative origin. The other points form its complete choice set, including unreported routes. The observations are weekly GeoDS estimates for 7–13 January 2019. We hold out spatial blocks of origins, leaving destination eligibility unchanged. [Data and provenance](data/README.md)

## One probability distribution per origin

<p align="center"><img src="figures/figure2.png" width="640" alt="Three row-normalized experts receive shared geographic features. An origin gate mixes the three probability vectors before multiplying by known total outflow."></p>

The **SO-3** model uses a shared network and three expert scores with distinct responses to log distance, distance rank and cumulative facilities. Each expert normalizes over every eligible destination. A gate uses origin attributes and the local choice environment to mix **probabilities**. Multiplying by the known outflow preserves the row total. [Equations and algorithms](docs/method.md) · [Training](src/models/fit.py) · [Prediction and evaluation](src/models/evaluate.py)

| Spatial holdout, pooled across states | CPC ↑ | Equal-origin CPC ↑ | NLL ↓ |
|:--|--:|--:|--:|
| Log-distance MFG | 44.906% | 41.065% | 5.2918 |
| Lightweight Deep Gravity | 49.705% | 45.726% | 5.1599 |
| Context | 50.356% | 46.499% | 5.1323 |
| Score mixture | 50.323% | 46.468% | 5.1346 |
| **SO-3** | **50.577%** | **46.806%** | **5.1287** |

The paired CPC gain over lightweight DG is **0.871 percentage points** (95% within-state block bootstrap interval **0.620–1.137**). Differences use unrounded values. Context alone accounts for much of the improvement. The experiments do not identify a causal neighborhood effect. [All eight models](tables/table2.csv) · [Scores by state and seed](results/scores.csv) · [Uncertainty](results/contrasts.csv)

![SO-3 improvement by local opportunity density, distance responses and gate weights](figures/figure4.png)

The largest gains occur in the two sparsest groups. In the middle panel, distance-band probabilities are shown **before** gating. The right panel compares mean gate weights. Expert identities were aligned on validation data. [Rebuild the expert profiles](docs/experts.md)

## Keep the entire choice set on one worker

<p align="center"><img src="figures/figure3.png" width="650" alt="Complete origin rows alternate between two CPU workers. Each worker sorts, reuses projections, normalizes, writes and verifies its own outputs."></p>

A shared distance ordering supports rank and facility prefixes. Reusing endpoint projections removes repeated first-layer work. Assigning complete rows to workers keeps normalization local. The two Gloo processes exchange an 8-byte task identifier and a 48-byte receipt during each timed job. These **56 application bytes** exclude setup, transport overhead and file traffic. [Inference](src/distributed/inference.py) · [Benchmark](src/distributed/benchmark.py) · [Correctness](tables/table4.csv)

| CPU work, deployment seed 42 | Pairs | Two nodes D1 | Speedup vs S1 | Speedup vs P2 |
|:--|--:|--:|--:|--:|
| Three-state validation | 6,604,963 | 1.386 s | 1.879× | 1.066× |
| Texas statewide stress | 27,588,756 | 5.515 s | 1.992× | 1.219× |

![Throughput and paired speedup intervals for four workloads](figures/figure5.png)

S1 uses one two-thread process. P2 uses two such processes on one host. D1 runs one per host. Values are medians of eight paired trials, including readback. For small jobs, intervals against P2 include parity. The stress workload uses real geography and constant synthetic outflows. These timings do not measure the spatial test set. [Per-run measurements](results/times.csv) · [Protocol](docs/distributed.md)

## Start with a question

| Goal | Entry point |
|---|---|
| Read the results and reuse material for a short technical presentation | [Evidence guide](README.zh-CN.md) · [Table gallery](tables/README.md) |
| Change the appearance of a figure or draw a new comparison | [Editable SVGs, CSVs and recipes](figures/README.md) · [Independent example](examples/compare.py) |
| Recompute tables and uncertainty from supplied data | [Results dictionary](results/README.md) · [Checks](results/check.py) |
| Rebuild real inputs and train | [Sources and requirements](data/README.md) · [Model guide](docs/models.md) |
| Compare local and two-node execution | [Hardware and launch instructions](docs/distributed.md) |

### Quick start

Use a new Python 3.11 environment. Run at the repository root. No raw OD files, machine credentials or GPU are needed for these checks.

```bash
python -m pip install -r figures/requirements.txt
python data/check.py
python results/check.py
python tables/build.py
python examples/compare.py --models DG SO3 --metric cpc
```

To redraw the five Chinese figures use `python figures/render.py` with an installed Chinese font. Pass `--font` for a specific font file. To run the models, install [requirements.txt](requirements.txt), then follow the [synthetic and real-data workflows](docs/reproduce.md). All example output goes into `runs/`.

**Data access.** The repository includes summary results, drawing data, public census cartography and example generators. Rebuilding the original fitted models requires authorized historical geographic features. Raw mobility records, origin totals and fitted weights are excluded. See [data conditions](data/README.md) and [citation notes](docs/references.md).
