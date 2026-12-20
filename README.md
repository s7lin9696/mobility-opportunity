# Spatial Opportunity Modeling and Distributed Computation for Large-Scale Mobility Flow Estimation

[中文](README.zh-CN.md)　 [Paper](paper/main.pdf) · [Methods](docs/method.md) · [Data](data/README.md) · [Code](src/) · [Figures](figures/README.md) · [Reproduction](docs/reproduce.md) · [Citation](#citation)

Two trips of equal length can span very different sets of opportunities. Given the total flow from a census tract to other tracts in its state, **SO-3** estimates destination shares from distance, rank and the number of facilities closer to the origin.

Across three US states, SO-3 improved the Common Part of Commuters (CPC) by **0.871 percentage points** over lightweight Deep Gravity on spatially held-out origins. Each origin’s choice set fits on one worker, so normalization stays local. In a Texas stress test, median inference time fell from 6.564 s with two processes on one CPU node to **5.515 s** with one process on each of two nodes.

## Geography and choice sets

The study uses weekly [GeoDS flow estimates](data/README.md) for **7–13 January 2019**. The 2019 Census TIGER/Line roster identifies tracts with land area. Every other eligible tract in the same state is a candidate, including unreported routes and tracts with zero population.

<p align="center">
  <a href="figures/figure1.pdf"><img src="figures/figure1.png" width="620" alt="New York, Florida and Texas tract points grouped by distance to a sample origin in each state. The states use separate map scales."></a>
</p>

*Figure 1.* Each star marks an illustrative origin. Colors distinguish distances below 100 km, 100 to below 300 km and 300 km or more. Distances are great-circle distances between tract representative points. State maps have separate scales.

| State | Tracts | Directed pairs | Positive flows |
|:--|--:|--:|--:|
| New York | 4,900 | 24,005,100 | 590,927 |
| Florida | 4,199 | 17,627,402 | 587,398 |
| Texas | 5,253 | 27,588,756 | 757,449 |
| **Total** | **14,352** | **69,221,258** | **1,935,774** |

Only 2.80% of candidate pairs have positive published flow. We fit each state separately and split **origins** by 25 km grid cells into training, validation and test sets (approximately 70/10/20%). All splits retain the statewide destination set. [Spatial split](data/split.csv) · [Observation status](data/README.md)

## Spatial opportunity model

For each origin, only destinations strictly closer than the focal destination contribute to its rank and cumulative facility count. Tied destinations share the same prefix. Each expert combines these measures and log distance with a shared representation of both endpoints. Tract attributes include 2010 population as a historical proxy, total road length and counts across five facility categories from OpenStreetMap.

<p align="center">
  <a href="figures/figure2.pdf"><img src="figures/figure2.png" width="614" alt="The three experts normalize independently over destinations. A gate uses origin attributes and counts of nearby tracts and facilities to weight the three distributions."></a>
</p>

*Figure 2.* The SO-3 gate depends on the origin and its 10 km neighborhood. Its three weights sum to one and apply to every destination in the row.

```math
\widehat F_{ij}=O_i\sum_{e=1}^{3}\alpha_{ie}\,\frac{\exp(s_{ij}^{(e)})}{\sum_{k\in D_i}\exp(s_{ik}^{(e)})}
```

Each expert normalizes its scores over the complete set $D_i$. Mixing the resulting probabilities preserves the known outflow $O_i$, including when it is zero. The **Score** alternative mixes scores before normalization. [Equations and tie example](docs/method.md) · [Model specifications](docs/models.md)

## Distributed inference

A state with $N$ tracts has $N(N-1)$ directed pairs. For each origin, a single distance sort and an exclusive prefix scan yield both opportunity variables. Splitting the first affine layer into endpoint projections lets the network reuse geographic computations across pairs. Each worker still scores every destination for its assigned origins.

<p align="center">
  <a href="figures/figure3.pdf"><img src="figures/figure3.png" width="640" alt="Two workers alternate complete origin rows, reuse endpoint projections, normalize locally and verify their own output shards. Only a task identifier and receipt cross nodes in the timed protocol."></a>
</p>

*Figure 3.* Both nodes hold the model and geographic inputs. Each writes and verifies its own shard. No cross-node reduction is needed for normalization.

The timed Gloo exchange carries **56 bytes of application data** per job (8-byte identifier and 48-byte receipt). Protocol traffic, initial deployment and any later gathering of shards are separate. The Texas stress test produced 551.78 MB of output across nodes. [Algorithm](docs/method.md) · [Implementation](src/distributed/inference.py) · [Protocol](docs/distributed.md)

## Results

### Predictive performance

Of 2,886 held-out origins, 2,863 had positive outflow and entered the metrics. Pooled CPC measures the share of observed flow recovered. Macro CPC weights origins equally. Lower negative log-likelihood (NLL) is better.

| Model | Pooled CPC | Macro CPC | NLL |
|:--|--:|--:|--:|
| Log-distance MFG | 44.906% | 41.065% | 5.2918 |
| Lightweight DG | 49.705% | 45.726% | 5.1599 |
| Rank-DG | 49.936% | 45.984% | 5.1468 |
| Joint-DG | 49.894% | 45.965% | 5.1474 |
| Context | 50.356% | 46.499% | 5.1323 |
| SO-2 | 50.444% | 46.711% | 5.1319 |
| Score | 50.323% | 46.468% | 5.1346 |
| **SO-3** | **50.577%** | **46.806%** | **5.1287** |

Metrics are pooled across states before averaging three seeds for neural models. MFG is deterministic. Lightweight DG uses the study’s features and a smaller network than [Deep Gravity](https://doi.org/10.1038/s41467-021-26752-4). The gain of **0.871 percentage points** uses unrounded scores (95% interval 0.620–1.137, 5,000 paired block resamples within states). [State and seed estimates](results/scores.csv) · [Paired contrasts](results/contrasts.csv)

### Spatial heterogeneity

Where at most ten other tract points lay less than 10 km away, SO-3 gained **1.904** percentage points over lightweight DG, compared with **0.614** elsewhere. The gap was 1.290 points (95% interval 0.846–1.789).

Against Context, a single expert with the same geographic information, the gains were 0.191 and 0.228 points. The 95% interval for this second group difference spans zero (−0.312 to 0.267 points). The larger gain in sparse areas cannot be attributed to mixing alone.

<p align="center">
  <a href="figures/figure4.pdf"><img src="figures/figure4.png" width="826" alt="Panel A shows paired CPC gains by neighborhood size. B shows expert probabilities by distance before gating. C shows mean gate weights for two neighborhood groups."></a>
</p>

*Figure 4.* Expert 2 received 49.20% of gate weight in the sparser group and 27.26% elsewhere. Expert identities were aligned on validation data. Initial distance coefficients differed across experts. [Estimation and weighting](docs/experts.md) · [Figure data](figures/figure4.csv)

### Computational performance

Two Matpool CPU nodes ran SO-3 with **seed 42** (held-out CPC 50.539% for this seed). S1 is one two-thread process. P2 uses two such processes on one node and D1 uses one per node. All three reuse the same computations. Timings include reading, scoring, writing and verification.

| Workload | Pairs | D1 median | S1 / D1 | P2 / D1 |
|:--|--:|--:|--:|--:|
| Validation, three states | 6,604,963 | 1.386 s | 1.879× | 1.066× |
| Texas stress | 27,588,756 | 5.515 s | 1.992× | 1.219× |

Speedups are medians of eight paired ratios. The stress workload uses real tract geography and synthetic outflow of 100 per origin. At fixed process layouts, reusing sorts and projections sped up direct computation by 1.152× on one node (S0 / S1) and 1.179× on two (D0 / D1).

Relative to P2, the 95% interval was 1.185–1.225× for the statewide stress test and included parity for both small validation subsets.

<p align="center">
  <a href="figures/figure5.pdf"><img src="figures/figure5.png" width="826" alt="Throughput across four workloads and paired speedups of D1 over three one-node configurations, with host-stratified 95 percent intervals."></a>
</p>

*Figure 5.* The first two workloads contain 32 and 256 Texas validation origins. The intervals preserve pairing within host strata. D1 differed from the single-machine reference by at most $3.45\times10^{-15}$ in pair probabilities across all four workloads. [Trials](results/times.csv) · [Intervals](results/effects.csv) · [Numerical agreement](tables/table4.csv)

## Research materials

| Resource | Contents |
|:--|:--|
| [Paper](paper/) · [Figures](figures/) · [Tables](tables/) | Chinese manuscript, Word and LaTeX sources, editable graphics, plotting data and scripts |
| [Data](data/) · [Results](results/) | Source manifests, preprocessing, spatial splits, statistics and measurement definitions |
| [Models](src/models/) · [Distributed inference](src/distributed/) · [Tests](tests/) | Training, prediction, evaluation, CPU benchmarks and numerical tests |

## Reproducibility

The following checks use only repository data. Run in a Python 3.11 environment at the repository root. Generated files go to `runs/`.

```bash
python -m pip install -r figures/requirements.txt
python data/check.py
python results/check.py
python tables/build.py
python examples/compare.py --models DG Context SO3 --metric cpc
```

Model and system experiments require `python -m pip install -r requirements.txt`. The manuscript and detailed protocols are in Chinese.

[Full environment and synthetic example](docs/reproduce.md) · [Training](docs/models.md) · [Two-node execution](docs/distributed.md)

Raw flows, origin totals, fitted weights and historical geographic feature tables are excluded. Reproducing the fitted models requires the matching historical inputs. A current OpenStreetMap extract will not necessarily reproduce them. [Data availability](data/README.md) · [Sources and terms](docs/references.md)

## Citation

*Spatial Opportunity Modeling and Distributed Computation for Large-Scale Mobility Flow Estimation*. Research software and manuscript. [GitHub repository](https://github.com/s7lin9696/mobility-opportunity). Include the commit identifier for the version used.

[References and data attribution](docs/references.md)
