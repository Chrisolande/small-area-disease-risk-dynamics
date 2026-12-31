<h1 align="center">Small-Area Disease Risk Dynamics</h1>

<p align="center">
  <a href="https://www.r-project.org/"><img src="https://img.shields.io/badge/R-4.4%2B-276DC3?logo=r&logoColor=white" alt="R"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch"></a>
  <a href="https://quarto.org/"><img src="https://img.shields.io/badge/Quarto-Book-75AADB?logo=quarto&logoColor=white" alt="Quarto"></a>
  <a href="https://www.r-inla.org/"><img src="https://img.shields.io/badge/R--INLA-BYM2-0D9488" alt="R-INLA"></a>
</p>

<p align="center"><img src="outputs/figures/england_fig4_rr_atlas.png" alt="Out-of-fold England MSOA relative risk atlas across classical, Bayesian, hybrid ML, graph neural, and pooled ensemble models" width="100%"></p>

Comparative statistical analysis of small-area disease counts across **Greater Glasgow** (2010 respiratory hospitalizations, $N = 271$) and **England MSOAs** (2020 COVID-19 Wave 1 mortality, $N = 6{,}791$), plus a London subset ($N = 983$) for exact MCMC scaling checks. All five modeling families run on identical connected Queen contiguity graphs, locked cross-validation splits, and train-only preprocessing.

| Model | Dataset (Spatial CV) | Deviance | RMSE | RR wRMSE | Moran's *I* | Cov95 | WIS95 | Time (s) |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **3-Model Log-Linear Pool** | England LRO ($N=6{,}791$) | **2.892** | **4.84** | **0.68** | 0.157 | 96.8% | **1.526** | 4,026 |
| **SPAR-Forest** | England LRO ($N=6{,}791$) | 2.961 | 4.88 | 0.69 | **0.157** | 97.6% | - | - |
| **BYM2 (`R-INLA`)** | England LRO ($N=6{,}791$) | 2.971 | 4.91 | 0.69 | 0.161 | **94.9%** | - | 658 |
| **XGB-BYM2** | England LRO ($N=6{,}791$) | 2.976 | 4.90 | 0.69 | - | 97.7% | - | - |
| **NB-GATv2 (PyTorch T4)** | England LRO ($N=6{,}791$) | 3.195 | - | - | - | 93.8% | 1.650 | **25-26** |
| **3-Model Log-Linear Pool** | Glasgow Block ($N=271$) | **3.269** | **16.61** | **0.17** | 0.131 | 97.8% | **5.541** | - |
| **Spatial Lag (`SAR`)** | Glasgow Block ($N=271$) | 3.320 | 16.89 | 0.17 | 0.144 | **94.8%** | 5.637 | 13.1 |
| **BYM2 (`R-INLA`)** | Glasgow Block ($N=271$) | 3.389 | 16.93 | 0.17 | 0.100 | 93.4% | 5.601 | 75.5 |

Metrics come directly from [england_scorecard.csv](outputs/metrics/england_scorecard.csv) and [glasgow_scorecard.csv](outputs/metrics/glasgow_scorecard.csv). The 3-Model Pool averages `BYM2 + SPAR-Forest + XGB-BYM2` via equal 1/3 geometric mean with zero fitted meta-weights.

## Key findings

- **Pooling beats single-model complexity.** On England Leave-Region-Out CV, the zero-parameter 3-Model Pool lowers Poisson deviance by `-0.078` vs. BYM2 (`p = 0.0089`, paired Wilcoxon) and `-0.069` vs. SPAR-Forest (`p = 3.5e-11`), raises exceedance AUC to `0.773` (`z = 4.62, p < 0.001`), and wins six of nine English regions.
- **Random CV hides optimism bias and reorders winners.** Shifting from random 5-fold CV to regional hold-outs adds `+0.454` deviance on average (up to `+0.691`) and drops Kendall's rank correlation to `0.371` (`p = 0.054`).
- **Count likelihood matters more than neural attention.** England counts show `3.11x` Pearson overdispersion under a Poisson GLM. Pure-Poisson `2D P-Spline GAM` (`80.1%`) and `Poisson GCN` (`80.3%`) fail nominal 95% coverage (`p < 0.001`); switching to a Negative Binomial head (`NB-GATv2`) raises raw coverage to `93.8%` on England and `95.9%` (`p = 0.577`) on Glasgow.
- **Opposite classical mechanisms and scaling limits.** Anselin robust LM tests favor Spatial Lag (`SAR`) on Glasgow and Spatial Error (`SEM`) on England. On London MSOAs (`N = 983`), `R-INLA` matches `CARBayes` MCMC (`r = 0.998`) at `5.7x` the speed (`17.2s` vs. `98.2s`), while partitioned `bigDM` fits all 6,791 English MSOAs in `90.9s` (`515 MB` RAM).

<p align="center"><img src="outputs/figures/ch6_progressive_deviance_steps.png" alt="Spatial extrapolation Poisson deviance relative to BYM2 across England MSOAs and Greater Glasgow" width="100%"></p>

## Pipeline

```bash
# 1. Fetch data, build connected Queen graph, and lock CV folds
Rscript scripts/fetch_data.R
Rscript R/01_prep_and_weights.R

# 2. Fit models across all five families
Rscript R/02_tier1_classical.R
Rscript R/03_tier2_bayesian.R
Rscript R/04_tier3_spatial_ml.R
Rscript R/05_tier4_dl_bridge.R   # calls python/poisson_gcn.py (pass --only-gcn to skip Dual-Graph)
Rscript R/05b_t4b_nb_gat_bridge.R # calls python/nb_gatv2.py (use Kaggle T4 GPU for England)
Rscript R/05c_ensemble_pool.R     # zero-parameter equal 1/3 log-linear pool (law-of-total-variance PI)

# 3. Evaluate scorecards, formal hypothesis tests, and publication visuals
Rscript R/06_evaluate_compare.R
Rscript R/07_publication_figures.R
Rscript R/08_deep_diagnostics.R
Rscript R/09_monograph_figures.R
Rscript R/10_synthesis_figures.R
Rscript R/11_monograph_stats_and_charts.R
Rscript R/11b_modern_chapter_charts.R
Rscript R/12_esda_figures.R

# 4. Render Quarto book to docs/
quarto render
```

The global seed is locked to `20261229L` across R and Python. Sparse matrices (`Matrix`, `RSpectra`, `R-INLA` compact mode, `torch.sparse`) keep local CPU baselines within `7.1 GiB` RAM.

## Repository layout

- `R/`: modeling, evaluation, formal tests, and figure generation scripts
- `python/`: sparse PyTorch graph models (`poisson_gcn.py`, `nb_gatv2.py`)
- `chapters/`, `index.qmd`, `_quarto.yml`: Quarto book source
- `docs/`: rendered HTML book
- `outputs/metrics/`: compact scorecards, diagnostics, and hypothesis-test outputs
- `outputs/figures/`: publication figures (PNG/SVG)

## Data sources

- Greater Glasgow respiratory hospitalizations (2010): `CARBayesdata` R package.
- England MSOA COVID-19 Wave 1 mortality (2020): `spatialstatisticsupna/DBSC_RR_article`.

*For statistical research and public-health methodology evaluation.*
