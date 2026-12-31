<h1 align="center">Small-Area Disease Risk Dynamics</h1>

<p align="center">
  <a href="https://www.r-project.org/"><img src="https://img.shields.io/badge/R-4.4%2B-276DC3?logo=r&logoColor=white" alt="R"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch"></a>
  <a href="https://quarto.org/"><img src="https://img.shields.io/badge/Quarto-Book-75AADB?logo=quarto&logoColor=white" alt="Quarto"></a>
  <a href="https://www.r-inla.org/"><img src="https://img.shields.io/badge/R--INLA-BYM2-0D9488" alt="R-INLA"></a>
</p>

<p align="center"><img src="outputs/figures/england_fig4_rr_atlas.png" alt="Out-of-fold England MSOA relative risk atlas across classical, Bayesian, hybrid ML, graph neural, and pooled ensemble models" width="100%"></p>

Comparative statistical analysis of small-area disease counts across **Greater Glasgow** (2010 respiratory hospitalizations, $N = 271$) and **England MSOAs** (2020 COVID-19 Wave 1 mortality, $N = 6{,}791$), plus a London subset ($N = 983$) for exact MCMC scaling checks. All five modeling families run on identical connected Queen contiguity graphs, locked cross-validation splits, and train-only preprocessing.

| Model | Dataset (Spatial CV) | Deviance | Log-Score | RPS | RMSE | Cov95 | WIS95 | Time (s) |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pre-Spec Family Pool** | England LRO ($N=6{,}791$) | **2.91** | **2.79** | **2.48** | **4.84** | **95.8%** | **1.53** | — |
| **3-Model Log-Linear Pool** | England LRO ($N=6{,}791$) | 2.97 | 2.80 | 2.50 | 4.89 | 95.4% | 1.54 | — |
| **Nested Bayesian Stack** | England LRO ($N=6{,}791$) | 2.98 | 2.80 | 2.51 | 4.89 | 95.5% | 1.55 | — |
| **BYM2 (`R-INLA`)** | England LRO ($N=6{,}791$) | 2.99 | 2.80 | 2.51 | 4.91 | 94.6% | 1.55 | 63/fold |
| **XGB-BYM2** | England LRO ($N=6{,}791$) | 3.06 | 2.81 | 2.54 | 4.95 | 94.3% | 1.56 | 72/fold |
| **SPAR-Forest** | England LRO ($N=6{,}791$) | 3.09 | 2.82 | 2.56 | 4.97 | 94.6% | 1.57 | 75/fold |
| **NB-GATv2 (PyTorch T4)** | England LRO ($N=6{,}791$) | 3.18 | 2.85 | 2.58 | 5.01 | 93.7% | 1.64 | **~25** |
| **Nested Bayesian Stack** | Glasgow Block ($N=271$) | **3.05** | 4.13 | **8.68** | **15.8** | 96.7% | **5.35** | — |
| **3-Model Log-Linear Pool** | Glasgow Block ($N=271$) | 3.09 | **4.12** | 8.75 | 16.0 | 96.3% | 5.39 | — |
| **XGB-BYM2** | Glasgow Block ($N=271$) | 3.19 | 4.14 | 8.90 | 16.2 | 93.4% | 5.48 | — |
| **BYM2 (`R-INLA`)** | Glasgow Block ($N=271$) | 3.36 | 4.15 | 8.97 | 16.8 | 93.7% | 5.63 | — |

Metrics come directly from [england_scorecard.csv](outputs/metrics/england_scorecard.csv) and [glasgow_scorecard.csv](outputs/metrics/glasgow_scorecard.csv). The Pre-Spec Family Pool combines one model per family (`BYM2 + SPAR-Forest + NB-GATv2`) via equal 1/3 geometric mean with zero fitted meta-weights.

## Key findings

- **Zero-selection-bias pooling beats every single model.** On England Leave-Region-Out CV, the pre-specified one-per-family pool (`BYM2 + SPAR-Forest + NB-GATv2`) leads across deviance (`2.91`), predictive log-score (`2.79`), discrete RPS (`2.48`), RMSE (`4.84`), raw `WIS95` (`1.53`), NB-conformal `WIS95` (`1.54`), and observable exceedance AUC (`0.780`, 95% block-bootstrap CI `[0.744, 0.808]`). On Glasgow Spatial CV, nested Bayesian predictive-density stacking leads (`3.05` dev, `8.68` RPS, `5.35` WIS95), with `XGB-BYM2` as the top single model (`3.19`).
- **Random CV hides optimism bias and reorders winners.** Shifting from random 5-fold CV to regional hold-outs adds `+0.488` deviance on average (range `+0.103` to `+0.690`) and drops Kendall's rank correlation to `0.333` (`Spearman = 0.482`).
- **Count likelihood matters more than neural attention.** England counts show `3.11x` Pearson overdispersion under a Poisson GLM. Pure-Poisson `2D P-Spline GAM` (`80.3%`) and `Poisson GCN` (`78.1%`) fail nominal 95% coverage (`PIT SD = 0.360–0.362`); switching to a Negative Binomial head lifts raw coverage to `94.1%` (`NB-GAM`) and `93.7%` (`NB-GATv2`).
- **Spatial confounding, AOA limits, and scaling.** Under `Spatial+` (Dupont et al., 2022), `79.0%` of England `airq` variance is smooth geography and its slope collapses from `0.099` (`GLM`) → `0.065` (`BYM2`) → `0.007` (`Spatial+`). Under Meyer & Pebesma's (2021) Area of Applicability audit, `80.9%` of London MSOAs lie outside the rest of England's covariate hull (`DI = 0.426` vs. `0.058–0.087` elsewhere), explaining why tree pooling loses to `BYM2` inside London. On London MSOAs (`N = 983`), `R-INLA` matches `CARBayes` MCMC (`r = 0.998`) at `12.8x` speedup, while partitioned `bigDM` fits all 6,791 English MSOAs in `105.7s`.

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
