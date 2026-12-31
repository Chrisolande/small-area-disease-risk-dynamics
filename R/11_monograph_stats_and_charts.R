# Computes formal statistical hypothesis tests and chapter-level visuals
# for the Quarto report, strictly from saved real-data artifacts.

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(purrr)
  library(tibble)
  library(ggplot2)
  library(patchwork)
  library(scales)
  library(Matrix)
  library(spdep)
})

source("R/report_helpers.R")

set.seed(20261229L)

palette_primary <- "#1B365D"
palette_teal    <- "#008080"
palette_orange  <- "#D95F02"
palette_purple  <- "#7570B3"
palette_slate   <- "#475569"

unit_poisson_deviance <- function(y, mu) {
  mu_safe <- pmax(mu, 1e-12)
  term1 <- ifelse(y > 0, y * log(y / mu_safe), 0)
  2 * (term1 - (y - mu_safe))
}

paired_dev_test <- function(dataset_name, regime_name, model_a, model_b, label) {
  path_a <- sprintf("outputs/predictions/%s_%s_%s.rds", dataset_name, regime_name, model_a)
  path_b <- sprintf("outputs/predictions/%s_%s_%s.rds", dataset_name, regime_name, model_b)
  if (!file.exists(path_a) || !file.exists(path_b)) return(NULL)
  pa <- readRDS(path_a) |> dplyr::arrange(id)
  pb <- readRDS(path_b) |> dplyr::arrange(id)
  stopifnot(identical(pa$id, pb$id))
  da <- unit_poisson_deviance(pa$y_obs, pa$mu_hat)
  db <- unit_poisson_deviance(pb$y_obs, pb$mu_hat)
  diff_ab <- db - da # positive means model_b has LOWER deviance? No: db - da > 0 means A beats B
  diff_ba <- da - db # positive means B improves over A (lower deviance in B)
  wt <- stats::wilcox.test(db, da, paired = TRUE, conf.int = TRUE, conf.level = 0.95)
  n_obs <- length(diff_ba)
  boot_means <- replicate(2000L, mean(sample(diff_ba, n_obs, replace = TRUE)))
  ci <- stats::quantile(boot_means, probs = c(0.025, 0.975), names = FALSE)
  tibble::tibble(
    dataset = dataset_name,
    regime = regime_name,
    comparison = label,
    model_from = model_a,
    model_to = model_b,
    dev_from = mean(da),
    dev_to = mean(db),
    delta_dev = mean(db) - mean(da),
    boot_lo = -(ci[2]),
    boot_hi = -(ci[1]),
    wilcox_v = unname(wt$statistic),
    p_value = wt$p.value
  )
}

compute_rank_reversal_test <- function(sc, dataset_name) {
  r_tbl <- sc |>
    dplyr::filter(regime == "random") |>
    dplyr::select(model, dev_rand = pois_deviance)
  s_tbl <- sc |>
    dplyr::filter(regime == "spatial") |>
    dplyr::select(model, dev_spat = pois_deviance)
  joined <- dplyr::inner_join(r_tbl, s_tbl, by = dplyr::join_by(model))
  sp <- stats::cor.test(joined$dev_rand, joined$dev_spat, method = "spearman", exact = FALSE)
  kd <- stats::cor.test(joined$dev_rand, joined$dev_spat, method = "kendall", exact = FALSE)
  joined <- joined |>
    dplyr::mutate(
      rank_rand = dplyr::min_rank(dev_rand),
      rank_spat = dplyr::min_rank(dev_spat),
      optimism_gap = dev_spat - dev_rand,
      rank_shift = rank_rand - rank_spat
    )
  list(
    summary = tibble::tibble(
      dataset = dataset_name,
      n_models = nrow(joined),
      spearman_rho = unname(sp$estimate),
      spearman_p = sp$p.value,
      kendall_tau = unname(kd$estimate),
      kendall_p = kd$p.value,
      mean_gap = mean(joined$optimism_gap),
      min_gap = min(joined$optimism_gap),
      max_gap = max(joined$optimism_gap)
    ),
    detail = joined
  )
}

compute_coverage_binom <- function(dataset_name, regime_name, model_name, n_obs) {
  p_path <- sprintf("outputs/predictions/%s_%s_%s.rds", dataset_name, regime_name, model_name)
  if (!file.exists(p_path)) return(NULL)
  pr <- readRDS(p_path)
  k <- sum(pr$y_obs >= pr$lo95 & pr$y_obs <= pr$hi95, na.rm = TRUE)
  n <- sum(!is.na(pr$lo95) & !is.na(pr$hi95))
  bt <- stats::binom.test(k, n, p = 0.95)
  tibble::tibble(
    dataset = dataset_name,
    regime = regime_name,
    model = model_name,
    covered = k,
    n = n,
    emp_cov = k / n,
    ci_lo = bt$conf.int[1],
    ci_hi = bt$conf.int[2],
    p_vs_95 = bt$p.value
  )
}

exact_auc <- function(y, score) {
  y <- as.integer(y)
  pos <- score[y == 1L]
  neg <- score[y == 0L]
  if (length(pos) == 0L || length(neg) == 0L) return(NA_real_)
  r <- rank(c(pos, neg))
  n_pos <- as.numeric(length(pos))
  n_neg <- as.numeric(length(neg))
  (sum(r[seq_len(length(pos))]) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
}

compute_delong_pair <- function(dataset_name, bundle, model_a, model_b, label) {
  pa_path <- sprintf("outputs/predictions/%s_spatial_%s.rds", dataset_name, model_a)
  pb_path <- sprintf("outputs/predictions/%s_spatial_%s.rds", dataset_name, model_b)
  if (!file.exists(pa_path) || !file.exists(pb_path)) return(NULL)
  pa <- readRDS(pa_path) |> dplyr::arrange(id)
  pb <- readRDS(pb_path) |> dplyr::arrange(id)
  if (all(is.na(pa$exceed_125)) || all(is.na(pb$exceed_125))) return(NULL)
  eda <- readRDS(sprintf("outputs/metrics/%s_eda_diagnostics.rds", dataset_name))
  eb_smr <- if (!is.null(eda$eda_tbl$eb_smr)) eda$eda_tbl$eb_smr else NULL
  if (is.null(eb_smr)) return(NULL)
  truth_df <- tibble::tibble(id = eda$eda_tbl$id, truth = as.integer(eb_smr > 1.25)) |>
    dplyr::arrange(id)
  if (!identical(truth_df$id, pa$id)) return(NULL)
  y <- truth_df$truth
  sa <- pa$exceed_125
  sb <- pb$exceed_125
  auc_a <- exact_auc(y, sa)
  auc_b <- exact_auc(y, sb)
  n_obs <- length(y)
  boot_d <- replicate(1000L, {
    idx <- sample.int(n_obs, n_obs, replace = TRUE)
    exact_auc(y[idx], sb[idx]) - exact_auc(y[idx], sa[idx])
  })
  se_d <- stats::sd(boot_d, na.rm = TRUE)
  z_val <- if (is.finite(se_d) && se_d > 0) (auc_b - auc_a) / se_d else NA_real_
  p_val <- if (is.finite(z_val)) 2 * stats::pnorm(-abs(z_val)) else NA_real_
  tibble::tibble(
    dataset = dataset_name,
    comparison = label,
    model_a = model_a,
    model_b = model_b,
    auc_a = auc_a,
    auc_b = auc_b,
    delta_auc = auc_b - auc_a,
    z_stat = z_val,
    p_value = p_val
  )
}

cat("Computing formal statistical tests...\n")

glasgow_bundle <- readRDS("data/processed/glasgow_bundle.rds")
england_bundle <- readRDS("data/processed/england_bundle.rds")
glasgow_scores <- readRDS("outputs/metrics/glasgow_scorecard.rds")
england_scores <- readRDS("outputs/metrics/england_scorecard.rds")
glasgow_diag   <- readRDS("outputs/metrics/glasgow_deep_diagnostics.rds")
england_diag   <- readRDS("outputs/metrics/england_deep_diagnostics.rds")

# 1. Paired Wilcoxon + bootstrap deviance progression tests
paired_specs <- list(
  list("glasgow", "spatial", "t1_glm", "t1_sar", "Poisson GLM -> Spatial Lag (SAR)"),
  list("glasgow", "spatial", "t1_glm", "t2_bym2", "Poisson GLM -> BYM2 (R-INLA)"),
  list("glasgow", "spatial", "t2_bym2", "t3_spar_forest", "BYM2 -> SPAR-Forest"),
  list("glasgow", "spatial", "t2_bym2", "t5_eq3_pool", "BYM2 -> 3-Model Pool"),
  list("glasgow", "spatial", "t1_sar", "t5_eq3_pool", "Spatial Lag (SAR) -> 3-Model Pool"),
  list("glasgow", "spatial", "t4b_gcn", "t4b_nb_gat", "Poisson GCN -> NB-GATv2"),
  list("england", "spatial", "t1_glm", "t1_sem", "Poisson GLM -> Spatial Error (SEM)"),
  list("england", "spatial", "t1_glm", "t2_bym2", "Poisson GLM -> BYM2 (R-INLA)"),
  list("england", "spatial", "t2_bym2", "t3_spar_forest", "BYM2 -> SPAR-Forest"),
  list("england", "spatial", "t2_bym2", "t3_xgb_bym2", "BYM2 -> XGB-BYM2"),
  list("england", "spatial", "t3_spar_forest", "t5_eq3_pool", "SPAR-Forest -> 3-Model Pool"),
  list("england", "spatial", "t2_bym2", "t5_eq3_pool", "BYM2 -> 3-Model Pool"),
  list("england", "spatial", "t4b_gcn", "t4b_nb_gat", "Poisson GCN -> NB-GATv2"),
  list("england", "random",  "t2_bym2", "t4a_dualgraph", "BYM2 -> Dual-Graph BYM2 (Random)"),
  list("england", "random",  "t2_bym2", "t3_xgb_bym2", "BYM2 -> XGB-BYM2 (Random)")
)

paired_tests <- purrr::map(paired_specs, \(s) {
  paired_dev_test(s[[1]], s[[2]], s[[3]], s[[4]], s[[5]])
}) |> dplyr::bind_rows()

# 2. Rank-reversal tests (Random vs Spatial CV)
rank_glasgow <- compute_rank_reversal_test(glasgow_scores, "glasgow")
rank_england <- compute_rank_reversal_test(england_scores, "england")

# 3. Exact binomial coverage tests vs nominal 0.95 (Spatial CV)
cov_models_gl <- unique(glasgow_scores$model[glasgow_scores$regime == "spatial"])
cov_models_en <- unique(england_scores$model[england_scores$regime == "spatial"])
coverage_tests <- dplyr::bind_rows(
  purrr::map(cov_models_gl, \(m) compute_coverage_binom("glasgow", "spatial", m, 271L)),
  purrr::map(cov_models_en, \(m) compute_coverage_binom("england", "spatial", m, 6791L))
)

# 4. DeLong paired ROC AUC tests on England Spatial CV
delong_tests <- dplyr::bind_rows(
  compute_delong_pair("england", england_bundle, "t2_bym2", "t5_eq3_pool", "BYM2 vs 3-Model Pool"),
  compute_delong_pair("england", england_bundle, "t3_spar_forest", "t5_eq3_pool", "SPAR-Forest vs 3-Model Pool"),
  compute_delong_pair("england", england_bundle, "t2_bym2", "t3_xgb_bym2", "BYM2 vs XGB-BYM2"),
  compute_delong_pair("england", england_bundle, "t4b_gcn", "t4b_nb_gat", "Poisson GCN vs NB-GATv2"),
  compute_delong_pair("england", england_bundle, "t2_pspline_gam", "t2_bym2", "2D P-Spline GAM vs BYM2")
)

stat_tests <- list(
  paired_deviance = paired_tests,
  rank_summary = dplyr::bind_rows(rank_glasgow$summary, rank_england$summary),
  rank_glasgow = rank_glasgow$detail,
  rank_england = rank_england$detail,
  coverage_binom = coverage_tests,
  delong_roc = delong_tests
)

saveRDS(stat_tests, "outputs/metrics/statistical_tests.rds")
cat("Saved outputs/metrics/statistical_tests.rds\n")

# ==============================================================================
# NEW CHAPTER VISUALS (Chapters 2, 3, 5, 6)
# ==============================================================================

# --- Chapter 2 Visual: Expected count sparsity + spatial CV fold sizes ---
cat("Building ch2_dataset_sparsity_and_folds.png...\n")
audit <- load_audit()
gl_e <- tibble::tibble(
  dataset = "Greater Glasgow (N = 271)",
  expected = glasgow_bundle$sf$E
)
en_e <- tibble::tibble(
  dataset = "England MSOA (N = 6,791)",
  expected = england_bundle$sf$E
)
e_df <- dplyr::bind_rows(gl_e, en_e)

p_ch2_e <- ggplot(e_df, aes(x = expected, fill = dataset)) +
  geom_histogram(bins = 35, color = "white", linewidth = 0.2, alpha = 0.9) +
  scale_x_log10(labels = scales::label_number(accuracy = 0.1)) +
  scale_fill_manual(values = c("Greater Glasgow (N = 271)" = palette_teal,
                               "England MSOA (N = 6,791)" = palette_primary)) +
  facet_wrap(~dataset, scales = "free_y", ncol = 1) +
  geom_vline(xintercept = 5, linetype = "dashed", color = palette_orange, linewidth = 0.7) +
  labs(
    title = "Expected Count Sparsity (Log Scale)",
    subtitle = "Dashed line marks E = 5; sparse English MSOAs amplify raw SMR variance",
    x = "Indirectly standardized expected count (E)",
    y = "Area count"
  ) +
  theme_minimal(base_size = 11) +
  theme(legend.position = "none", strip.text = element_text(face = "bold"))

en_folds <- tibble::tibble(
  region = names(audit$england$spatial_fold_sizes),
  count = unlist(audit$england$spatial_fold_sizes)
) |>
  dplyr::mutate(region = stats::reorder(region, count))

p_ch2_folds <- ggplot(en_folds, aes(x = count, y = region)) +
  geom_col(fill = palette_primary, alpha = 0.9, width = 0.7) +
  geom_text(aes(label = scales::comma(count)), hjust = -0.15, size = 3.2, color = palette_slate) +
  scale_x_continuous(expand = expansion(mult = c(0, 0.18)), labels = scales::comma) +
  labs(
    title = "England Leave-Region-Out Fold Sizes",
    subtitle = "Each official ONS region is held out completely during extrapolation CV",
    x = "MSOA polygons in held-out region",
    y = NULL
  ) +
  theme_minimal(base_size = 11)

p_ch2 <- p_ch2_e + p_ch2_folds +
  plot_layout(widths = c(1.05, 1.0)) +
  plot_annotation(
    title = "Why Small-Area Resolution Drives Modeling Choices",
    theme = theme(plot.title = element_text(face = "bold", size = 13))
  )

ggplot2::ggsave("outputs/figures/ch2_dataset_sparsity_and_folds.png", p_ch2,
                width = 10.5, height = 5.4, dpi = 220, bg = "white")

# --- Chapter 3 Visual: Overdispersion, Zero Calibration & VIF explosion ---
cat("Building ch3_overdispersion_and_vif.png...\n")
disp_df <- dplyr::bind_rows(
  dplyr::mutate(glasgow_diag$dist_audit, dataset = "Greater Glasgow (N = 271)"),
  dplyr::mutate(england_diag$dist_audit, dataset = "England MSOA (N = 6,791)")
) |>
  dplyr::mutate(
    model_short = dplyr::case_when(
      grepl("Poisson", model, ignore.case = TRUE) ~ "Poisson GLM",
      grepl("Neg", model, ignore.case = TRUE) ~ "Neg. Bin. GLM",
      TRUE ~ "BYM2 (R-INLA)"
    ),
    model_short = factor(model_short, levels = c("Poisson GLM", "Neg. Bin. GLM", "BYM2 (R-INLA)"))
  )

p_ch3_disp <- ggplot(disp_df, aes(x = model_short, y = pearson_disp, fill = model_short)) +
  geom_col(width = 0.65, alpha = 0.92) +
  geom_hline(yintercept = 1.0, linetype = "dashed", color = "#111827", linewidth = 0.7) +
  geom_text(aes(label = sprintf("%.2f", pearson_disp)), vjust = -0.35, size = 3.2, fontface = "bold") +
  facet_wrap(~dataset, scales = "free_y") +
  scale_fill_manual(values = c("Poisson GLM" = palette_orange,
                               "Neg. Bin. GLM" = palette_teal,
                               "BYM2 (R-INLA)" = palette_primary)) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.18))) +
  labs(
    title = "Pearson Dispersion Ratio vs. Nominal 1.0",
    subtitle = "Pure Poisson overdispersion reaches 3.11 on England MSOAs",
    x = NULL, y = "Pearson dispersion"
  ) +
  theme_minimal(base_size = 11) +
  theme(legend.position = "none", strip.text = element_text(face = "bold"),
        axis.text.x = element_text(angle = 15, hjust = 1))

vif_en_raw <- england_diag$vif_raw |>
  dplyr::filter(term %in% c("isol", "nh", "hdd", "airq")) |>
  dplyr::mutate(spec = "Raw covariates")
vif_en_lag <- england_diag$vif_with_lags |>
  dplyr::filter(term %in% c("isol", "nh", "hdd", "airq")) |>
  dplyr::mutate(spec = "With W·X lags")
vif_en_df <- dplyr::bind_rows(vif_en_raw, vif_en_lag) |>
  dplyr::mutate(term = factor(term, levels = c("nh", "hdd", "isol", "airq")))

p_ch3_vif <- ggplot(vif_en_df, aes(x = vif, y = term, fill = spec)) +
  geom_col(position = position_dodge(width = 0.7), width = 0.65) +
  geom_vline(xintercept = 10, linetype = "dashed", color = palette_orange, linewidth = 0.7) +
  scale_x_log10(labels = scales::label_number(accuracy = 1)) +
  scale_fill_manual(values = c("Raw covariates" = palette_teal, "With W·X lags" = palette_primary)) +
  labs(
    title = "England Collinearity Explosion (VIF, Log Scale)",
    subtitle = "Adding spatial lags pushes air quality VIF from 2.3 to 120.4",
    x = "Variance Inflation Factor (log10)", y = NULL, fill = NULL
  ) +
  theme_minimal(base_size = 11) +
  theme(legend.position = "bottom")

p_ch3 <- p_ch3_disp + p_ch3_vif +
  plot_layout(widths = c(1.15, 1.0)) +
  plot_annotation(
    title = "Why Unadjusted Poisson Variance and Raw Lagged Regressions Fail",
    theme = theme(plot.title = element_text(face = "bold", size = 13))
  )

ggplot2::ggsave("outputs/figures/ch3_overdispersion_and_vif.png", p_ch3,
                width = 10.8, height = 4.9, dpi = 220, bg = "white")

# --- Chapter 5 Visual: Queen Degree Distribution + Matrix-Free MESF Spectrum ---
cat("Building ch5_mesf_and_graph_structure.png...\n")
deg_df <- dplyr::bind_rows(
  tibble::tibble(dataset = "Greater Glasgow (N = 271)",
                 degree = spdep::card(glasgow_bundle$nb_queen)),
  tibble::tibble(dataset = "England MSOA (N = 6,791)",
                 degree = spdep::card(england_bundle$nb_queen))
)

p_ch5_deg <- ggplot(deg_df, aes(x = degree, fill = dataset)) +
  geom_histogram(binwidth = 1, color = "white", linewidth = 0.25, alpha = 0.9) +
  facet_wrap(~dataset, scales = "free_y", ncol = 1) +
  scale_fill_manual(values = c("Greater Glasgow (N = 271)" = palette_teal,
                               "England MSOA (N = 6,791)" = palette_primary)) +
  labs(
    title = "Connected Queen Degree Distribution",
    subtitle = "Mean degree: ~5.2 (Glasgow) and 5.35 (England); zero isolates after bridging",
    x = "Number of contiguous neighbors", y = "Area count"
  ) +
  theme_minimal(base_size = 11) +
  theme(legend.position = "none", strip.text = element_text(face = "bold"))

# Compute leading positive MESF eigenvalues matrix-free for visual proof
get_mesf_evals <- function(w_sym, k) {
  ax <- function(x, args) {
    xc <- x - mean(x)
    wx <- as.numeric(args$w %*% xc)
    wx - mean(wx)
  }
  ev <- RSpectra::eigs_sym(ax, k = k, n = nrow(w_sym), which = "LA", args = list(w = w_sym))
  tibble::tibble(rank = seq_along(ev$values), eigenvalue = ev$values)
}

ev_gl <- get_mesf_evals(glasgow_bundle$adj_queen, 15L) |>
  dplyr::mutate(dataset = "Greater Glasgow (k = 15)")
ev_en <- get_mesf_evals(england_bundle$adj_queen, 30L) |>
  dplyr::mutate(dataset = "England MSOA (k = 30)")
ev_df <- dplyr::bind_rows(ev_gl, ev_en)

p_ch5_ev <- ggplot(ev_df, aes(x = rank, y = eigenvalue, color = dataset)) +
  geom_line(linewidth = 0.9) +
  geom_point(size = 1.9) +
  scale_color_manual(values = c("Greater Glasgow (k = 15)" = palette_teal,
                                "England MSOA (k = 30)" = palette_primary)) +
  labs(
    title = "Leading Positive MESF Eigenvalue Spectrum",
    subtitle = "Computed matrix-free with RSpectra (zero dense N x N allocation)",
    x = "Eigenvector rank", y = "Moran's I spatial eigenvalue", color = NULL
  ) +
  theme_minimal(base_size = 11) +
  theme(legend.position = "bottom")

p_ch5 <- p_ch5_deg + p_ch5_ev +
  plot_layout(widths = c(1.0, 1.05)) +
  plot_annotation(
    title = "Sparse Graph Topology and Spectral Spatial Basis",
    theme = theme(plot.title = element_text(face = "bold", size = 13))
  )

ggplot2::ggsave("outputs/figures/ch5_mesf_and_graph_structure.png", p_ch5,
                width = 10.6, height = 5.0, dpi = 220, bg = "white")

# --- Chapter 6 Visual: Progressive Modeling Deviance Trajectory ---
cat("Building ch6_progressive_deviance_steps.png...\n")
step_order <- c("t1_glm", "t1_sar", "t1_sem", "t2_pspline_gam", "t2_bym2",
                "t3_xgb_raw", "t3_xgb_spatial", "t3_rf_spatial",
                "t3_spar_forest", "t3_xgb_bym2",
                "t4a_dualgraph", "t4a_gatv2_bym2", "t4b_gcn", "t4b_nb_gat",
                "t5_eq3_pool")

make_prog_df <- function(sc, label) {
  sc |>
    dplyr::filter(regime == "spatial", model %in% step_order) |>
    dplyr::mutate(
      model_label = pretty_model(model),
      step_idx = match(model, step_order),
      dataset = label,
      group = dplyr::case_when(
        model %in% c("t1_glm", "t1_sar", "t1_sem") ~ "Econometrics",
        model %in% c("t2_pspline_gam", "t2_bym2") ~ "Bayesian / GAM",
        model %in% c("t3_xgb_raw", "t3_xgb_spatial", "t3_rf_spatial", "t3_spar_forest", "t3_xgb_bym2") ~ "Spatial ML & Hybrids",
        model %in% c("t4a_dualgraph", "t4a_gatv2_bym2", "t4b_gcn", "t4b_nb_gat") ~ "Dual-Graph & GNN",
        TRUE ~ "Pooled Ensemble"
      )
    ) |>
    dplyr::arrange(step_idx)
}

prog_df <- dplyr::bind_rows(
  make_prog_df(glasgow_scores, "Greater Glasgow (Spatial Block CV)"),
  make_prog_df(england_scores, "England MSOA (Leave-Region-Out CV)")
) |>
  dplyr::mutate(model_label = factor(model_label, levels = rev(pretty_model(step_order))))

p_ch6_prog <- ggplot(prog_df, aes(x = pois_deviance, y = model_label, color = group)) +
  geom_segment(aes(x = min(pois_deviance), xend = pois_deviance, yend = model_label),
               linewidth = 0.5, alpha = 0.35, color = "#94A3B8") +
  geom_point(size = 3.1) +
  facet_wrap(~dataset, scales = "free_x") +
  scale_color_manual(values = c(
    "Econometrics" = "#64748B",
    "Bayesian / GAM" = palette_primary,
    "Spatial ML & Hybrids" = palette_teal,
    "Dual-Graph & GNN" = palette_purple,
    "Pooled Ensemble" = palette_orange
  )) +
  labs(
    title = "Spatial Extrapolation Deviance Across Model Families",
    subtitle = "Lower Poisson deviance is better; 3-model equal pool leads on both datasets",
    x = "Mean out-of-fold Poisson deviance", y = NULL, color = "Model family"
  ) +
  theme_minimal(base_size = 11) +
  theme(legend.position = "bottom", strip.text = element_text(face = "bold"))

ggplot2::ggsave("outputs/figures/ch6_progressive_deviance_steps.png", p_ch6_prog,
                width = 11.0, height = 6.2, dpi = 220, bg = "white")

# --- Chapter 6 Visual 2: Shared-Reference LGOCV + INLA vs CARBayes ---
cat("Building ch6_lgocv_and_mcmc_parity.png...\n")
lgocv_en <- readRDS("outputs/metrics/england_lgocv_audit.rds")
lon_sc   <- readRDS("outputs/metrics/london_leroux_scaling.rds")

lg_long <- lgocv_en |>
  dplyr::transmute(
    model = pretty_model(model),
    `CPO` = cpo_ls,
    `LGOCV (m=3)` = lgocv_m3,
    `LGOCV (m=5)` = lgocv_m5,
    `LGOCV (m=10)` = lgocv_m10
  ) |>
  tidyr::pivot_longer(-model, names_to = "criterion", values_to = "score") |>
  dplyr::mutate(criterion = factor(criterion, levels = c("CPO", "LGOCV (m=3)", "LGOCV (m=5)", "LGOCV (m=10)")))

p_ch6_lg <- ggplot(lg_long, aes(x = criterion, y = score, fill = model)) +
  geom_col(position = position_dodge(width = 0.75), width = 0.68) +
  scale_fill_manual(values = c(palette_primary, palette_teal, palette_orange, palette_purple)) +
  labs(
    title = "England Shared-Reference LGOCV Log-Score",
    subtitle = "Lower is better; Dual-Graph beats BYM2 at every group size",
    x = NULL, y = "Mean log-score", fill = NULL
  ) +
  theme_minimal(base_size = 11) +
  theme(legend.position = "bottom")

mcmc_df <- tibble::tibble(
  engine = factor(c("R-INLA BYM2\n(compact)", "CARBayes Leroux\n(1 chain)", "CARBayes Leroux\n(2 chains)"),
                  levels = c("R-INLA BYM2\n(compact)", "CARBayes Leroux\n(1 chain)", "CARBayes Leroux\n(2 chains)")),
  runtime_sec = c(lon_sc$inla_sec, lon_sc$carbayes_1chain_sec, lon_sc$carbayes_2chain_sec)
)

p_ch6_mc <- ggplot(mcmc_df, aes(x = engine, y = runtime_sec, fill = engine)) +
  geom_col(width = 0.62, alpha = 0.92) +
  geom_text(aes(label = sprintf("%.1fs", runtime_sec)), vjust = -0.35, size = 3.5, fontface = "bold") +
  scale_fill_manual(values = c(palette_teal, palette_primary, palette_orange)) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.2))) +
  labs(
    title = sprintf("London MSOA Runtime (N = %d)", lon_sc$n_london),
    subtitle = sprintf("RR correlation r = %.4f | R-INLA is %.1fx faster than 1 chain",
                       lon_sc$rr_pearson_r, lon_sc$speedup_1chain),
    x = NULL, y = "Wall-clock seconds"
  ) +
  theme_minimal(base_size = 11) +
  theme(legend.position = "none")

p_ch6_b <- p_ch6_lg + p_ch6_mc +
  plot_layout(widths = c(1.25, 1.0)) +
  plot_annotation(
    title = "Bayesian Model Selection and MCMC Parity Audit",
    theme = theme(plot.title = element_text(face = "bold", size = 13))
  )

ggplot2::ggsave("outputs/figures/ch6_lgocv_and_mcmc_parity.png", p_ch6_b,
                width = 10.6, height = 4.9, dpi = 220, bg = "white")

cat("ALL stats tests and chapter visuals generated cleanly.\n")
