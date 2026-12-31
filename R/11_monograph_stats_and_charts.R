# Script 11: Spatially Valid Formal Statistical Inference
# Computes hypothesis tests from saved out-of-fold predictions while respecting
# spatial autocorrelation, cluster sizes, and multiple-testing control:
#   1. Paired mean-loss tests (Poisson deviance, true predictive log-score, RPS):
#      - Primary: MSOA-weighted spatial block bootstrap (B = 45 England / 15 Glasgow)
#      - Sensitivity: Strictly PSD Wendland-C2 spatial-HAC SEs at 3 distance cutoffs
#      - Descriptive: region / block win counts
#   2. Spatially valid 95% coverage calibration tests (block-bootstrapped CI & p vs 0.95)
#      + per-region coverage min/max range
#   3. Spatially valid paired ROC AUC tests (block-bootstrapped; zero i.i.d. DeLong!)
#      for both observable exceedance Y > floor(1.25*E) and EB-SMR > 1.25 concordance
#   4. Descriptive Random vs. Spatial CV rank concordance (Spearman rho, Kendall tau)
#
# Note: Chapter 2/3/5/6 charts live strictly in R/11b_modern_chapter_charts.R.

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(purrr)
  library(tibble)
  library(cli)
})

source("R/00_helpers.R")
init_benchmark_env()

unit_poisson_deviance <- function(y, mu) {
  mu_safe <- pmax(mu, 1e-12)
  term1 <- ifelse(y > 0, y * log(y / mu_safe), 0)
  2 * (term1 - (y - mu_safe))
}

# Build deterministic contiguous spatial blocks on projected EPSG:27700 coordinates.
build_spatial_blocks <- function(coords, n_blocks, seed_val = BENCHMARK_SEED) {
  set.seed(seed_val)
  km <- stats::kmeans(coords, centers = n_blocks, iter.max = 60L, nstart = 15L)
  as.integer(km$cluster)
}

# Area-weighted (ratio-estimator) spatial block bootstrap for a per-area vector d.
spatial_block_boot_mean <- function(d_vec, blocks, n_boot = 2000L, seed_val = BENCHMARK_SEED) {
  n_b <- length(unique(blocks))
  u_b <- sort(unique(blocks))
  s_b <- vapply(u_b, \(b) sum(d_vec[blocks == b]), numeric(1L))
  cnt_b <- vapply(u_b, \(b) sum(blocks == b), numeric(1L))
  obs_mean <- sum(s_b) / sum(cnt_b)

  set.seed(seed_val)
  idx_mat <- matrix(sample.int(n_b, n_b * n_boot, replace = TRUE), nrow = n_b, ncol = n_boot)
  boot_num <- colSums(matrix(s_b[idx_mat], nrow = n_b, ncol = n_boot))
  boot_den <- colSums(matrix(cnt_b[idx_mat], nrow = n_b, ncol = n_boot))
  boot_means <- boot_num / boot_den

  se <- stats::sd(boot_means)
  ci <- stats::quantile(boot_means, probs = c(0.025, 0.975), names = FALSE)
  t_stat <- if (is.finite(se) && se > 0) obs_mean / se else NA_real_
  p_val <- if (is.finite(t_stat)) 2 * stats::pt(-abs(t_stat), df = n_b - 1L) else NA_real_

  list(
    mean = obs_mean,
    se = se,
    ci_lo = ci[1L],
    ci_hi = ci[2L],
    t_stat = t_stat,
    p_value = p_val,
    n_blocks = n_b
  )
}

# Strictly positive-definite Wendland C2 radial kernel in R^2 for Conley spatial-HAC SEs:
#   K_h(r) = (1 - r / h)_+^4 * (1 + 4 * r / h)
# Evaluated in row chunks to avoid allocating an N x N dense distance matrix.
wendland_hac_se <- function(d_vec, coords, cutoff_m, block_sz = 500L) {
  n <- length(d_vec)
  e <- as.numeric(d_vec - mean(d_vec))
  r2 <- rowSums(coords^2)
  quad_sum <- 0.0

  for (st in seq(1L, n, by = block_sz)) {
    en <- min(st + block_sz - 1L, n)
    d2 <- outer(r2[st:en], r2, "+") - 2 * tcrossprod(coords[st:en, , drop = FALSE], coords)
    u <- sqrt(pmax(d2, 0)) / cutoff_m
    k_mat <- ifelse(u < 1.0, (1.0 - u)^4 * (1.0 + 4.0 * u), 0.0)
    quad_sum <- quad_sum + sum(e[st:en] * as.numeric(k_mat %*% e))
  }
  sqrt(max(quad_sum, 1e-16)) / n
}

paired_loss_test <- function(
  dataset_name,
  regime_name,
  model_a,
  model_b,
  label,
  bundle,
  blocks,
  hac_cutoffs_m,
  loss_type = c("deviance", "logscore", "rps")
) {
  loss_type <- match.arg(loss_type)
  path_a <- file.path(PROJECT_ROOT, "outputs", "predictions", sprintf("%s_%s_%s.rds", dataset_name, regime_name, model_a))
  path_b <- file.path(PROJECT_ROOT, "outputs", "predictions", sprintf("%s_%s_%s.rds", dataset_name, regime_name, model_b))
  if (!file.exists(path_a) || !file.exists(path_b)) return(NULL)

  id_order <- bundle$sf$id
  pa <- readRDS(path_a) |> dplyr::arrange(match(id, id_order))
  pb <- readRDS(path_b) |> dplyr::arrange(match(id, id_order))
  stopifnot(identical(pa$id, id_order), identical(pb$id, id_order))

  if (loss_type == "deviance") {
    la <- unit_poisson_deviance(pa$y_obs, pa$mu_hat)
    lb <- unit_poisson_deviance(pb$y_obs, pb$mu_hat)
  } else if (loss_type == "logscore") {
    if (!("pred_loglik" %in% names(pa)) || !("pred_loglik" %in% names(pb))) return(NULL)
    if (any(!is.finite(pa$pred_loglik)) || any(!is.finite(pb$pred_loglik))) return(NULL)
    la <- -pa$pred_loglik
    lb <- -pb$pred_loglik
  } else {
    if (!("pred_rps" %in% names(pa)) || !("pred_rps" %in% names(pb))) return(NULL)
    if (any(!is.finite(pa$pred_rps)) || any(!is.finite(pb$pred_rps))) return(NULL)
    la <- pa$pred_rps
    lb <- pb$pred_rps
  }

  diff_ab <- lb - la # Negative => model_b improves over model_a
  bb <- spatial_block_boot_mean(diff_ab, blocks, n_boot = 2000L, seed_val = BENCHMARK_SEED)

  # Conley Wendland-C2 spatial-HAC SEs at low / mid / high cutoffs
  hac_ses <- vapply(hac_cutoffs_m, \(h) wendland_hac_se(diff_ab, bundle$coords, h), numeric(1L))
  hac_ps <- 2 * stats::pnorm(-abs(bb$mean / hac_ses))

  # Fold-level descriptive win count (how many regions / spatial blocks model_b improves)
  folds <- sort(unique(pa$fold))
  fold_deltas <- vapply(folds, \(f) mean(diff_ab[pa$fold == f]), numeric(1L))
  folds_won <- sum(fold_deltas < 0)

  tibble::tibble(
    dataset = dataset_name,
    regime = regime_name,
    loss = loss_type,
    comparison = label,
    model_from = model_a,
    model_to = model_b,
    dev_from = mean(la),
    dev_to = mean(lb),
    delta_dev = bb$mean,
    se_block = bb$se,
    boot_lo = bb$ci_lo,
    boot_hi = bb$ci_hi,
    p_value = bb$p_value,
    se_hac_lo = hac_ses[1L],
    se_hac_mid = hac_ses[2L],
    se_hac_hi = hac_ses[3L],
    p_hac_mid = hac_ps[2L],
    folds_won = as.integer(folds_won),
    folds_total = length(folds),
    n_blocks = bb$n_blocks
  )
}

compute_coverage_spatial_test <- function(dataset_name, regime_name, model_name, bundle, blocks) {
  p_path <- file.path(PROJECT_ROOT, "outputs", "predictions", sprintf("%s_%s_%s.rds", dataset_name, regime_name, model_name))
  if (!file.exists(p_path)) return(NULL)
  id_order <- bundle$sf$id
  pr <- readRDS(p_path) |> dplyr::arrange(match(id, id_order))
  ok <- is.finite(pr$lo95) & is.finite(pr$hi95)
  if (!any(ok)) return(NULL)

  cov_ind <- as.numeric(pr$y_obs[ok] >= pr$lo95[ok] & pr$y_obs[ok] <= pr$hi95[ok])
  blk_ok <- blocks[ok]
  bb <- spatial_block_boot_mean(cov_ind, blk_ok, n_boot = 2000L, seed_val = BENCHMARK_SEED)
  t_95 <- if (is.finite(bb$se) && bb$se > 0) (bb$mean - 0.95) / bb$se else NA_real_
  p_95 <- if (is.finite(t_95)) 2 * stats::pt(-abs(t_95), df = bb$n_blocks - 1L) else NA_real_

  fold_covs <- pr[ok, , drop = FALSE] |>
    dplyr::summarise(fc = mean(y_obs >= lo95 & y_obs <= hi95), .by = fold) |>
    dplyr::pull(fc)

  tibble::tibble(
    dataset = dataset_name,
    regime = regime_name,
    model = model_name,
    covered = as.integer(sum(cov_ind)),
    n = length(cov_ind),
    emp_cov = bb$mean,
    se_block = bb$se,
    ci_lo = max(0, bb$ci_lo),
    ci_hi = min(1, bb$ci_hi),
    p_vs_95 = p_95,
    min_fold_cov = min(fold_covs),
    max_fold_cov = max(fold_covs)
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

# Spatially valid paired ROC AUC test via spatial block bootstrap (NO i.i.d. DeLong).
compute_auc_spatial_pair <- function(
  dataset_name,
  bundle,
  blocks,
  model_a,
  model_b,
  label,
  target = c("observable", "eb_concordance")
) {
  target <- match.arg(target)
  pa_path <- file.path(PROJECT_ROOT, "outputs", "predictions", sprintf("%s_spatial_%s.rds", dataset_name, model_a))
  pb_path <- file.path(PROJECT_ROOT, "outputs", "predictions", sprintf("%s_spatial_%s.rds", dataset_name, model_b))
  if (!file.exists(pa_path) || !file.exists(pb_path)) return(NULL)

  id_order <- bundle$sf$id
  pa <- readRDS(pa_path) |> dplyr::arrange(match(id, id_order))
  pb <- readRDS(pb_path) |> dplyr::arrange(match(id, id_order))

  if (target == "observable") {
    if (!("exceed_obs_125" %in% names(pa)) || !("exceed_obs_125" %in% names(pb))) return(NULL)
    if (any(!is.finite(pa$exceed_obs_125)) || any(!is.finite(pb$exceed_obs_125))) return(NULL)
    y <- as.integer(pa$y_obs > floor(1.25 * pa$E_obs))
    sa <- pa$exceed_obs_125
    sb <- pb$exceed_obs_125
    ref_lab <- "Observable Y > floor(1.25*E)"
  } else {
    if (all(!is.finite(pa$exceed_125)) || all(!is.finite(pb$exceed_125))) return(NULL)
    eda <- readRDS(file.path(PROJECT_ROOT, "outputs", "metrics", sprintf("%s_eda_diagnostics.rds", dataset_name)))
    eda_ord <- eda$eda_tbl |> dplyr::arrange(match(id, id_order))
    y <- as.integer(eda_ord$eb_smr > 1.25)
    sa <- pa$exceed_125
    sb <- pb$exceed_125
    ref_lab <- "Hotspot concordance (EB-SMR > 1.25)"
  }

  auc_a <- exact_auc(y, sa)
  auc_b <- exact_auc(y, sb)

  u_b <- sort(unique(blocks))
  n_b <- length(u_b)
  blk_idx <- lapply(u_b, \(b) which(blocks == b))
  set.seed(BENCHMARK_SEED)
  boot_d <- replicate(1000L, {
    sel <- sample.int(n_b, n_b, replace = TRUE)
    idx <- unlist(blk_idx[sel], use.names = FALSE)
    exact_auc(y[idx], sb[idx]) - exact_auc(y[idx], sa[idx])
  })
  se_d <- stats::sd(boot_d, na.rm = TRUE)
  ci_d <- stats::quantile(boot_d, probs = c(0.025, 0.975), na.rm = TRUE, names = FALSE)
  t_val <- if (is.finite(se_d) && se_d > 0) (auc_b - auc_a) / se_d else NA_real_
  p_val <- if (is.finite(t_val)) 2 * stats::pt(-abs(t_val), df = n_b - 1L) else NA_real_

  tibble::tibble(
    dataset = dataset_name,
    target = ref_lab,
    comparison = label,
    model_a = model_a,
    model_b = model_b,
    auc_a = auc_a,
    auc_b = auc_b,
    delta_auc = auc_b - auc_a,
    ci_lo = ci_d[1L],
    ci_hi = ci_d[2L],
    z_stat = t_val,
    p_value = p_val,
    test_method = sprintf("Spatial block bootstrap (B=%d)", n_b)
  )
}

# Descriptive rank concordance across Random vs. Spatial CV (no invalid i.i.d.-over-models p-values).
compute_rank_concordance <- function(sc, dataset_name) {
  r_tbl <- sc |>
    dplyr::filter(regime == "random") |>
    dplyr::select(model, dev_rand = pois_deviance)
  s_tbl <- sc |>
    dplyr::filter(regime == "spatial") |>
    dplyr::select(model, dev_spat = pois_deviance)
  joined <- dplyr::inner_join(r_tbl, s_tbl, by = dplyr::join_by(model)) |>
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
      spearman_rho = stats::cor(joined$dev_rand, joined$dev_spat, method = "spearman"),
      spearman_p = NA_real_,
      kendall_tau = stats::cor(joined$dev_rand, joined$dev_spat, method = "kendall"),
      kendall_p = NA_real_,
      mean_gap = mean(joined$optimism_gap),
      min_gap = min(joined$optimism_gap),
      max_gap = max(joined$optimism_gap)
    ),
    detail = joined
  )
}

cli::cli_h2("Computing spatially valid formal inference")

glasgow_bundle <- readRDS(file.path(PROJECT_ROOT, "data", "processed", "glasgow_bundle.rds"))
england_bundle <- readRDS(file.path(PROJECT_ROOT, "data", "processed", "england_bundle.rds"))
glasgow_scores <- readRDS(file.path(PROJECT_ROOT, "outputs", "metrics", "glasgow_scorecard.rds"))
england_scores <- readRDS(file.path(PROJECT_ROOT, "outputs", "metrics", "england_scorecard.rds"))

blocks_gl <- build_spatial_blocks(glasgow_bundle$coords, n_blocks = 15L)
blocks_en <- build_spatial_blocks(england_bundle$coords, n_blocks = 45L)
hac_gl_m <- c(2000, 4000, 6000)
hac_en_m <- c(25000, 50000, 75000)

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
  list("england", "spatial", "t2_bym2", "t5_prespec_pool", "BYM2 -> Pre-Spec Family Pool"),
  list("england", "spatial", "t5_stack_loo", "t5_eq3_pool", "Nested Stacking -> 3-Model Pool"),
  list("england", "spatial", "t4b_gcn", "t4b_nb_gat", "Poisson GCN -> NB-GATv2"),
  list("england", "random",  "t2_bym2", "t4a_dualgraph", "BYM2 -> Dual-Graph BYM2 (Random)"),
  list("england", "random",  "t2_bym2", "t3_xgb_bym2", "BYM2 -> XGB-BYM2 (Random)")
)

run_paired_family <- function(loss_type) {
  purrr::map(paired_specs, \(s) {
    ds <- s[[1L]]
    paired_loss_test(
      dataset_name = ds,
      regime_name = s[[2L]],
      model_a = s[[3L]],
      model_b = s[[4L]],
      label = s[[5L]],
      bundle = if (ds == "glasgow") glasgow_bundle else england_bundle,
      blocks = if (ds == "glasgow") blocks_gl else blocks_en,
      hac_cutoffs_m = if (ds == "glasgow") hac_gl_m else hac_en_m,
      loss_type = loss_type
    )
  }) |>
    dplyr::bind_rows() |>
    dplyr::mutate(
      p_holm = stats::p.adjust(p_value, method = "holm"),
      p_fdr = stats::p.adjust(p_value, method = "BH"),
      .by = c(dataset, regime)
    )
}

paired_deviance <- run_paired_family("deviance")
paired_logscore <- run_paired_family("logscore")
paired_rps <- run_paired_family("rps")

rank_glasgow <- compute_rank_concordance(glasgow_scores, "glasgow")
rank_england <- compute_rank_concordance(england_scores, "england")

cov_models_gl <- unique(glasgow_scores$model[glasgow_scores$regime == "spatial"])
cov_models_en <- unique(england_scores$model[england_scores$regime == "spatial"])
coverage_tests <- dplyr::bind_rows(
  purrr::map(cov_models_gl, \(m) compute_coverage_spatial_test("glasgow", "spatial", m, glasgow_bundle, blocks_gl)),
  purrr::map(cov_models_en, \(m) compute_coverage_spatial_test("england", "spatial", m, england_bundle, blocks_en))
) |>
  dplyr::mutate(
    p_holm = stats::p.adjust(p_vs_95, method = "holm"),
    p_fdr = stats::p.adjust(p_vs_95, method = "BH"),
    .by = dataset
  )

auc_specs <- list(
  list("t2_bym2", "t5_eq3_pool", "BYM2 vs 3-Model Pool"),
  list("t3_spar_forest", "t5_eq3_pool", "SPAR-Forest vs 3-Model Pool"),
  list("t2_bym2", "t3_xgb_bym2", "BYM2 vs XGB-BYM2"),
  list("t4b_gcn", "t4b_nb_gat", "Poisson GCN vs NB-GATv2"),
  list("t2_pspline_gam", "t2_bym2", "2D P-Spline GAM vs BYM2")
)

auc_observable <- purrr::map(auc_specs, \(s) {
  compute_auc_spatial_pair("england", england_bundle, blocks_en, s[[1L]], s[[2L]], s[[3L]], target = "observable")
}) |> dplyr::bind_rows()

auc_concordance <- purrr::map(auc_specs, \(s) {
  compute_auc_spatial_pair("england", england_bundle, blocks_en, s[[1L]], s[[2L]], s[[3L]], target = "eb_concordance")
}) |> dplyr::bind_rows()

if (nrow(auc_observable) > 0L) {
  auc_observable <- auc_observable |>
    dplyr::mutate(p_holm = stats::p.adjust(p_value, method = "holm"),
                  p_fdr = stats::p.adjust(p_value, method = "BH"))
}
if (nrow(auc_concordance) > 0L) {
  auc_concordance <- auc_concordance |>
    dplyr::mutate(p_holm = stats::p.adjust(p_value, method = "holm"),
                  p_fdr = stats::p.adjust(p_value, method = "BH"))
}

stat_tests <- list(
  paired_deviance = paired_deviance,
  paired_logscore = paired_logscore,
  paired_rps = paired_rps,
  rank_summary = dplyr::bind_rows(rank_glasgow$summary, rank_england$summary),
  rank_glasgow = rank_glasgow$detail,
  rank_england = rank_england$detail,
  coverage_binom = coverage_tests,       # key retained for downstream Quarto compatibility
  delong_roc = auc_concordance,          # key retained; test_method explicitly logs block bootstrap
  auc_observable = auc_observable
)

out_path <- file.path(PROJECT_ROOT, "outputs", "metrics", "statistical_tests.rds")
saveRDS(stat_tests, out_path)
cli::cli_alert_success("Saved spatially valid inference results to {out_path}")

print(dplyr::filter(paired_deviance, dataset == "england", regime == "spatial") |>
        dplyr::select(comparison, delta_dev, boot_lo, boot_hi, p_value, p_hac_mid, p_fdr, folds_won, folds_total),
      n = 20)
