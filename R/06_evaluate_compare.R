# Script 06: Unified Proper-Scoring Evaluation Scorecard & Stratified Conformal Audit
# Evaluates every prediction file matching outputs/predictions/<dataset>_*.rds:
#   1. Proper Count Scores : Mean Poisson Deviance (mean score), True Predictive
#                            Log-Score (-mean(pred_loglik)), Discrete RPS (Czado 2009)
#   2. Point Accuracy      : Count RMSE, MAE, E-weighted RR RMSE
#   3. Hotspot Concordance : Top-10% Precision@10% & Jaccard vs EB-SMR, Full BYM2, High-E
#   4. Residual Dependence : OOF Pearson-residual Global Moran's I (W_queen & W_knn6)
#   5. Uncertainty         : Raw 95% PI (NA when uncalibrated), NB-scaled Split-Conformal
#                            95% PI, and Geographically Weighted Conformal 95% PI
#                            (Barber et al. 2023; Mao, Martin & Reich 2024)
#   6. Stratified Audit    : outputs/metrics/<dataset>_conformal_strata.rds comparing
#                            raw, Poisson-conformal, NB-conformal, and spatial-conformal
#                            coverage across E quartiles and held-out folds/regions.

suppressPackageStartupMessages({
  library(sf)
  library(spdep)
  library(dplyr)
  library(tidyr)
  library(purrr)
  library(cli)
})

source("R/00_helpers.R")
init_benchmark_env()

safe_mean <- function(x) {
  ok <- is.finite(x)
  if (!any(ok)) NA_real_ else mean(x[ok])
}

poisson_deviance_mean <- function(y, mu) {
  mu_s <- pmax(mu, 1e-8)
  term <- ifelse(y > 0, y * log(y / mu_s) - (y - mu_s), -(y - mu_s))
  2 * mean(term)
}

# Bracher et al. (2021) Weighted Interval Score (95% PI + point forecast)
wis_95_mean <- function(y, mu, lo95, hi95, alpha = 0.05) {
  ok <- is.finite(y) & is.finite(mu) & is.finite(lo95) & is.finite(hi95)
  if (!any(ok)) {
    return(NA_real_)
  }
  yv <- y[ok]
  mv <- mu[ok]
  lv <- lo95[ok]
  uv <- hi95[ok]
  is95 <- (uv - lv) + (2 / alpha) * pmax(lv - yv, 0) + (2 / alpha) * pmax(yv - uv, 0)
  mean((0.5 * abs(yv - mv) + (alpha / 2) * is95) / 1.5)
}

hotspot_metrics <- function(pred_rr, ref_rr, frac = 0.10) {
  k <- max(1L, as.integer(ceiling(length(ref_rr) * frac)))
  p_top <- order(pred_rr, decreasing = TRUE)[seq_len(k)]
  r_top <- order(ref_rr, decreasing = TRUE)[seq_len(k)]
  inter <- length(intersect(p_top, r_top))
  uni <- length(union(p_top, r_top))
  list(precision = inter / k, jaccard = inter / uni)
}

summarise_pi_strata <- function(df_pi, e_quart, fold_labels, dataset_name, regime, model_name, method_name) {
  ok <- is.finite(df_pi$lo95) & is.finite(df_pi$hi95)
  if (!any(ok)) {
    return(list(by_e = NULL, by_fold = NULL))
  }
  d_ok <- df_pi[ok, , drop = FALSE] |>
    dplyr::mutate(
      e_quartile = e_quart[ok],
      fold_label = fold_labels[fold],
      covered = as.numeric(y_obs >= lo95 & y_obs <= hi95),
      width = hi95 - lo95
    )

  by_e <- d_ok |>
    dplyr::summarise(
      n = dplyr::n(),
      cov95 = mean(covered),
      miw95 = mean(width),
      .by = e_quartile
    ) |>
    dplyr::mutate(dataset = dataset_name, regime = regime, model = model_name, pi_method = method_name, .before = 1L)

  by_fold <- d_ok |>
    dplyr::summarise(
      n = dplyr::n(),
      cov95 = mean(covered),
      miw95 = mean(width),
      .by = c(fold, fold_label)
    ) |>
    dplyr::mutate(dataset = dataset_name, regime = regime, model = model_name, pi_method = method_name, .before = 1L)

  list(by_e = by_e, by_fold = by_fold)
}

evaluate_dataset <- function(dataset_name) {
  cli::cli_h2("Evaluating all tiers (proper count scores + stratified conformal): {dataset_name}")
  bundle <- readRDS(file.path(PROJECT_ROOT, "data", "processed", sprintf("%s_bundle.rds", dataset_name)))
  eda <- readRDS(file.path(PROJECT_ROOT, "outputs", "metrics", sprintf("%s_eda_diagnostics.rds", dataset_name)))
  bym2_full <- readRDS(file.path(PROJECT_ROOT, "outputs", "metrics", sprintf("%s_bym2_full.rds", dataset_name)))

  eda_ord <- eda$eda_tbl |> dplyr::arrange(match(id, bundle$sf$id))
  stopifnot(identical(eda_ord$id, bundle$sf$id))

  ref_df <- tibble::tibble(
    id = bundle$sf$id,
    E_ref = bundle$sf$E,
    y_ref = bundle$sf$y,
    eb_smr = eda_ord$eb_smr,
    bym2_rr = bym2_full$rr_mean,
    obs_rate = bundle$sf$y / bundle$sf$E
  )
  high_e_mask <- ref_df$E_ref >= stats::median(ref_df$E_ref)
  e_quart <- cut(
    ref_df$E_ref,
    breaks = stats::quantile(ref_df$E_ref, probs = seq(0, 1, 0.25), names = FALSE),
    labels = c("Q1 (lowest E)", "Q2", "Q3", "Q4 (highest E)"),
    include.lowest = TRUE
  )

  pred_dir <- file.path(PROJECT_ROOT, "outputs", "predictions")
  pat <- sprintf("^%s_(random|spatial)_(.+)\\.rds$", dataset_name)
  files <- list.files(pred_dir, pattern = pat, full.names = TRUE)
  if (length(files) == 0L) {
    cli::cli_abort("No prediction files found for {dataset_name} in {pred_dir}.")
  }

  model_order <- c(
    "t1_glm", "t1_nb_glm", "t1_sar", "t1_sem",
    "t2_bym2", "t2_leroux", "t2_pspline_gam", "t2_pspline_nb_gam", "t2_spde", "t2_bigdm",
    "t3_xgb_raw", "t3_xgb_spatial", "t3_rf_spatial",
    "t3_spar_forest_r1", "t3_spar_nobk", "t3_spar_forest", "t3_xgb_bym2",
    "t4a_dualgraph", "t4a_gatv2_bym2", "t4a_geoknn_ctrl", "t4b_gcn", "t4b_nb_gat",
    "t5_eq3_pool", "t5_prespec_pool", "t5_stack_loo"
  )
  tier_label <- function(m) {
    dplyr::case_when(
      startsWith(m, "t1_") ~ "Tier 1: Classical",
      startsWith(m, "t2_") ~ "Tier 2: Bayesian / GAM",
      startsWith(m, "t3_") ~ "Tier 3: Spatial ML / Hybrid",
      startsWith(m, "t4") ~ "Tier 4: Deep / Dual-Graph",
      startsWith(m, "t5_") ~ "Tier 5: Ensemble",
      .default = "Other"
    )
  }

  rows <- list()
  strata_e_rows <- list()
  strata_fold_rows <- list()

  for (fp in sort(files)) {
    bn <- basename(fp)
    regime <- sub(pat, "\\1", bn)
    model_name <- sub(pat, "\\2", bn)
    df <- readRDS(fp) |>
      dplyr::left_join(ref_df, by = dplyr::join_by(id)) |>
      dplyr::arrange(match(id, bundle$sf$id))

    if (nrow(df) != nrow(bundle$sf) || !identical(df$id, bundle$sf$id)) {
      cli::cli_warn("Skipping {bn}: row count or ID alignment mismatch.")
      next
    }

    fold_labels <- if (regime == "spatial" && dataset_name == "england") {
      levels(bundle$sf$region)
    } else if (regime == "spatial") {
      paste0("Block ", sort(unique(df$fold)))
    } else {
      paste0("Fold ", sort(unique(df$fold)))
    }

    pear_resid <- (df$y_obs - df$mu_hat) / sqrt(pmax(df$mu_hat, 1e-6))
    set.seed(BENCHMARK_SEED)
    mi_q <- spdep::moran.mc(pear_resid, listw = bundle$lw_queen_w, nsim = 999L, zero.policy = TRUE)
    set.seed(BENCHMARK_SEED)
    mi_k6 <- spdep::moran.mc(pear_resid, listw = bundle$lw_knn6_w, nsim = 999L, zero.policy = TRUE)

    hs_eb <- hotspot_metrics(df$rr_hat, df$eb_smr, frac = 0.10)
    hs_bym2 <- hotspot_metrics(df$rr_hat, df$bym2_rr, frac = 0.10)
    hs_highe <- hotspot_metrics(df$rr_hat[high_e_mask], df$obs_rate[high_e_mask], frac = 0.10)

    # Strictly proper probabilistic scores (NA for non-probabilistic point models)
    pred_logscore <- if ("pred_loglik" %in% names(df)) safe_mean(-df$pred_loglik) else NA_real_
    mean_rps <- if ("pred_rps" %in% names(df)) safe_mean(df$pred_rps) else NA_real_

    # Raw 95% PI (returns NA cleanly when lo95/hi95 are NA)
    has_raw_pi <- any(is.finite(df$lo95) & is.finite(df$hi95))
    cov95 <- if (has_raw_pi) safe_mean(as.numeric(df$y_obs >= df$lo95 & df$y_obs <= df$hi95)) else NA_real_
    miw95 <- if (has_raw_pi) safe_mean(df$hi95 - df$lo95) else NA_real_
    wis95 <- wis_95_mean(df$y_obs, df$mu_hat, df$lo95, df$hi95)

    # 1. NB-variance-scaled finite-sample split-conformal PI (primary conformal benchmark)
    df_conf_nb <- add_oof_conformal_pi(df, alpha = 0.05, scale_mode = "nb")
    cov95_conf <- mean(df_conf_nb$y_obs >= df_conf_nb$lo95 & df_conf_nb$y_obs <= df_conf_nb$hi95)
    miw95_conf <- mean(df_conf_nb$hi95 - df_conf_nb$lo95)
    wis95_conf <- wis_95_mean(df_conf_nb$y_obs, df_conf_nb$mu_hat, df_conf_nb$lo95, df_conf_nb$hi95)

    # 2. Poisson-scaled split-conformal PI (saved into strata audit to expose E-quartile miscalibration)
    df_conf_pois <- add_oof_conformal_pi(df, alpha = 0.05, scale_mode = "poisson")

    # 3. Geographically weighted conformal PI (Barber et al., 2023; Mao et al., 2024)
    df_conf_sp <- add_spatial_weighted_conformal_pi(
      df, coords = bundle$coords, alpha = 0.05, scale_mode = "nb"
    )
    cov95_spconf <- mean(df_conf_sp$y_obs >= df_conf_sp$lo95 & df_conf_sp$y_obs <= df_conf_sp$hi95)
    miw95_spconf <- mean(df_conf_sp$hi95 - df_conf_sp$lo95)
    wis95_spconf <- wis_95_mean(df_conf_sp$y_obs, df_conf_sp$mu_hat, df_conf_sp$lo95, df_conf_sp$hi95)

    # Stratified conditional coverage audit (by E quartile & by held-out fold/region)
    for (pair in list(
      list(df, "Raw 95% PI"),
      list(df_conf_pois, "Split-Conformal (Poisson scale)"),
      list(df_conf_nb, "Split-Conformal (NB scale)"),
      list(df_conf_sp, "Spatial-Weighted Conformal (NB)")
    )) {
      st <- summarise_pi_strata(pair[[1L]], e_quart, fold_labels, dataset_name, regime, model_name, pair[[2L]])
      if (!is.null(st$by_e)) strata_e_rows[[length(strata_e_rows) + 1L]] <- st$by_e
      if (!is.null(st$by_fold)) strata_fold_rows[[length(strata_fold_rows) + 1L]] <- st$by_fold
    }

    w_rr_rmse <- sqrt(sum(df$E_obs * (df$rr_hat - df$y_obs / df$E_obs)^2) / sum(df$E_obs))
    total_sec <- df |>
      dplyr::summarise(t = max(runtime_sec, na.rm = TRUE), .by = fold) |>
      dplyr::pull(t) |>
      sum()
    peak_ram <- if (all(!is.finite(df$peak_ram_mb))) NA_real_ else max(df$peak_ram_mb, na.rm = TRUE)

    rows[[length(rows) + 1L]] <- tibble::tibble(
      dataset = dataset_name,
      regime = regime,
      tier = tier_label(model_name),
      model = model_name,
      pois_deviance = poisson_deviance_mean(df$y_obs, df$mu_hat),
      pred_logscore = pred_logscore,
      mean_rps = mean_rps,
      count_rmse = sqrt(mean((df$y_obs - df$mu_hat)^2)),
      count_mae = mean(abs(df$y_obs - df$mu_hat)),
      rr_w_rmse = w_rr_rmse,
      hs_eb_p10 = hs_eb$precision,
      hs_eb_jacc = hs_eb$jaccard,
      hs_bym2_p10 = hs_bym2$precision,
      hs_bym2_jacc = hs_bym2$jaccard,
      hs_highe_p10 = hs_highe$precision,
      resid_moran_q = unname(mi_q$statistic),
      resid_moran_q_p = mi_q$p.value,
      resid_moran_k6 = unname(mi_k6$statistic),
      resid_moran_k6_p = mi_k6$p.value,
      cov95 = cov95,
      miw95 = miw95,
      wis95 = wis95,
      cov95_conf = cov95_conf,
      miw95_conf = miw95_conf,
      wis95_conf = wis95_conf,
      cov95_spconf = cov95_spconf,
      miw95_spconf = miw95_spconf,
      wis95_spconf = wis95_spconf,
      total_runtime_sec = total_sec,
      peak_ram_mb = peak_ram
    )
  }

  scorecard <- dplyr::bind_rows(rows) |>
    dplyr::mutate(ord = match(model, model_order)) |>
    dplyr::arrange(regime, ord, model) |>
    dplyr::select(-ord)

  metrics_dir <- file.path(PROJECT_ROOT, "outputs", "metrics")
  dir.create(metrics_dir, recursive = TRUE, showWarnings = FALSE)
  utils::write.csv(
    scorecard,
    file.path(metrics_dir, sprintf("%s_scorecard.csv", dataset_name)),
    row.names = FALSE
  )
  saveRDS(scorecard, file.path(metrics_dir, sprintf("%s_scorecard.rds", dataset_name)))
  saveRDS(
    list(
      dataset = dataset_name,
      by_e_quartile = dplyr::bind_rows(strata_e_rows),
      by_fold = dplyr::bind_rows(strata_fold_rows)
    ),
    file.path(metrics_dir, sprintf("%s_conformal_strata.rds", dataset_name))
  )

  cli::cli_inform("Saved scorecard ({nrow(scorecard)} rows) & conformal strata audit for {dataset_name}")
  print(
    dplyr::filter(scorecard, regime == "spatial") |>
      dplyr::select(model, pois_deviance, pred_logscore, mean_rps, cov95, wis95, cov95_conf, wis95_conf),
    n = 30
  )
  invisible(scorecard)
}

args <- commandArgs(trailingOnly = TRUE)
dataset_name <- if (length(args) == 0L) "glasgow" else args[1L]
evaluate_dataset(dataset_name)
cli::cli_alert_success("Evaluation complete for {dataset_name}")
