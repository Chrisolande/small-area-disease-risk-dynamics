# Script 06: Unified 6-Axis Evaluation Scorecard & Publication Figures
# Evaluates every prediction file matching outputs/predictions/<dataset>_*.rds
# on the exact same metrics:
#   1. Count Proper Score : Mean Poisson Deviance & Poisson Log-Score
#   2. Point Accuracy     : Count RMSE, MAE, E-weighted RR RMSE
#   3. Hotspot Utility    : Top-10% Precision@10% & Jaccard vs 3 references
#                           (EB-SMR, Full-data BYM2, and above-median-E rate)
#   4. Residual Dependence: Out-of-fold Pearson-residual Global Moran's I
#                           (under BOTH W_queen and W_knn6 sensitivity weights!)
#   5. Uncertainty        : 95% Empirical Coverage & Mean Interval Width (MIW)
#   6. Efficiency         : Total wall-clock seconds & Peak RSS (MB)

suppressPackageStartupMessages({
  library(sf)
  library(spdep)
  library(dplyr)
  library(tidyr)
  library(purrr)
  library(ggplot2)
  library(patchwork)
  library(cli)
})

source("R/00_helpers.R")
init_benchmark_env()

poisson_deviance_mean <- function(y, mu) {
  mu_s <- pmax(mu, 1e-8)
  term <- ifelse(y > 0, y * log(y / mu_s) - (y - mu_s), -(y - mu_s))
  2 * mean(term)
}

poisson_logscore_mean <- function(y, mu) {
  mu_s <- pmax(mu, 1e-8)
  -mean(stats::dpois(round(y), lambda = mu_s, log = TRUE))
}

# Bracher et al. (2021) Weighted Interval Score (95% PI + median/point forecast)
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

evaluate_dataset <- function(dataset_name) {
  cli::cli_h2("Evaluating all tiers: {dataset_name}")
  bundle <- readRDS(file.path(PROJECT_ROOT, "data", "processed", sprintf("%s_bundle.rds", dataset_name)))
  eda <- readRDS(file.path(PROJECT_ROOT, "outputs", "metrics", sprintf("%s_eda_diagnostics.rds", dataset_name)))
  bym2_full <- readRDS(file.path(PROJECT_ROOT, "outputs", "metrics", sprintf("%s_bym2_full.rds", dataset_name)))

  ref_df <- tibble::tibble(
    id = bundle$sf$id,
    E_ref = bundle$sf$E,
    y_ref = bundle$sf$y,
    eb_smr = eda$eda_tbl$eb_smr,
    bym2_rr = bym2_full$rr_mean,
    obs_rate = bundle$sf$y / bundle$sf$E
  )
  high_e_mask <- ref_df$E_ref >= stats::median(ref_df$E_ref)

  pred_dir <- file.path(PROJECT_ROOT, "outputs", "predictions")
  pat <- sprintf("^%s_(random|spatial)_(.+)\\.rds$", dataset_name)
  files <- list.files(pred_dir, pattern = pat, full.names = TRUE)
  if (length(files) == 0L) {
    cli::cli_abort("No prediction files found for {dataset_name} in {pred_dir}.")
  }

  model_order <- c(
    "t1_glm", "t1_sar", "t1_sem",
    "t2_bym2", "t2_leroux", "t2_pspline_gam", "t2_spde", "t2_bigdm",
    "t3_xgb_raw", "t3_xgb_spatial", "t3_rf_spatial", "t3_spar_forest_r1", "t3_spar_forest", "t3_xgb_bym2",
    "t4a_dualgraph", "t4a_gatv2_bym2", "t4a_geoknn_ctrl", "t4b_gcn", "t4b_nb_gat",
    "t5_eq3_pool"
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
  pred_cache <- list()

  for (fp in sort(files)) {
    bn <- basename(fp)
    regime <- sub(pat, "\\1", bn)
    model_name <- sub(pat, "\\2", bn)
    df <- readRDS(fp) |>
      dplyr::left_join(ref_df, by = join_by(id)) |>
      dplyr::arrange(match(id, bundle$sf$id))

    if (nrow(df) != nrow(bundle$sf)) {
      cli::cli_warn("Skipping {bn}: expected {nrow(bundle$sf)} rows, got {nrow(df)}")
      next
    }

    pear_resid <- (df$y_obs - df$mu_hat) / sqrt(pmax(df$mu_hat, 1e-6))
    set.seed(BENCHMARK_SEED)
    mi_q <- spdep::moran.mc(pear_resid, listw = bundle$lw_queen_w, nsim = 999L, zero.policy = TRUE)
    set.seed(BENCHMARK_SEED)
    mi_k6 <- spdep::moran.mc(pear_resid, listw = bundle$lw_knn6_w, nsim = 999L, zero.policy = TRUE)

    hs_eb <- hotspot_metrics(df$rr_hat, df$eb_smr, frac = 0.10)
    hs_bym2 <- hotspot_metrics(df$rr_hat, df$bym2_rr, frac = 0.10)
    hs_highe <- hotspot_metrics(df$rr_hat[high_e_mask], df$obs_rate[high_e_mask], frac = 0.10)

    cov95 <- mean(df$y_obs >= df$lo95 & df$y_obs <= df$hi95, na.rm = TRUE)
    miw95 <- mean(df$hi95 - df$lo95, na.rm = TRUE)
    wis95 <- wis_95_mean(df$y_obs, df$mu_hat, df$lo95, df$hi95)

    # Unified apples-to-apples leave-one-fold-out split-conformal PI for every model
    df_conf <- add_oof_conformal_pi(df)
    cov95_conf <- mean(df_conf$y_obs >= df_conf$lo95 & df_conf$y_obs <= df_conf$hi95, na.rm = TRUE)
    miw95_conf <- mean(df_conf$hi95 - df_conf$lo95, na.rm = TRUE)
    wis95_conf <- wis_95_mean(df_conf$y_obs, df_conf$mu_hat, df_conf$lo95, df_conf$hi95)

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
      pois_logscore = poisson_logscore_mean(df$y_obs, df$mu_hat),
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
      total_runtime_sec = total_sec,
      peak_ram_mb = peak_ram
    )
    pred_cache[[paste(regime, model_name, sep = "__")]] <- df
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

  # Draft plots are superseded by R/07_publication_figures.R (pass --draft-plots to regenerate).
  if ("--draft-plots" %in% commandArgs(trailingOnly = TRUE)) {
    fig_dir <- file.path(PROJECT_ROOT, "outputs", "figures")
    dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)
    make_figures(bundle, eda, scorecard, pred_cache, fig_dir)
  }

  cli::cli_inform("Saved scorecard for {dataset_name} ({nrow(scorecard)} rows)")
  print(dplyr::select(scorecard, regime, model, pois_deviance, count_rmse, rr_w_rmse, resid_moran_q, cov95, total_runtime_sec), n = 40)
  invisible(scorecard)
}

make_figures <- function(bundle, eda, scorecard, pred_cache, fig_dir) {
  ds <- bundle$dataset
  poly_lw <- if (nrow(bundle$sf) <= 500L) 0.08 else NA

  # 1. Spatial Optimism Gap: Random vs. Spatial CV Poisson Deviance
  p_dev <- scorecard |>
    dplyr::mutate(
      regime_lab = dplyr::if_else(regime == "random", "Random CV (Interpolation)", "Spatial CV (Extrapolation)")
    ) |>
    ggplot(aes(x = stats::reorder(model, pois_deviance), y = pois_deviance, fill = regime_lab)) +
    geom_col(position = position_dodge(width = 0.72), width = 0.66) +
    coord_flip() +
    scale_fill_viridis_d(option = "D", begin = 0.2, end = 0.8) +
    labs(
      title = sprintf("%s: Mean Poisson Deviance Across All 4 Tiers", tools::toTitleCase(ds)),
      subtitle = "Lower is better | Gap shows spatial optimism bias",
      x = NULL,
      y = "Out-of-Fold Mean Poisson Deviance",
      fill = "CV Regime"
    ) +
    theme_minimal(base_size = 11) +
    theme(legend.position = "top")

  ggplot2::ggsave(
    file.path(fig_dir, sprintf("%s_deviance_comparison.png", ds)),
    p_dev, width = 9, height = 5.5, dpi = 180
  )

  # 2. Residual Global Moran's I Panel (ALL 4 tiers)
  p_moran <- scorecard |>
    dplyr::mutate(sig = resid_moran_q_p < 0.05) |>
    ggplot(aes(x = stats::reorder(model, abs(resid_moran_q)), y = resid_moran_q, fill = sig)) +
    geom_hline(yintercept = 0, linetype = "dashed", colour = "grey40") +
    geom_col(width = 0.68) +
    facet_wrap(~regime, ncol = 2L) +
    coord_flip() +
    scale_fill_manual(values = c("FALSE" = "#2A9D8F", "TRUE" = "#D62828"), labels = c("p >= 0.05 (clean)", "p < 0.05 (residual clustering)")) +
    labs(
      title = sprintf("%s: Out-of-Fold Pearson Residual Moran's I (W_queen)", tools::toTitleCase(ds)),
      subtitle = "Red bars still leak unexplained spatial structure",
      x = NULL,
      y = "Residual Moran's I (999 permutations)",
      fill = NULL
    ) +
    theme_minimal(base_size = 11) +
    theme(legend.position = "top")

  ggplot2::ggsave(
    file.path(fig_dir, sprintf("%s_residual_moran.png", ds)),
    p_moran, width = 10, height = 5.5, dpi = 180
  )

  # 3. Runtime vs. Deviance Pareto (Spatial CV)
  p_pareto <- scorecard |>
    dplyr::filter(regime == "spatial") |>
    ggplot(aes(x = total_runtime_sec, y = pois_deviance, colour = tier, label = model)) +
    geom_point(size = 3.5, alpha = 0.9) +
    ggrepel::geom_text_repel(size = 3, max.overlaps = 20L, show.legend = FALSE) +
    scale_x_log10() +
    scale_colour_viridis_d(option = "C", end = 0.85) +
    labs(
      title = sprintf("%s: Spatial CV Accuracy vs. Total CPU Time", tools::toTitleCase(ds)),
      subtitle = "Bottom-left is optimal (low deviance, fast runtime)",
      x = "Total CPU Wall-Clock Time (seconds, log10 scale)",
      y = "Spatial CV Mean Poisson Deviance",
      colour = NULL
    ) +
    theme_minimal(base_size = 11) +
    theme(legend.position = "bottom")

  ggplot2::ggsave(
    file.path(fig_dir, sprintf("%s_pareto_runtime.png", ds)),
    p_pareto, width = 8.5, height = 5.5, dpi = 180
  )

  # 4. Side-by-side Relative Risk Maps (Spatial CV OOF)
  pick_models <- c("t1_glm", "t2_bym2", "t3_xgb_spatial", "t3_spar_forest", "t4a_dualgraph", "t4b_gcn")
  avail_keys <- paste("spatial", pick_models, sep = "__")
  avail_keys <- avail_keys[avail_keys %in% names(pred_cache)]

  if (length(avail_keys) > 0L) {
    map_list <- list()
    base_sf <- bundle$sf |> dplyr::select(id, geometry)
    all_rr <- c(
      eda$eda_tbl$eb_smr,
      unlist(purrr::map(avail_keys, \(k) pred_cache[[k]]$rr_hat), use.names = FALSE)
    )
    rr_lims <- stats::quantile(all_rr, probs = c(0.01, 0.99), na.rm = TRUE)

    p_eb <- base_sf |>
      dplyr::left_join(dplyr::select(eda$eda_tbl, id, val = eb_smr), by = join_by(id)) |>
      ggplot() +
      geom_sf(aes(fill = val), colour = "white", linewidth = poly_lw) +
      scale_fill_viridis_c(option = "magma", limits = rr_lims, oob = scales::squish) +
      labs(title = "EB-SMR (Observed)", fill = "RR") +
      theme_void(base_size = 10) +
      theme(plot.title = element_text(hjust = 0.5, face = "bold"))
    map_list[[1L]] <- p_eb

    for (k in avail_keys) {
      m_lab <- sub("^spatial__", "", k)
      m_sf <- base_sf |>
        dplyr::left_join(dplyr::select(pred_cache[[k]], id, val = rr_hat), by = join_by(id))
      p_m <- m_sf |>
        ggplot() +
        geom_sf(aes(fill = val), colour = "white", linewidth = poly_lw) +
        scale_fill_viridis_c(option = "magma", limits = rr_lims, oob = scales::squish) +
        labs(title = m_lab, fill = "RR") +
        theme_void(base_size = 10) +
        theme(plot.title = element_text(hjust = 0.5, face = "bold"))
      map_list[[length(map_list) + 1L]] <- p_m
    }

    combined <- patchwork::wrap_plots(map_list, ncol = 3L, guides = "collect") +
      patchwork::plot_annotation(
        title = sprintf("%s: Out-of-Fold Relative Risk Maps (Spatial CV)", tools::toTitleCase(ds)),
        subtitle = "Shared viridis magma color scale (1st–99th pct clipped for visual comparability)"
      )
    ggplot2::ggsave(
      file.path(fig_dir, sprintf("%s_rr_maps.png", ds)),
      combined, width = 12, height = 8, dpi = 160
    )
  }
}

args <- commandArgs(trailingOnly = TRUE)
dataset_name <- if (length(args) == 0L) "glasgow" else args[1L]
evaluate_dataset(dataset_name)
cli::cli_alert_success("Evaluation & figures complete for {dataset_name}")
