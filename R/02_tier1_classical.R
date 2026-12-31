# Script 02: Tier 1 — Classical Spatial Statistics
# Exploratory: SMR, Empirical Bayes (EBest), Global Moran's I, FDR-corrected LISA
#              & Getis-Ord Gi*, OLS -> Anselin LM tests -> SAR impacts.
# Out-of-fold CV (random & spatial): t1_glm, t1_sar, t1_sem.

suppressPackageStartupMessages({
  library(sf)
  library(spdep)
  library(spatialreg)
  library(Matrix)
  library(dplyr)
  library(purrr)
  library(cli)
})

source("R/00_helpers.R")
init_benchmark_env()

build_model_matrix_df <- function(bundle, train_idx) {
  df_raw <- sf::st_drop_geometry(bundle$sf)
  sc <- scale_train_test(df_raw, bundle$cont_covs, train_idx)
  x_df <- sc$x_scaled
  if (length(bundle$cat_covs) > 0L) {
    for (cv in bundle$cat_covs) {
      # Keep factor levels anchored to training set; unseen levels map to NA -> mode
      fac <- df_raw[[cv]]
      tr_levels <- unique(as.character(fac[train_idx]))
      mode_lvl <- names(which.max(table(as.character(fac[train_idx]))))
      vals <- ifelse(as.character(fac) %in% tr_levels, as.character(fac), mode_lvl)
      x_df[[cv]] <- factor(vals, levels = tr_levels)
    }
  }
  x_df
}

run_eda_diagnostics <- function(bundle) {
  cli::cli_h2("Tier 1 EDA Diagnostics: {bundle$dataset} (N = {nrow(bundle$sf)})")
  sf_df <- bundle$sf
  lw_w <- bundle$lw_queen_w

  eb <- spdep::EBest(n = sf_df$y, x = sf_df$E, family = "poisson")
  eb_rate <- as.numeric(eb$estmm)

  set.seed(BENCHMARK_SEED)
  moran_smr <- spdep::moran.mc(sf_df$smr, listw = lw_w, nsim = 999L, zero.policy = TRUE)
  set.seed(BENCHMARK_SEED)
  moran_eb <- spdep::moran.mc(eb_rate, listw = lw_w, nsim = 999L, zero.policy = TRUE)

  set.seed(BENCHMARK_SEED)
  lisa <- spdep::localmoran_perm(eb_rate, listw = lw_w, nsim = 999L, zero.policy = TRUE)
  lisa_p_col <- grep("Pr\\(z != E\\(Ii\\)\\) Sim", colnames(lisa), value = TRUE)
  if (length(lisa_p_col) == 0L) {
    lisa_p <- lisa[, ncol(lisa)]
  } else {
    lisa_p <- lisa[, lisa_p_col[1L]]
  }
  lisa_fdr <- stats::p.adjust(lisa_p, method = "BH")
  lisa_quad <- attr(lisa, "quadr")$mean

  set.seed(BENCHMARK_SEED)
  gi <- spdep::localG_perm(eb_rate, listw = spdep::nb2listw(
    spdep::include.self(bundle$nb_queen), style = "W", zero.policy = TRUE
  ), nsim = 999L)
  gi_p <- attr(gi, "internals")[, "Pr(z != E(Gi)) Sim"]
  if (is.null(gi_p)) {
    gi_p <- 2 * stats::pnorm(-abs(as.numeric(gi)))
  }
  gi_fdr <- stats::p.adjust(gi_p, method = "BH")

  # OLS -> Anselin LM tests on full-data continuity-corrected log-rate
  all_idx <- seq_len(nrow(sf_df))
  x_df <- build_model_matrix_df(bundle, all_idx)
  ols_df <- x_df
  ols_df$z <- safe_log_rate(sf_df$y, sf_df$E)
  ols_fit <- stats::lm(z ~ ., data = ols_df)
  lm_tests <- spdep::lm.RStests(
    ols_fit, listw = lw_w, test = c("RSerr", "RSlag", "adjRSerr", "adjRSlag"),
    zero.policy = TRUE
  )

  set.seed(BENCHMARK_SEED)
  ols_moran <- spdep::moran.mc(stats::residuals(ols_fit), listw = lw_w, nsim = 999L)

  # Full-data SAR for direct / indirect spillover impacts (sparse MC traces at large N)
  w_sparse <- listw_to_sparse(lw_w)
  sar_full <- spatialreg::lagsarlm(
    z ~ ., data = ols_df, listw = lw_w, method = "Matrix", zero.policy = TRUE
  )
  set.seed(BENCHMARK_SEED)
  if (nrow(sf_df) > 1000L) {
    tr_mc <- spatialreg::trW(w_sparse, type = "MC", m = 30L)
    sar_impacts <- spatialreg::impacts(sar_full, tr = tr_mc, R = 200L)
  } else {
    sar_impacts <- spatialreg::impacts(sar_full, listw = lw_w, R = 200L)
  }

  eda_tbl <- tibble::tibble(
    id = sf_df$id,
    y_obs = sf_df$y,
    E_obs = sf_df$E,
    smr = sf_df$smr,
    eb_smr = eb_rate,
    lisa_i = as.numeric(lisa[, 1L]),
    lisa_fdr = lisa_fdr,
    lisa_quad = as.character(lisa_quad),
    lisa_sig = lisa_fdr < 0.05,
    gi_star = as.numeric(gi),
    gi_fdr = gi_fdr,
    gi_hotspot = gi_fdr < 0.05 & as.numeric(gi) > 0,
    gi_coldspot = gi_fdr < 0.05 & as.numeric(gi) < 0
  )

  lisa_sig_tbl <- eda_tbl |>
    dplyr::filter(lisa_sig) |>
    dplyr::count(lisa_quad, name = "n")

  out_dir <- file.path(PROJECT_ROOT, "outputs", "metrics")
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  saveRDS(
    list(
      eda_tbl = eda_tbl,
      moran_smr = list(statistic = unname(moran_smr$statistic), p_value = moran_smr$p.value),
      moran_eb = list(statistic = unname(moran_eb$statistic), p_value = moran_eb$p.value),
      ols_resid_moran = list(statistic = unname(ols_moran$statistic), p_value = ols_moran$p.value),
      ols_coef = summary(ols_fit)$coefficients,
      lm_tests = summary(lm_tests),
      lisa_sig_n = sum(eda_tbl$lisa_sig, na.rm = TRUE),
      lisa_sig_quads = lisa_sig_tbl,
      gi_hot_n = sum(eda_tbl$gi_hotspot, na.rm = TRUE),
      gi_cold_n = sum(eda_tbl$gi_coldspot, na.rm = TRUE),
      sar_rho = unname(sar_full$rho),
      sar_coef = summary(sar_full)$Coef,
      sar_impacts = summary(sar_impacts, zstats = TRUE, short = TRUE)
    ),
    file.path(out_dir, sprintf("%s_eda_diagnostics.rds", bundle$dataset))
  )

  cli::cli_inform(
    "Moran's I (SMR): {round(moran_smr$statistic, 4)} (p={moran_smr$p.value}) | EB: {round(moran_eb$statistic, 4)} (p={moran_eb$p.value}) | OLS resid: {round(ols_moran$statistic, 4)} (p={ols_moran$p.value})"
  )
  cli::cli_inform(
    "FDR<0.05 clusters — LISA: {sum(eda_tbl$lisa_sig, na.rm=TRUE)} | Gi* hot: {sum(eda_tbl$gi_hotspot, na.rm=TRUE)} | Gi* cold: {sum(eda_tbl$gi_coldspot, na.rm=TRUE)} | SAR rho: {round(sar_full$rho, 4)}"
  )
  invisible(eda_tbl)
}

run_t1_cv <- function(bundle, regime) {
  cli::cli_h2("Tier 1 CV ({regime}): {bundle$dataset}")
  sf_df <- bundle$sf
  folds <- bundle$folds[[regime]]
  fold_ids <- sort(unique(folds))
  n <- nrow(sf_df)

  # Precompute sparse row-standardized W_r once for TS/BP predictions.
  w_r <- listw_to_sparse(bundle$lw_queen_w)
  i_n <- Matrix::Diagonal(n)

  glm_list <- list()
  sar_list <- list()
  sem_list <- list()

  for (f in fold_ids) {
    train_idx <- which(folds != f)
    test_idx <- which(folds == f)
    x_df <- build_model_matrix_df(bundle, train_idx)

    # Subset adjacency strictly on training nodes (re-standardized, zero.policy).
    nb_tr <- spdep::subset.nb(bundle$nb_queen, folds != f)
    lw_tr <- spdep::nb2listw(nb_tr, style = "W", zero.policy = TRUE)

    # --- T1-GLM (Poisson count baseline) ---
    t0 <- proc.time()[["elapsed"]]
    tr_glm <- x_df[train_idx, , drop = FALSE]
    tr_glm$y <- sf_df$y[train_idx]
    tr_glm$log_e <- log(sf_df$E[train_idx])
    te_glm <- x_df[test_idx, , drop = FALSE]
    te_glm$log_e <- log(sf_df$E[test_idx])

    fit_glm <- stats::glm(y ~ . - log_e + offset(log_e), data = tr_glm, family = stats::poisson())
    mu_glm <- as.numeric(stats::predict(fit_glm, newdata = te_glm, type = "response"))
    dt_glm <- proc.time()[["elapsed"]] - t0

    glm_list[[length(glm_list) + 1L]] <- build_pred_tibble(
      id = sf_df$id[test_idx], fold = f,
      y_obs = sf_df$y[test_idx], e_obs = sf_df$E[test_idx],
      mu_hat = mu_glm, runtime_sec = dt_glm, peak_ram_mb = get_rss_mb()
    )

    # Shared design matrix and continuity-corrected log-rate for SAR/SEM.
    z_all <- safe_log_rate(sf_df$y, sf_df$E)
    tr_sp <- x_df[train_idx, , drop = FALSE]
    tr_sp$z <- z_all[train_idx]
    x_all_mm <- stats::model.matrix(~ ., data = x_df)

    # --- T1-SAR (sparse Matrix solver) ---
    t0 <- proc.time()[["elapsed"]]
    fit_sar <- spatialreg::lagsarlm(
      z ~ ., data = tr_sp, listw = lw_tr, method = "Matrix", zero.policy = TRUE
    )
    beta_sar <- fit_sar$coefficients
    rho_sar <- unname(fit_sar$rho)
    sig2_sar <- fit_sar$s2
    xb_all <- as.numeric(x_all_mm %*% beta_sar)

    # Trend-surface (TS) on full W_r uses zero test Y values (safe for spatial CV).
    z_ts <- as.numeric(Matrix::solve(i_n - rho_sar * w_r, xb_all))
    if (regime == "random") {
      # Best-predictor-style conditional step using ONLY observed training neighbors.
      z_obs_fill <- z_ts
      z_obs_fill[train_idx] <- z_all[train_idx]
      z_pred_sar <- xb_all[test_idx] + rho_sar * as.numeric((w_r[test_idx, , drop = FALSE] %*% z_obs_fill))
    } else {
      z_pred_sar <- z_ts[test_idx]
    }
    rr_sar <- exp(z_pred_sar + 0.5 * sig2_sar)
    mu_sar <- sf_df$E[test_idx] * rr_sar
    dt_sar <- proc.time()[["elapsed"]] - t0

    sar_list[[length(sar_list) + 1L]] <- build_pred_tibble(
      id = sf_df$id[test_idx], fold = f,
      y_obs = sf_df$y[test_idx], e_obs = sf_df$E[test_idx],
      mu_hat = mu_sar, rr_hat = rr_sar,
      runtime_sec = dt_sar, peak_ram_mb = get_rss_mb()
    )

    # --- T1-SEM (sparse Matrix solver) ---
    t0 <- proc.time()[["elapsed"]]
    fit_sem <- spatialreg::errorsarlm(
      z ~ ., data = tr_sp, listw = lw_tr, method = "Matrix", zero.policy = TRUE
    )
    beta_sem <- fit_sem$coefficients
    lam_sem <- unname(fit_sem$lambda)
    sig2_sem <- fit_sem$s2
    xb_sem_all <- as.numeric(x_all_mm %*% beta_sem)
    if (regime == "random") {
      # Conditional error adjustment from observed training neighbors only.
      err_fill <- numeric(n)
      err_fill[train_idx] <- z_all[train_idx] - xb_sem_all[train_idx]
      z_pred_sem <- xb_sem_all[test_idx] + lam_sem * as.numeric((w_r[test_idx, , drop = FALSE] %*% err_fill))
    } else {
      # Zero-leakage trend prediction for spatial extrapolation blocks.
      z_pred_sem <- xb_sem_all[test_idx]
    }
    rr_sem <- exp(z_pred_sem + 0.5 * sig2_sem)
    mu_sem <- sf_df$E[test_idx] * rr_sem
    dt_sem <- proc.time()[["elapsed"]] - t0

    sem_list[[length(sem_list) + 1L]] <- build_pred_tibble(
      id = sf_df$id[test_idx], fold = f,
      y_obs = sf_df$y[test_idx], e_obs = sf_df$E[test_idx],
      mu_hat = mu_sem, rr_hat = rr_sem,
      runtime_sec = dt_sem, peak_ram_mb = get_rss_mb()
    )
  }

  glm_tbl <- dplyr::bind_rows(glm_list) |> add_oof_conformal_pi()
  sar_tbl <- dplyr::bind_rows(sar_list) |> add_oof_conformal_pi()
  sem_tbl <- dplyr::bind_rows(sem_list) |> add_oof_conformal_pi()

  save_predictions(glm_tbl, bundle$dataset, regime, "t1_glm")
  save_predictions(sar_tbl, bundle$dataset, regime, "t1_sar")
  save_predictions(sem_tbl, bundle$dataset, regime, "t1_sem")
}

args <- commandArgs(trailingOnly = TRUE)
dataset_name <- if (length(args) == 0L) "glasgow" else args[1L]
bundle_path <- file.path(PROJECT_ROOT, "data", "processed", sprintf("%s_bundle.rds", dataset_name))
bundle <- readRDS(bundle_path)

run_eda_diagnostics(bundle)
run_t1_cv(bundle, "random")
run_t1_cv(bundle, "spatial")
cli::cli_alert_success("Tier 1 complete for {dataset_name}")
