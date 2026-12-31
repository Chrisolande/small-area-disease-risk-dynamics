# Script 08: Deep Statistical Audits (Australian Rainfall Dynamics standard)
# Computes for a completed dataset:
#   1. Distribution & overdispersion audit: Poisson GLM vs Negative Binomial GLM
#      (AIC, BIC, deviance, Pearson dispersion ratio, theta, zero-count PPC ratio)
#   2. Randomized quantile residual (Dunn-Smyth / DHARMa-style) uniformity audit
#      for Poisson GLM, NB GLM, and BYM2 posterior predictive draws
#   3. Covariate multicollinearity audit (exact VIFs)
#   4. Exceedance probability P(RR > 1.25) classification audit: ROC curve data,
#      AUC, Youden-optimal threshold, Brier Score, Brier Skill Score (vs EB-SMR > 1.25
#      AND High-E observed rate > 1.25)
#   5. Fold-by-fold Spatial CV failure breakdown (per block / official English Region)

suppressPackageStartupMessages({
  library(sf)
  library(spdep)
  library(MASS)
  library(pROC)
  library(dplyr)
  library(tidyr)
  library(purrr)
  library(cli)
})

source("R/00_helpers.R")
init_benchmark_env()

poisson_deviance_mean <- function(y, mu) {
  mu_s <- pmax(mu, 1e-8)
  term <- ifelse(y > 0, y * log(y / mu_s) - (y - mu_s), -(y - mu_s))
  2 * mean(term)
}

compute_rqr_discrete <- function(y, cdf_fn, pmf_fn, seed_val = BENCHMARK_SEED) {
  set.seed(seed_val)
  y_int <- as.integer(round(y))
  u_lo <- ifelse(y_int > 0L, cdf_fn(y_int - 1L), 0)
  u_hi <- pmin(1, u_lo + pmf_fn(y_int))
  stats::runif(length(y_int), min = pmin(u_lo, u_hi), max = pmax(u_lo, u_hi))
}

compute_vif_table <- function(x_df) {
  # Include intercept during model.matrix() so factor variables drop one
  # reference level (avoiding collinear one-hot columns -> VIF = Inf), then
  # strip the intercept column before computing auxiliary R^2.
  mm <- stats::model.matrix(~ ., data = x_df)[, -1L, drop = FALSE]
  vifs <- purrr::map_dbl(seq_len(ncol(mm)), \(j) {
    fit <- stats::lm(mm[, j] ~ mm[, -j, drop = FALSE])
    r2 <- summary(fit)$r.squared
    if (is.na(r2) || r2 >= 0.999999) Inf else 1 / (1 - r2)
  })
  tibble::tibble(term = colnames(mm), vif = vifs)
}

compute_roc_metrics <- function(truth_bin, prob_vec) {
  ok <- is.finite(truth_bin) & is.finite(prob_vec)
  y_t <- as.integer(truth_bin[ok])
  p_t <- pmin(pmax(prob_vec[ok], 0), 1)
  if (length(unique(y_t)) < 2L) {
    return(NULL)
  }
  roc_obj <- pROC::roc(y_t, p_t, quiet = TRUE, direction = "<")
  auc_val <- as.numeric(pROC::auc(roc_obj))
  ci_val <- as.numeric(pROC::ci.auc(roc_obj, quiet = TRUE))
  best_c <- pROC::coords(roc_obj, "best", best.method = "youden", ret = c("threshold", "sensitivity", "specificity"))
  brier <- mean((p_t - y_t)^2)
  p_base <- mean(y_t)
  brier_ref <- mean((p_base - y_t)^2)
  bss <- 1 - brier / brier_ref

  # Subsample curve cleanly to <= 250 points for lightweight plotting
  idx <- unique(round(seq(1, length(roc_obj$sensitivities), length.out = min(250L, length(roc_obj$sensitivities)))))
  curve_df <- tibble::tibble(
    fpr = 1 - roc_obj$specificities[idx],
    tpr = roc_obj$sensitivities[idx]
  ) |>
    dplyr::arrange(fpr, tpr)

  list(
    auc = auc_val,
    auc_lo = ci_val[1L],
    auc_hi = ci_val[3L],
    youden_thresh = as.numeric(best_c$threshold[1L]),
    sensitivity = as.numeric(best_c$sensitivity[1L]),
    specificity = as.numeric(best_c$specificity[1L]),
    brier = brier,
    bss = bss,
    prev = p_base,
    curve = curve_df
  )
}

run_deep_diagnostics <- function(dataset_name) {
  cli::cli_h2("Deep statistical audits: {dataset_name}")
  bundle <- readRDS(file.path(PROJECT_ROOT, "data", "processed", sprintf("%s_bundle.rds", dataset_name)))
  eda <- readRDS(file.path(PROJECT_ROOT, "outputs", "metrics", sprintf("%s_eda_diagnostics.rds", dataset_name)))
  bym2_full <- readRDS(file.path(PROJECT_ROOT, "outputs", "metrics", sprintf("%s_bym2_full.rds", dataset_name)))
  sf_df <- bundle$sf
  n <- nrow(sf_df)

  all_idx <- seq_len(n)
  df_raw <- sf::st_drop_geometry(sf_df)
  sc <- scale_train_test(df_raw, bundle$cont_covs, all_idx)
  x_df <- sc$x_scaled
  if (length(bundle$cat_covs) > 0L) {
    for (cv in bundle$cat_covs) {
      x_df[[cv]] <- df_raw[[cv]]
    }
  }

  # 1. Multicollinearity (VIF) on scaled covariates (+ spatial lags for Tier 3 check)
  vif_raw <- compute_vif_table(x_df)
  lag_df <- compute_cov_lags(sc$x_scaled, bundle$lw_queen_w, prefix = "lag_")
  vif_with_lags <- compute_vif_table(dplyr::bind_cols(x_df, lag_df))
  cli::cli_inform("Max VIF (raw covariates): {round(max(vif_raw$vif), 2)} | With W·X lags: {round(max(vif_with_lags$vif), 2)}")

  # 2. Distribution & overdispersion audit: Poisson GLM vs Negative Binomial GLM
  mod_df <- x_df
  mod_df$y <- sf_df$y
  mod_df$log_e <- log(sf_df$E)
  fit_pois <- stats::glm(y ~ . - log_e + offset(log_e), data = mod_df, family = stats::poisson())
  fit_nb <- MASS::glm.nb(y ~ . - log_e + offset(log_e), data = mod_df)

  mu_pois <- as.numeric(stats::fitted(fit_pois))
  mu_nb <- as.numeric(stats::fitted(fit_nb))
  theta_nb <- fit_nb$theta
  mu_bym2 <- as.numeric(bym2_full$mu_mean)

  obs_zeros <- sum(sf_df$y == 0)
  exp_zeros_pois <- sum(stats::dpois(0L, lambda = pmax(mu_pois, 1e-8)))
  exp_zeros_nb <- sum(stats::dnbinom(0L, mu = pmax(mu_nb, 1e-8), size = theta_nb))
  exp_zeros_bym2 <- sum(stats::dpois(0L, lambda = pmax(mu_bym2, 1e-8)))

  # 2b. Randomized quantile residuals (DHARMa-equivalent uniform [0, 1] check)
  rqr_pois <- compute_rqr_discrete(
    sf_df$y,
    cdf_fn = \(q) stats::ppois(q, lambda = pmax(mu_pois, 1e-8)),
    pmf_fn = \(k) stats::dpois(k, lambda = pmax(mu_pois, 1e-8))
  )
  rqr_nb <- compute_rqr_discrete(
    sf_df$y,
    cdf_fn = \(q) stats::pnbinom(q, mu = pmax(mu_nb, 1e-8), size = theta_nb),
    pmf_fn = \(k) stats::dnbinom(k, mu = pmax(mu_nb, 1e-8), size = theta_nb)
  )
  rqr_bym2 <- compute_rqr_discrete(
    sf_df$y,
    cdf_fn = \(q) stats::ppois(q, lambda = pmax(mu_bym2, 1e-8)),
    pmf_fn = \(k) stats::dpois(k, lambda = pmax(mu_bym2, 1e-8))
  )

  # Dispersion ratio on Pearson scale
  disp_pois <- sum(((sf_df$y - mu_pois) / sqrt(pmax(mu_pois, 1e-8)))^2) / stats::df.residual(fit_pois)
  disp_nb <- sum(((sf_df$y - mu_nb)^2) / (pmax(mu_nb, 1e-8) + pmax(mu_nb, 1e-8)^2 / theta_nb)) / stats::df.residual(fit_nb)
  disp_bym2 <- mean(((sf_df$y - mu_bym2) / sqrt(pmax(mu_bym2, 1e-8)))^2)

  # Spatial autocorrelation of BYM2 residuals vs Poisson GLM residuals
  set.seed(BENCHMARK_SEED)
  mi_pois <- spdep::moran.mc((sf_df$y - mu_pois) / sqrt(pmax(mu_pois, 1e-8)), bundle$lw_queen_w, nsim = 999L)
  set.seed(BENCHMARK_SEED)
  mi_nb <- spdep::moran.mc((sf_df$y - mu_nb) / sqrt(pmax(mu_nb, 1e-8) + pmax(mu_nb, 1e-8)^2 / theta_nb), bundle$lw_queen_w, nsim = 999L)
  set.seed(BENCHMARK_SEED)
  mi_bym2 <- spdep::moran.mc((sf_df$y - mu_bym2) / sqrt(pmax(mu_bym2, 1e-8)), bundle$lw_queen_w, nsim = 999L)

  dist_audit <- tibble::tibble(
    model = c("Poisson GLM", "Negative Binomial GLM", "R-INLA BYM2 (Full)"),
    aic = c(stats::AIC(fit_pois), stats::AIC(fit_nb), NA_real_),
    dic = c(NA_real_, NA_real_, bym2_full$dic),
    waic = c(NA_real_, NA_real_, bym2_full$waic),
    loglik = c(as.numeric(stats::logLik(fit_pois)), as.numeric(stats::logLik(fit_nb)), NA_real_),
    theta_nb = c(NA_real_, theta_nb, NA_real_),
    pearson_disp = c(disp_pois, disp_nb, disp_bym2),
    obs_zeros = obs_zeros,
    exp_zeros = c(exp_zeros_pois, exp_zeros_nb, exp_zeros_bym2),
    zero_ratio = c(
      ifelse(exp_zeros_pois > 0, obs_zeros / exp_zeros_pois, NA_real_),
      ifelse(exp_zeros_nb > 0, obs_zeros / exp_zeros_nb, NA_real_),
      ifelse(exp_zeros_bym2 > 0, obs_zeros / exp_zeros_bym2, NA_real_)
    ),
    rqr_ks_d = c(
      unname(stats::ks.test(rqr_pois, "punif")$statistic),
      unname(stats::ks.test(rqr_nb, "punif")$statistic),
      unname(stats::ks.test(rqr_bym2, "punif")$statistic)
    ),
    rqr_ks_p = c(
      stats::ks.test(rqr_pois, "punif")$p.value,
      stats::ks.test(rqr_nb, "punif")$p.value,
      stats::ks.test(rqr_bym2, "punif")$p.value
    ),
    resid_moran_i = c(
      unname(mi_pois$statistic),
      unname(mi_nb$statistic),
      unname(mi_bym2$statistic)
    ),
    resid_moran_p = c(mi_pois$p.value, mi_nb$p.value, mi_bym2$p.value)
  )

  # Compact RQR vectors for Q-Q plots
  rqr_tbl <- tibble::tibble(
    poisson_glm = rqr_pois,
    negbin_glm = rqr_nb,
    bym2_full = rqr_bym2
  )

  # 3. Exceedance probability P(RR > 1.25) classification audit + Fold-by-fold Spatial CV breakdown
  pred_dir <- file.path(PROJECT_ROOT, "outputs", "predictions")
  pat <- sprintf("^%s_spatial_(.+)\\.rds$", dataset_name)
  files <- list.files(pred_dir, pattern = pat, full.names = TRUE)

  truth_eb <- eda$eda_tbl$eb_smr > 1.25
  high_e_mask <- sf_df$E >= stats::median(sf_df$E)
  truth_highe <- (sf_df$y / sf_df$E) > 1.25

  fold_labels <- if (dataset_name == "england") {
    levels(sf_df$region)
  } else {
    paste0("Block ", sort(unique(bundle$folds$spatial)))
  }

  roc_rows <- list()
  roc_curves <- list()
  fold_rows <- list()

  for (fp in sort(files)) {
    m_name <- sub(pat, "\\1", basename(fp))
    df <- readRDS(fp) |> dplyr::arrange(match(id, sf_df$id))

    # Exceedance probability ROC (for models outputting exceed_125)
    if (any(is.finite(df$exceed_125))) {
      r_eb <- compute_roc_metrics(truth_eb, df$exceed_125)
      r_he <- compute_roc_metrics(truth_highe[high_e_mask], df$exceed_125[high_e_mask])
      if (!is.null(r_eb)) {
        roc_rows[[length(roc_rows) + 1L]] <- tibble::tibble(
          model = m_name, reference = "EB-SMR > 1.25",
          auc = r_eb$auc, auc_lo = r_eb$auc_lo, auc_hi = r_eb$auc_hi,
          youden_thresh = r_eb$youden_thresh, sensitivity = r_eb$sensitivity,
          specificity = r_eb$specificity, brier = r_eb$brier, bss = r_eb$bss,
          prevalence = r_eb$prev
        )
        roc_curves[[length(roc_curves) + 1L]] <- dplyr::mutate(r_eb$curve, model = m_name, reference = "EB-SMR > 1.25")
      }
      if (!is.null(r_he)) {
        roc_rows[[length(roc_rows) + 1L]] <- tibble::tibble(
          model = m_name, reference = "High-E Obs > 1.25",
          auc = r_he$auc, auc_lo = r_he$auc_lo, auc_hi = r_he$auc_hi,
          youden_thresh = r_he$youden_thresh, sensitivity = r_he$sensitivity,
          specificity = r_he$specificity, brier = r_he$brier, bss = r_he$bss,
          prevalence = r_he$prev
        )
      }
    }

    # Fold-by-fold Spatial CV failure breakdown
    f_tbl <- df |>
      dplyr::summarise(
        n_areas = dplyr::n(),
        pois_deviance = poisson_deviance_mean(y_obs, mu_hat),
        count_rmse = sqrt(mean((y_obs - mu_hat)^2)),
        mean_bias = mean(mu_hat - y_obs),
        rel_bias_pct = 100 * (sum(mu_hat) - sum(y_obs)) / pmax(sum(y_obs), 1),
        cov95 = mean(y_obs >= lo95 & y_obs <= hi95, na.rm = TRUE),
        .by = fold
      ) |>
      dplyr::mutate(
        model = m_name,
        fold_label = fold_labels[fold]
      )
    fold_rows[[length(fold_rows) + 1L]] <- f_tbl
  }

  # 4. Fixed-effects comparison table (OLS vs SAR vs Poisson GLM vs NB GLM vs BYM2)
  fe_bym2 <- bym2_full$fixed |>
    as.data.frame() |>
    tibble::rownames_to_column("term") |>
    tibble::as_tibble() |>
    dplyr::transmute(term, model = "R-INLA BYM2", estimate = mean, lo95 = `0.025quant`, hi95 = `0.975quant`)

  extract_glm_fe <- function(fit, label) {
    co <- summary(fit)$coefficients
    tibble::tibble(
      term = rownames(co),
      model = label,
      estimate = co[, 1L],
      lo95 = co[, 1L] - 1.96 * co[, 2L],
      hi95 = co[, 1L] + 1.96 * co[, 2L]
    )
  }
  extract_mat_fe <- function(co_mat, label) {
    tibble::tibble(
      term = rownames(co_mat),
      model = label,
      estimate = co_mat[, 1L],
      lo95 = co_mat[, 1L] - 1.96 * co_mat[, 2L],
      hi95 = co_mat[, 1L] + 1.96 * co_mat[, 2L]
    )
  }
  # Fallback OLS / SAR coefficients if eda_diagnostics.rds pre-dated saving them
  ols_coef_mat <- eda$ols_coef
  sar_coef_mat <- eda$sar_coef
  if (is.null(ols_coef_mat) || is.null(sar_coef_mat)) {
    ols_df <- x_df
    ols_df$z <- safe_log_rate(sf_df$y, sf_df$E)
    if (is.null(ols_coef_mat)) {
      ols_coef_mat <- summary(stats::lm(z ~ ., data = ols_df))$coefficients
    }
    if (is.null(sar_coef_mat)) {
      sar_tmp <- spatialreg::lagsarlm(z ~ ., data = ols_df, listw = bundle$lw_queen_w, method = "Matrix", zero.policy = TRUE)
      sar_coef_mat <- summary(sar_tmp)$Coef
    }
  }
  fe_tbl <- dplyr::bind_rows(
    extract_mat_fe(ols_coef_mat, "OLS (log-rate)"),
    extract_mat_fe(sar_coef_mat, "SAR (log-rate)"),
    extract_glm_fe(fit_pois, "Poisson GLM"),
    extract_glm_fe(fit_nb, "NegBin GLM"),
    fe_bym2
  )

  # Optional: quick T1-GLM-NB CV comparison (zero-leakage) for completeness
  out <- list(
    dataset = dataset_name,
    vif_raw = vif_raw,
    vif_with_lags = vif_with_lags,
    dist_audit = dist_audit,
    rqr_tbl = rqr_tbl,
    roc_summary = dplyr::bind_rows(roc_rows),
    roc_curves = dplyr::bind_rows(roc_curves),
    fold_breakdown = dplyr::bind_rows(fold_rows),
    fixed_effects = fe_tbl,
    nb_theta = theta_nb,
    obs_zeros = obs_zeros
  )
  out_path <- file.path(PROJECT_ROOT, "outputs", "metrics", sprintf("%s_deep_diagnostics.rds", dataset_name))
  saveRDS(out, out_path)
  cli::cli_alert_success("Saved deep diagnostics to {out_path}")
  print(dist_audit)
  if (nrow(out$roc_summary) > 0L) {
    print(dplyr::filter(out$roc_summary, reference == "EB-SMR > 1.25") |> dplyr::select(model, auc, brier, bss, youden_thresh))
  }
  invisible(out)
}

args <- commandArgs(trailingOnly = TRUE)
which_ds <- if (length(args) == 0L) "glasgow" else args[1L]
run_deep_diagnostics(which_ds)
