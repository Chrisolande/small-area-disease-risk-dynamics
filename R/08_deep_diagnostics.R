# Script 08: Deep Statistical Audits (Paper-Grounded Diagnostics)
# Computes for a completed dataset (outputs/metrics/<dataset>_deep_diagnostics.rds):
#   1. Parametric overdispersion & zero-count calibration (Poisson GLM vs NB GLM vs BYM2)
#   2. Out-of-fold Randomized PIT audit across all probabilistic models
#      (Czado, Gneiting & Held, 2009, Biometrics) — replaces invalid in-sample BYM2 RQR
#   3. Exact multicollinearity audit (VIFs raw vs. W·X lags)
#   4. Strictly proper Observable Exceedance ROC / Brier / BSS
#      (P(Y_new > floor(1.25*E)) vs observed I(Y > floor(1.25*E))) with spatially valid
#      block-bootstrap AUC 95% CIs (zero pROC / i.i.d. DeLong dependency),
#      plus explicitly labeled Hotspot Concordance (EB-SMR > 1.25)
#   5. Richardson et al. (2004, EHP) public-health decision-rule audit:
#      P(RR > 1.25) > {0.70, 0.80, 0.90} stratified by E < 5 vs E >= 5 (or median E)
#   6. Spatial+ confounding audit (Dupont, Wood & Augustin, 2022, Biometrics) +
#      per-covariate spatial R^2 appended to fixed-effects forest table
#   7. Goodness-of-Smoothing balance summary (Duncan & Mengersen, 2020, PLoS ONE)
#   8. Fold-by-fold Spatial CV failure breakdown (per block / official English Region)

suppressPackageStartupMessages({
  library(sf)
  library(spdep)
  library(MASS)
  library(mgcv)
  library(dplyr)
  library(tidyr)
  library(purrr)
  library(tibble)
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
  mm <- stats::model.matrix(~ ., data = x_df)[, -1L, drop = FALSE]
  vifs <- purrr::map_dbl(seq_len(ncol(mm)), \(j) {
    fit <- stats::lm(mm[, j] ~ mm[, -j, drop = FALSE])
    r2 <- summary(fit)$r.squared
    if (is.na(r2) || r2 >= 0.999999) Inf else 1 / (1 - r2)
  })
  tibble::tibble(term = colnames(mm), vif = vifs)
}

exact_auc_fast <- function(y_bin, score) {
  y <- as.integer(y_bin)
  pos <- score[y == 1L]
  neg <- score[y == 0L]
  if (length(pos) == 0L || length(neg) == 0L) return(NA_real_)
  r <- rank(c(pos, neg))
  n_pos <- as.numeric(length(pos))
  n_neg <- as.numeric(length(neg))
  (sum(r[seq_len(length(pos))]) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
}

# Zero-dependency exact ROC + Youden threshold + spatially valid block-bootstrap AUC 95% CI.
compute_roc_metrics_spatial <- function(truth_bin, prob_vec, blocks, n_boot = 500L, seed_val = BENCHMARK_SEED) {
  ok <- is.finite(truth_bin) & is.finite(prob_vec)
  y_t <- as.integer(truth_bin[ok])
  p_t <- pmin(pmax(as.numeric(prob_vec[ok]), 0), 1)
  blk_t <- blocks[ok]
  n_pos <- sum(y_t == 1L)
  n_neg <- sum(y_t == 0L)
  if (n_pos == 0L || n_neg == 0L) return(NULL)

  ord <- order(p_t, decreasing = TRUE)
  y_s <- y_t[ord]
  p_s <- p_t[ord]
  tp <- cumsum(y_s == 1L)
  fp <- cumsum(y_s == 0L)
  last_tie <- c(which(diff(p_s) != 0), length(p_s))
  tpr <- c(0, tp[last_tie] / n_pos)
  fpr <- c(0, fp[last_tie] / n_neg)
  thr <- c(Inf, p_s[last_tie])

  auc_val <- sum(diff(fpr) * (tpr[-1L] + tpr[-length(tpr)]) / 2)
  youden_i <- which.max(tpr - fpr)
  best_thr <- thr[youden_i]
  if (!is.finite(best_thr)) best_thr <- max(p_s, na.rm = TRUE)

  # Spatial block bootstrap for AUC 95% CI
  u_b <- sort(unique(blk_t))
  n_b <- length(u_b)
  blk_idx <- lapply(u_b, \(b) which(blk_t == b))
  set.seed(seed_val)
  boot_auc <- replicate(n_boot, {
    sel <- sample.int(n_b, n_b, replace = TRUE)
    idx <- unlist(blk_idx[sel], use.names = FALSE)
    exact_auc_fast(y_t[idx], p_t[idx])
  })
  ci_val <- stats::quantile(boot_auc, probs = c(0.025, 0.975), na.rm = TRUE, names = FALSE)

  brier <- mean((p_t - y_t)^2)
  p_base <- mean(y_t)
  brier_ref <- mean((p_base - y_t)^2)
  bss <- 1 - brier / brier_ref

  idx_c <- unique(round(seq(1, length(fpr), length.out = min(250L, length(fpr)))))
  curve_df <- tibble::tibble(fpr = fpr[idx_c], tpr = tpr[idx_c]) |>
    dplyr::arrange(fpr, tpr)

  list(
    auc = auc_val,
    auc_lo = ci_val[1L],
    auc_hi = ci_val[2L],
    youden_thresh = best_thr,
    sensitivity = tpr[youden_i],
    specificity = 1 - fpr[youden_i],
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

  eda_ord <- eda$eda_tbl |> dplyr::arrange(match(id, sf_df$id))
  stopifnot(identical(eda_ord$id, sf_df$id))

  # Deterministic contiguous spatial blocks for spatially valid ROC CIs
  set.seed(BENCHMARK_SEED)
  n_blk <- if (dataset_name == "england") 45L else 15L
  blocks <- as.integer(stats::kmeans(bundle$coords, centers = n_blk, iter.max = 60L, nstart = 15L)$cluster)

  all_idx <- seq_len(n)
  df_raw <- sf::st_drop_geometry(sf_df)
  sc <- scale_train_test(df_raw, bundle$cont_covs, all_idx)
  x_df <- sc$x_scaled
  if (length(bundle$cat_covs) > 0L) {
    for (cv in bundle$cat_covs) x_df[[cv]] <- df_raw[[cv]]
  }

  # 1. Multicollinearity (VIF) on scaled covariates (+ spatial lags)
  vif_raw <- compute_vif_table(x_df)
  lag_df <- compute_cov_lags(sc$x_scaled, bundle$lw_queen_w, prefix = "lag_")
  vif_with_lags <- compute_vif_table(dplyr::bind_cols(x_df, lag_df))
  cli::cli_inform("Max VIF (raw covariates): {round(max(vif_raw$vif), 2)} | With W·X lags: {round(max(vif_with_lags$vif), 2)}")

  # 2. Parametric distribution & overdispersion audit (Poisson GLM vs NB GLM vs BYM2)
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
  # Use out-of-fold BYM2 PIT when available instead of invalid in-sample plug-in RQR.
  bym2_sp_path <- file.path(PROJECT_ROOT, "outputs", "predictions", sprintf("%s_spatial_t2_bym2.rds", dataset_name))
  rqr_bym2 <- if (file.exists(bym2_sp_path)) {
    b_sp <- readRDS(bym2_sp_path) |> dplyr::arrange(match(id, sf_df$id))
    if ("pit_u" %in% names(b_sp) && all(is.finite(b_sp$pit_u))) {
      b_sp$pit_u
    } else {
      compute_rqr_discrete(sf_df$y, \(q) stats::ppois(q, pmax(mu_bym2, 1e-8)), \(k) stats::dpois(k, pmax(mu_bym2, 1e-8)))
    }
  } else {
    compute_rqr_discrete(sf_df$y, \(q) stats::ppois(q, pmax(mu_bym2, 1e-8)), \(k) stats::dpois(k, pmax(mu_bym2, 1e-8)))
  }

  disp_pois <- sum(((sf_df$y - mu_pois) / sqrt(pmax(mu_pois, 1e-8)))^2) / stats::df.residual(fit_pois)
  disp_nb <- sum(((sf_df$y - mu_nb)^2) / (pmax(mu_nb, 1e-8) + pmax(mu_nb, 1e-8)^2 / theta_nb)) / stats::df.residual(fit_nb)
  disp_bym2 <- mean(((sf_df$y - mu_bym2) / sqrt(pmax(mu_bym2, 1e-8)))^2)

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
    resid_moran_i = c(unname(mi_pois$statistic), unname(mi_nb$statistic), unname(mi_bym2$statistic)),
    resid_moran_p = c(mi_pois$p.value, mi_nb$p.value, mi_bym2$p.value)
  )

  rqr_tbl <- tibble::tibble(poisson_glm = rqr_pois, negbin_glm = rqr_nb, bym2_full = rqr_bym2)

  # 3. Spatial CV Audits: OOF PIT, Observable Exceedance ROC, Richardson (2004) Decision Rules,
  #    Goodness-of-Smoothing (Duncan & Mengersen 2020), and Fold Breakdown
  pred_dir <- file.path(PROJECT_ROOT, "outputs", "predictions")
  pat <- sprintf("^%s_spatial_(.+)\\.rds$", dataset_name)
  files <- list.files(pred_dir, pattern = pat, full.names = TRUE)

  truth_obs_exc <- as.integer(sf_df$y > floor(1.25 * sf_df$E))
  truth_eb <- as.integer(eda_ord$eb_smr > 1.25)
  high_e_mask <- sf_df$E >= stats::median(sf_df$E)
  truth_highe <- as.integer((sf_df$y / sf_df$E) > 1.25)

  e_strata <- if (dataset_name == "england") {
    ifelse(sf_df$E < 5, "Sparse (E < 5)", "Dense (E >= 5)")
  } else {
    ifelse(sf_df$E < stats::median(sf_df$E), "Lower-E half", "Upper-E half")
  }

  fold_labels <- if (dataset_name == "england") {
    levels(sf_df$region)
  } else {
    paste0("Block ", sort(unique(bundle$folds$spatial)))
  }

  sd_log_smr <- stats::sd(log(pmax(sf_df$smr, 0.05)))
  sd_log_eb <- stats::sd(log(pmax(eda_ord$eb_smr, 0.05)))

  roc_rows <- list()
  roc_curves <- list()
  fold_rows <- list()
  pit_rows <- list()
  pit_hist_rows <- list()
  pit_summary_rows <- list()
  rich_rows <- list()
  smooth_rows <- list()

  for (fp in sort(files)) {
    m_name <- sub(pat, "\\1", basename(fp))
    df <- readRDS(fp) |> dplyr::arrange(match(id, sf_df$id))
    if (nrow(df) != n || !identical(df$id, sf_df$id)) next

    # 3a. Out-of-fold Randomized PIT (Czado et al., 2009)
    if ("pit_u" %in% names(df) && all(is.finite(df$pit_u))) {
      u <- pmin(pmax(df$pit_u, 0), 1)
      pit_rows[[length(pit_rows) + 1L]] <- tibble::tibble(model = m_name, pit_u = u)
      h <- graphics::hist(u, breaks = seq(0, 1, by = 0.1), plot = FALSE)
      pit_hist_rows[[length(pit_hist_rows) + 1L]] <- tibble::tibble(
        model = m_name,
        bin_mid = h$mids,
        rel_freq = h$counts / sum(h$counts),
        density = h$density
      )
      pit_summary_rows[[length(pit_summary_rows) + 1L]] <- tibble::tibble(
        model = m_name,
        pit_mean = mean(u),
        pit_sd = stats::sd(u),
        ideal_sd = 1 / sqrt(12),
        dispersion_diag = dplyr::case_when(
          stats::sd(u) > 0.315 ~ "Under-dispersed (intervals too narrow)",
          stats::sd(u) < 0.260 ~ "Over-dispersed (intervals too wide)",
          .default = "Well-calibrated (near Uniform)"
        ),
        pit_ks_d = unname(stats::ks.test(u, "punif")$statistic)
      )
    }

    # 3b. Strictly Proper Observable Exceedance ROC / Brier / BSS
    if ("exceed_obs_125" %in% names(df) && all(is.finite(df$exceed_obs_125))) {
      r_obs <- compute_roc_metrics_spatial(truth_obs_exc, df$exceed_obs_125, blocks)
      if (!is.null(r_obs)) {
        roc_rows[[length(roc_rows) + 1L]] <- tibble::tibble(
          model = m_name, reference = "Observable Y > floor(1.25*E)",
          auc = r_obs$auc, auc_lo = r_obs$auc_lo, auc_hi = r_obs$auc_hi,
          youden_thresh = r_obs$youden_thresh, sensitivity = r_obs$sensitivity,
          specificity = r_obs$specificity, brier = r_obs$brier, bss = r_obs$bss,
          prevalence = r_obs$prev
        )
        roc_curves[[length(roc_curves) + 1L]] <- dplyr::mutate(
          r_obs$curve, model = m_name, reference = "Observable Y > floor(1.25*E)"
        )
      }
    }

    # 3c. Hotspot Concordance vs EB-SMR > 1.25 & High-E Obs > 1.25
    if (any(is.finite(df$exceed_125))) {
      r_eb <- compute_roc_metrics_spatial(truth_eb, df$exceed_125, blocks)
      r_he <- compute_roc_metrics_spatial(truth_highe[high_e_mask], df$exceed_125[high_e_mask], blocks[high_e_mask])
      if (!is.null(r_eb)) {
        roc_rows[[length(roc_rows) + 1L]] <- tibble::tibble(
          model = m_name, reference = "Hotspot concordance (EB-SMR > 1.25)",
          auc = r_eb$auc, auc_lo = r_eb$auc_lo, auc_hi = r_eb$auc_hi,
          youden_thresh = r_eb$youden_thresh, sensitivity = r_eb$sensitivity,
          specificity = r_eb$specificity, brier = r_eb$brier, bss = r_eb$bss,
          prevalence = r_eb$prev
        )
        roc_curves[[length(roc_curves) + 1L]] <- dplyr::mutate(
          r_eb$curve, model = m_name, reference = "Hotspot concordance (EB-SMR > 1.25)"
        )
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

      # 3d. Richardson et al. (2004, EHP) Public-Health Decision-Rule Audit
      for (thr in c(0.70, 0.80, 0.90)) {
        flagged <- df$exceed_125 > thr
        for (st_nm in c("All", unique(e_strata))) {
          idx_s <- if (st_nm == "All") seq_len(n) else which(e_strata == st_nm)
          fl_s <- flagged[idx_s]
          y_s <- sf_df$y[idx_s]
          e_s <- sf_df$E[idx_s]
          eb_s <- truth_eb[idx_s] == 1L
          obs_s <- truth_obs_exc[idx_s] == 1L
          n_fl <- sum(fl_s, na.rm = TRUE)
          rich_rows[[length(rich_rows) + 1L]] <- tibble::tibble(
            dataset = dataset_name,
            model = m_name,
            prob_thresh = thr,
            stratum = st_nm,
            n_areas = length(idx_s),
            n_flagged = as.integer(n_fl),
            alarm_rate = n_fl / length(idx_s),
            flagged_mean_smr = if (n_fl > 0L) sum(y_s[fl_s]) / sum(e_s[fl_s]) else NA_real_,
            flagged_obs_hit_rate = if (n_fl > 0L) mean(obs_s[fl_s]) else NA_real_,
            eb_precision = if (n_fl > 0L) mean(eb_s[fl_s]) else NA_real_,
            eb_sensitivity = if (sum(eb_s) > 0L) sum(fl_s & eb_s) / sum(eb_s) else NA_real_
          )
        }
      }
    }

    # 3e. Goodness-of-Smoothing Balance (Duncan & Mengersen, 2020)
    sd_log_hat <- stats::sd(log(pmax(df$rr_hat, 1e-4)))
    smooth_rows[[length(smooth_rows) + 1L]] <- tibble::tibble(
      dataset = dataset_name,
      model = m_name,
      pois_deviance = poisson_deviance_mean(df$y_obs, df$mu_hat),
      sd_log_rr = sd_log_hat,
      ratio_vs_eb = sd_log_hat / sd_log_eb,
      ratio_vs_raw_smr = sd_log_hat / sd_log_smr,
      rr_cor_eb = stats::cor(df$rr_hat, eda_ord$eb_smr),
      rr_iqr = stats::IQR(df$rr_hat)
    )

    # 3f. Fold-by-fold Spatial CV failure breakdown
    f_tbl <- df |>
      dplyr::summarise(
        n_areas = dplyr::n(),
        pois_deviance = poisson_deviance_mean(y_obs, mu_hat),
        count_rmse = sqrt(mean((y_obs - mu_hat)^2)),
        mean_bias = mean(mu_hat - y_obs),
        rel_bias_pct = 100 * (sum(mu_hat) - sum(y_obs)) / pmax(sum(y_obs), 1),
        cov95 = if (any(is.finite(lo95) & is.finite(hi95))) mean(y_obs >= lo95 & y_obs <= hi95, na.rm = TRUE) else NA_real_,
        .by = fold
      ) |>
      dplyr::mutate(model = m_name, fold_label = fold_labels[fold])
    fold_rows[[length(fold_rows) + 1L]] <- f_tbl
  }

  # 4. Fixed-Effects Forest Table + Spatial+ Confounding Audit (Dupont, Wood & Augustin, 2022)
  k_sp <- if (n <= 400L) 25L else 60L
  coord_sc <- scale_train_test(df_raw, c("easting", "northing"), all_idx)$x_scaled
  sp_r2_rows <- list()
  resid_covs <- list()
  for (cv in bundle$cont_covs) {
    tmp_df <- tibble::tibble(xc = x_df[[cv]], easting = coord_sc$easting, northing = coord_sc$northing)
    fit_x <- mgcv::gam(xc ~ s(easting, northing, k = k_sp), data = tmp_df, method = "REML")
    resid_covs[[cv]] <- as.numeric(stats::residuals(fit_x))
    sp_r2_rows[[length(sp_r2_rows) + 1L]] <- tibble::tibble(
      dataset = dataset_name,
      term = cv,
      spatial_r2 = max(0, summary(fit_x)$r.sq),
      smooth_edf = sum(fit_x$edf) - 1
    )
  }
  spatial_confounding_r2 <- dplyr::bind_rows(sp_r2_rows)
  cli::cli_inform(
    "Spatial+ covariate R^2 explained by geography: {paste(sprintf('%s=%.2f', spatial_confounding_r2$term, spatial_confounding_r2$spatial_r2), collapse = ', ')}"
  )

  sp_plus_df <- dplyr::bind_cols(tibble::as_tibble(resid_covs), coord_sc)
  if (length(bundle$cat_covs) > 0L) {
    for (cv in bundle$cat_covs) sp_plus_df[[cv]] <- x_df[[cv]]
  }
  sp_plus_df$y <- sf_df$y
  sp_plus_df$log_e <- log(sf_df$E)
  cov_terms <- paste(names(x_df), collapse = " + ")
  fml_sp_plus <- stats::as.formula(paste0(
    "y ~ ", cov_terms, " + s(easting, northing, k = ", k_sp, ") + offset(log_e)"
  ))
  fit_sp_plus <- mgcv::gam(fml_sp_plus, data = sp_plus_df, family = mgcv::nb(), method = "REML")
  pt_sp <- summary(fit_sp_plus)$p.table
  fe_sp_plus <- tibble::tibble(
    term = rownames(pt_sp),
    model = "Spatial+ (NB-GAM)",
    estimate = pt_sp[, 1L],
    lo95 = pt_sp[, 1L] - 1.96 * pt_sp[, 2L],
    hi95 = pt_sp[, 1L] + 1.96 * pt_sp[, 2L]
  )

  fe_bym2 <- bym2_full$fixed |>
    as.data.frame() |>
    tibble::rownames_to_column("term") |>
    tibble::as_tibble() |>
    dplyr::transmute(term, model = "R-INLA BYM2", estimate = mean, lo95 = `0.025quant`, hi95 = `0.975quant`)

  extract_glm_fe <- function(fit, label) {
    co <- summary(fit)$coefficients
    tibble::tibble(term = rownames(co), model = label, estimate = co[, 1L],
                   lo95 = co[, 1L] - 1.96 * co[, 2L], hi95 = co[, 1L] + 1.96 * co[, 2L])
  }
  extract_mat_fe <- function(co_mat, label) {
    tibble::tibble(term = rownames(co_mat), model = label, estimate = co_mat[, 1L],
                   lo95 = co_mat[, 1L] - 1.96 * co_mat[, 2L], hi95 = co_mat[, 1L] + 1.96 * co_mat[, 2L])
  }

  ols_coef_mat <- eda$ols_coef
  sar_coef_mat <- eda$sar_coef
  if (is.null(ols_coef_mat) || is.null(sar_coef_mat)) {
    ols_df <- x_df
    ols_df$z <- safe_log_rate(sf_df$y, sf_df$E)
    if (is.null(ols_coef_mat)) ols_coef_mat <- summary(stats::lm(z ~ ., data = ols_df))$coefficients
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
    fe_bym2,
    fe_sp_plus
  )

  out <- list(
    dataset = dataset_name,
    vif_raw = vif_raw,
    vif_with_lags = vif_with_lags,
    dist_audit = dist_audit,
    rqr_tbl = rqr_tbl,
    oof_pit_tbl = dplyr::bind_rows(pit_rows),
    oof_pit_hist = dplyr::bind_rows(pit_hist_rows),
    oof_pit_summary = dplyr::bind_rows(pit_summary_rows),
    roc_summary = dplyr::bind_rows(roc_rows),
    roc_curves = dplyr::bind_rows(roc_curves),
    richardson_audit = dplyr::bind_rows(rich_rows),
    goodness_of_smoothing = dplyr::bind_rows(smooth_rows),
    fold_breakdown = dplyr::bind_rows(fold_rows),
    fixed_effects = fe_tbl,
    spatial_confounding_r2 = spatial_confounding_r2,
    nb_theta = theta_nb,
    obs_zeros = obs_zeros
  )

  out_path <- file.path(PROJECT_ROOT, "outputs", "metrics", sprintf("%s_deep_diagnostics.rds", dataset_name))
  saveRDS(out, out_path)
  cli::cli_alert_success("Saved deep diagnostics to {out_path}")

  if (nrow(out$oof_pit_summary) > 0L) {
    cli::cli_h3("OOF Randomized PIT Summary ({dataset_name} Spatial CV)")
    print(out$oof_pit_summary, n = 20)
  }
  if (nrow(out$roc_summary) > 0L) {
    cli::cli_h3("Observable Exceedance ROC ({dataset_name} Spatial CV)")
    print(
      dplyr::filter(out$roc_summary, reference == "Observable Y > floor(1.25*E)") |>
        dplyr::arrange(dplyr::desc(auc)) |>
        dplyr::select(model, auc, auc_lo, auc_hi, brier, bss),
      n = 20
    )
  }
  invisible(out)
}

args <- commandArgs(trailingOnly = TRUE)
which_ds <- if (length(args) == 0L) "glasgow" else args[1L]
run_deep_diagnostics(which_ds)
