# Script 02: Tier 1 — Classical Spatial Statistics & Parametric Count Baselines
# Exploratory: SMR, Empirical Bayes (EBest), Global Moran's I, FDR-corrected LISA
#              & Getis-Ord Gi*, OLS -> Anselin LM tests (+ Anscombe variance-stabilized
#              and E-weighted WLS sensitivity checks) -> SAR impacts.
# Out-of-fold CV (random & spatial): t1_glm, t1_nb_glm, t1_sar (BLUP), t1_sem (BLUP).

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
      fac <- df_raw[[cv]]
      tr_levels <- unique(as.character(fac[train_idx]))
      mode_lvl <- names(which.max(table(as.character(fac[train_idx]))))
      vals <- ifelse(as.character(fac) %in% tr_levels, as.character(fac), mode_lvl)
      x_df[[cv]] <- factor(vals, levels = tr_levels)
    }
  }
  x_df
}

# Compute diag((A^{-1})(A^{-T})) for sparse A = I - rho * W_r.
# Exact dense solve for N <= 1000; single sparse LU + Rademacher Hutchinson probes above.
estimate_inv_aat_diag <- function(a_mat, n_probes = 160L, seed_val = BENCHMARK_SEED) {
  n <- nrow(a_mat)
  if (n <= 1000L) {
    inv_a <- as.matrix(Matrix::solve(a_mat))
    return(rowSums(inv_a^2))
  }
  set.seed(seed_val)
  z_mat <- matrix(sample(c(-1.0, 1.0), n * n_probes, replace = TRUE), nrow = n, ncol = n_probes)
  lu_a <- Matrix::lu(a_mat)
  sol <- as.matrix(Matrix::solve(lu_a, z_mat))
  rowMeans(sol^2)
}

# Exact sparse Gaussian BLUP on unobserved test nodes U given observed train nodes O
# under precision matrix Omega = A^T A (Goulard, Laurent & Thomas-Agnan, 2017):
#   E[z_U | z_O] = mu_U - Omega_{UU}^{-1} Omega_{UO} (z_O - mu_O)
compute_gaussian_blup <- function(a_mat, mu_all, z_obs_all, train_idx, test_idx, s2, seed_val) {
  omega <- Matrix::crossprod(a_mat) # symmetric PSD sparse
  omega_uu <- Matrix::forceSymmetric(omega[test_idx, test_idx, drop = FALSE])
  omega_uo <- omega[test_idx, train_idx, drop = FALSE]
  rhs <- as.numeric(omega_uo %*% (z_obs_all[train_idx] - mu_all[train_idx]))
  z_pred <- mu_all[test_idx] - as.numeric(Matrix::solve(omega_uu, rhs))

  # Conditional variance diag(s2 * Omega_{UU}^{-1}) via exact solve (N_U <= 1000) or probes.
  n_u <- length(test_idx)
  if (n_u <= 1000L) {
    v_diag <- s2 * diag(as.matrix(Matrix::solve(omega_uu)))
  } else {
    set.seed(seed_val)
    n_p <- 120L
    z_p <- matrix(sample(c(-1.0, 1.0), n_u * n_p, replace = TRUE), nrow = n_u, ncol = n_p)
    sol <- as.matrix(Matrix::solve(omega_uu, z_p))
    v_diag <- s2 * pmax(rowMeans(z_p * sol), 1e-6)
  }
  list(z_pred = z_pred, var_pred = pmax(v_diag, 1e-6))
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
  lisa_p <- if (length(lisa_p_col) == 0L) lisa[, ncol(lisa)] else lisa[, lisa_p_col[1L]]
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

  # OLS -> Anselin LM tests on continuity-corrected log-rate
  all_idx <- seq_len(nrow(sf_df))
  x_df <- build_model_matrix_df(bundle, all_idx)
  ols_df <- x_df
  ols_df$z <- safe_log_rate(sf_df$y, sf_df$E)
  ols_fit <- stats::lm(z ~ ., data = ols_df)
  lm_tests <- spdep::lm.RStests(
    ols_fit, listw = lw_w, test = c("RSerr", "RSlag", "adjRSerr", "adjRSlag"),
    zero.policy = TRUE
  )

  # Heteroscedasticity sensitivity checks for Anselin LM verdict:
  # (a) Anscombe variance-stabilized Poisson residual z_ans = 2*(sqrt(y + 3/8) - sqrt(E + 3/8))
  ans_df <- x_df
  ans_df$z_ans <- 2 * (sqrt(sf_df$y + 0.375) - sqrt(sf_df$E + 0.375))
  ans_fit <- stats::lm(z_ans ~ ., data = ans_df)
  lm_tests_anscombe <- spdep::lm.RStests(
    ans_fit, listw = lw_w, test = c("RSerr", "RSlag", "adjRSerr", "adjRSlag"),
    zero.policy = TRUE
  )
  # (b) Expected-count WLS transformed model (sqrt(E) * z ~ sqrt(E) * X)
  w_sqrt <- sqrt(sf_df$E / mean(sf_df$E))
  x_mm_w <- stats::model.matrix(~ ., data = x_df) * w_sqrt
  z_w <- ols_df$z * w_sqrt
  wls_fit <- stats::lm(z_w ~ x_mm_w - 1)
  lm_tests_wls <- spdep::lm.RStests(
    wls_fit, listw = lw_w, test = c("RSerr", "RSlag", "adjRSerr", "adjRSlag"),
    zero.policy = TRUE
  )

  set.seed(BENCHMARK_SEED)
  ols_moran <- spdep::moran.mc(stats::residuals(ols_fit), listw = lw_w, nsim = 999L)

  # Full-data SAR for direct / indirect spillover impacts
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
      lm_tests_anscombe = summary(lm_tests_anscombe),
      lm_tests_wls = summary(lm_tests_wls),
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
    "Anselin Robust LM sensitivity — Anscombe: adjRSerr={round(unname(lm_tests_anscombe$adjRSerr$statistic), 2)} vs adjRSlag={round(unname(lm_tests_anscombe$adjRSlag$statistic), 2)} | WLS(E): adjRSerr={round(unname(lm_tests_wls$adjRSerr$statistic), 2)} vs adjRSlag={round(unname(lm_tests_wls$adjRSlag$statistic), 2)}"
  )
  invisible(eda_tbl)
}

run_t1_cv <- function(bundle, regime) {
  cli::cli_h2("Tier 1 CV ({regime}): {bundle$dataset}")
  sf_df <- bundle$sf
  folds <- bundle$folds[[regime]]
  fold_ids <- sort(unique(folds))
  n <- nrow(sf_df)

  w_r <- listw_to_sparse(bundle$lw_queen_w)
  i_n <- Matrix::Diagonal(n)

  glm_list <- list()
  nb_list <- list()
  sar_list <- list()
  sem_list <- list()

  for (f in fold_ids) {
    train_idx <- which(folds != f)
    test_idx <- which(folds == f)
    x_df <- build_model_matrix_df(bundle, train_idx)

    nb_tr <- spdep::subset.nb(bundle$nb_queen, folds != f)
    lw_tr <- spdep::nb2listw(nb_tr, style = "W", zero.policy = TRUE)

    tr_glm <- x_df[train_idx, , drop = FALSE]
    tr_glm$y <- sf_df$y[train_idx]
    tr_glm$log_e <- log(sf_df$E[train_idx])
    te_glm <- x_df[test_idx, , drop = FALSE]
    te_glm$log_e <- log(sf_df$E[test_idx])
    x_te_mm <- stats::model.matrix(stats::as.formula(paste0("~ ", paste(names(x_df), collapse = " + "))), data = te_glm)

    # --- T1-GLM (Pure Poisson baseline; genuine raw Poisson PI + proper scores) ---
    t0 <- proc.time()[["elapsed"]]
    fit_glm <- stats::glm(y ~ . - log_e + offset(log_e), data = tr_glm, family = stats::poisson())
    mu_glm <- as.numeric(stats::predict(fit_glm, newdata = te_glm, type = "response"))
    lo95_glm <- stats::qpois(0.025, lambda = pmax(mu_glm, 1e-8))
    hi95_glm <- stats::qpois(0.975, lambda = pmax(mu_glm, 1e-8))
    set.seed(BENCHMARK_SEED + f)
    b_draws_p <- MASS::mvrnorm(n = 300L, mu = stats::coef(fit_glm), Sigma = stats::vcov(fit_glm))
    rr_draws_p <- exp(x_te_mm %*% t(b_draws_p))
    ex125_glm <- rowMeans(rr_draws_p > 1.25)
    ps_glm <- compute_count_proper_scores_parametric(
      y_obs = sf_df$y[test_idx], e_obs = sf_df$E[test_idx],
      mu_hat = mu_glm, size_nb = NULL, seed_val = BENCHMARK_SEED + f
    )
    dt_glm <- proc.time()[["elapsed"]] - t0

    glm_list[[length(glm_list) + 1L]] <- build_pred_tibble(
      id = sf_df$id[test_idx], fold = f,
      y_obs = sf_df$y[test_idx], e_obs = sf_df$E[test_idx],
      mu_hat = mu_glm, lo95 = lo95_glm, hi95 = hi95_glm,
      exceed_125 = ex125_glm,
      runtime_sec = dt_glm, peak_ram_mb = get_rss_mb(),
      pred_loglik = ps_glm$pred_loglik, pred_rps = ps_glm$pred_rps,
      pit_u = ps_glm$pit_u, exceed_obs_125 = ps_glm$exceed_obs_125
    )

    # --- T1-NB-GLM (Non-spatial Negative Binomial baseline; isolates overdispersion) ---
    t0 <- proc.time()[["elapsed"]]
    fit_nb <- MASS::glm.nb(y ~ . - log_e + offset(log_e), data = tr_glm)
    theta_nb <- fit_nb$theta
    set.seed(BENCHMARK_SEED + f)
    b_draws_nb <- MASS::mvrnorm(n = 400L, mu = stats::coef(fit_nb), Sigma = stats::vcov(fit_nb))
    rr_draws_nb <- exp(x_te_mm %*% t(b_draws_nb))
    mu_draws_nb <- rr_draws_nb * sf_df$E[test_idx]
    y_draws_nb <- matrix(
      stats::rnbinom(length(mu_draws_nb), mu = pmax(mu_draws_nb, 1e-8), size = theta_nb),
      nrow = nrow(mu_draws_nb), ncol = ncol(mu_draws_nb)
    )
    ps_nb <- compute_count_proper_scores_draws(
      y_obs = sf_df$y[test_idx], e_obs = sf_df$E[test_idx],
      mu_draws = mu_draws_nb, y_pred_mat = y_draws_nb,
      theta_nb = theta_nb, seed_val = BENCHMARK_SEED + f
    )
    dt_nb <- proc.time()[["elapsed"]] - t0

    nb_list[[length(nb_list) + 1L]] <- build_pred_tibble(
      id = sf_df$id[test_idx], fold = f,
      y_obs = sf_df$y[test_idx], e_obs = sf_df$E[test_idx],
      mu_hat = rowMeans(mu_draws_nb), rr_hat = rowMeans(rr_draws_nb),
      lo95 = apply(y_draws_nb, 1L, stats::quantile, probs = 0.025, names = FALSE),
      hi95 = apply(y_draws_nb, 1L, stats::quantile, probs = 0.975, names = FALSE),
      exceed_125 = rowMeans(rr_draws_nb > 1.25),
      runtime_sec = dt_nb, peak_ram_mb = get_rss_mb(),
      pred_loglik = ps_nb$pred_loglik, pred_rps = ps_nb$pred_rps,
      pit_u = ps_nb$pit_u, exceed_obs_125 = ps_nb$exceed_obs_125
    )

    # Shared design matrix & continuity-corrected log-rate for SAR/SEM.
    z_all <- safe_log_rate(sf_df$y, sf_df$E)
    tr_sp <- x_df[train_idx, , drop = FALSE]
    tr_sp$z <- z_all[train_idx]
    x_all_mm <- stats::model.matrix(~ ., data = x_df)

    # --- T1-SAR (Exact Gaussian BLUP in Random CV; proper variance in Spatial CV) ---
    t0 <- proc.time()[["elapsed"]]
    fit_sar <- spatialreg::lagsarlm(
      z ~ ., data = tr_sp, listw = lw_tr, method = "Matrix", zero.policy = TRUE
    )
    beta_sar <- fit_sar$coefficients
    rho_sar <- unname(fit_sar$rho)
    sig2_sar <- fit_sar$s2
    xb_all <- as.numeric(x_all_mm %*% beta_sar)
    a_sar <- i_n - rho_sar * w_r
    z_ts <- as.numeric(Matrix::solve(a_sar, xb_all))

    if (regime == "random") {
      blup_sar <- compute_gaussian_blup(
        a_sar, mu_all = z_ts, z_obs_all = z_all,
        train_idx = train_idx, test_idx = test_idx,
        s2 = sig2_sar, seed_val = BENCHMARK_SEED + f
      )
      z_pred_sar <- blup_sar$z_pred
      v_pred_sar <- blup_sar$var_pred
    } else {
      z_pred_sar <- z_ts[test_idx]
      v_pred_sar <- sig2_sar * estimate_inv_aat_diag(a_sar, seed_val = BENCHMARK_SEED + f)[test_idx]
    }
    mu_sar <- pmax((sf_df$E[test_idx] + 0.5) * exp(z_pred_sar + 0.5 * v_pred_sar) - 0.5, 1e-8)
    rr_sar <- mu_sar / sf_df$E[test_idx]
    dt_sar <- proc.time()[["elapsed"]] - t0

    sar_list[[length(sar_list) + 1L]] <- build_pred_tibble(
      id = sf_df$id[test_idx], fold = f,
      y_obs = sf_df$y[test_idx], e_obs = sf_df$E[test_idx],
      mu_hat = mu_sar, rr_hat = rr_sar,
      runtime_sec = dt_sar, peak_ram_mb = get_rss_mb()
    )

    # --- T1-SEM (Exact Gaussian BLUP in Random CV; proper variance in Spatial CV) ---
    t0 <- proc.time()[["elapsed"]]
    fit_sem <- spatialreg::errorsarlm(
      z ~ ., data = tr_sp, listw = lw_tr, method = "Matrix", zero.policy = TRUE
    )
    beta_sem <- fit_sem$coefficients
    lam_sem <- unname(fit_sem$lambda)
    sig2_sem <- fit_sem$s2
    xb_sem_all <- as.numeric(x_all_mm %*% beta_sem)
    a_sem <- i_n - lam_sem * w_r

    if (regime == "random") {
      blup_sem <- compute_gaussian_blup(
        a_sem, mu_all = xb_sem_all, z_obs_all = z_all,
        train_idx = train_idx, test_idx = test_idx,
        s2 = sig2_sem, seed_val = BENCHMARK_SEED + f
      )
      z_pred_sem <- blup_sem$z_pred
      v_pred_sem <- blup_sem$var_pred
    } else {
      z_pred_sem <- xb_sem_all[test_idx]
      v_pred_sem <- sig2_sem * estimate_inv_aat_diag(a_sem, seed_val = BENCHMARK_SEED + f)[test_idx]
    }
    mu_sem <- pmax((sf_df$E[test_idx] + 0.5) * exp(z_pred_sem + 0.5 * v_pred_sem) - 0.5, 1e-8)
    rr_sem <- mu_sem / sf_df$E[test_idx]
    dt_sem <- proc.time()[["elapsed"]] - t0

    sem_list[[length(sem_list) + 1L]] <- build_pred_tibble(
      id = sf_df$id[test_idx], fold = f,
      y_obs = sf_df$y[test_idx], e_obs = sf_df$E[test_idx],
      mu_hat = mu_sem, rr_hat = rr_sem,
      runtime_sec = dt_sem, peak_ram_mb = get_rss_mb()
    )
  }

  save_predictions(dplyr::bind_rows(glm_list), bundle$dataset, regime, "t1_glm")
  save_predictions(dplyr::bind_rows(nb_list), bundle$dataset, regime, "t1_nb_glm")
  save_predictions(dplyr::bind_rows(sar_list), bundle$dataset, regime, "t1_sar")
  save_predictions(dplyr::bind_rows(sem_list), bundle$dataset, regime, "t1_sem")
}

args <- commandArgs(trailingOnly = TRUE)
dataset_name <- if (length(args) == 0L || startsWith(args[1L], "--")) "glasgow" else args[1L]
bundle <- readRDS(file.path(PROJECT_ROOT, "data", "processed", sprintf("%s_bundle.rds", dataset_name)))

run_eda_diagnostics(bundle)
run_t1_cv(bundle, "random")
run_t1_cv(bundle, "spatial")
cli::cli_alert_success("Tier 1 complete for {dataset_name}")
