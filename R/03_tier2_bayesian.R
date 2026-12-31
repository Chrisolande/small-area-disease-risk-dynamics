# Script 03: Tier 2 — Bayesian Hierarchical Disease Mapping & Smooth GAM
# Models:
#   - t2_bym2        : R-INLA BYM2 with PC priors (compact mode, transductive CV)
#                      + full-data fit with DIC, WAIC, CPO, and inla.group.cv()
#   - t2_pspline_gam : mgcv 2D thin-plate spline Poisson GAM (REML)
#   - t2_leroux      : CARBayes S.CARleroux MCMC (Glasgow N=271 & London subset only;
#                      auto-skipped on full England MSOA N=6,791 per AGENTS.md)

suppressPackageStartupMessages({
  library(sf)
  library(spdep)
  library(INLA)
  library(CARBayes)
  library(mgcv)
  library(MASS)
  library(dplyr)
  library(purrr)
  library(cli)
})

source("R/00_helpers.R")
init_benchmark_env()

build_cov_df <- function(bundle, train_idx) {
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

extract_inla_post_pred <- function(fit, e_test, test_idx, n_samp = 300L) {
  set.seed(BENCHMARK_SEED)
  # Use single-threaded sampling at large N to avoid forking multi-GB copies of fit.
  n_thr <- if (length(e_test) > 1000L || max(test_idx) > 1000L) "1:1" else "2:1"
  samps <- INLA::inla.posterior.sample(
    n_samp, fit,
    selection = list(Predictor = test_idx),
    num.threads = n_thr
  )
  lp_mat <- vapply(
    samps,
    \(s) as.numeric(s$latent[, 1L]),
    FUN.VALUE = numeric(length(test_idx))
  )
  rm(samps)
  # INLA linear predictor with E = e_vec is on log(theta_i) scale.
  rr_mat <- exp(lp_mat)
  mu_mat <- rr_mat * e_test
  # Posterior predictive Poisson draws for genuine count coverage.
  y_pred_mat <- matrix(
    stats::rpois(length(mu_mat), lambda = pmax(mu_mat, 1e-8)),
    nrow = nrow(mu_mat),
    ncol = ncol(mu_mat)
  )
  out <- list(
    mu_hat = rowMeans(mu_mat),
    rr_hat = rowMeans(rr_mat),
    lo95 = apply(y_pred_mat, 1L, stats::quantile, probs = 0.025, names = FALSE),
    hi95 = apply(y_pred_mat, 1L, stats::quantile, probs = 0.975, names = FALSE),
    exceed_125 = rowMeans(rr_mat > 1.25)
  )
  rm(lp_mat, rr_mat, mu_mat, y_pred_mat)
  out
}

run_bym2_full <- function(bundle) {
  cli::cli_h2("Tier 2 Full-Data BYM2 + LGOCV: {bundle$dataset}")
  sf_df <- bundle$sf
  all_idx <- seq_len(nrow(sf_df))
  x_df <- build_cov_df(bundle, all_idx)

  dat <- x_df
  dat$y <- sf_df$y
  dat$E <- sf_df$E
  dat$area_idx <- sf_df$area_idx

  cov_terms <- paste(names(x_df), collapse = " + ")
  fml <- stats::as.formula(paste0(
    "y ~ ", cov_terms,
    " + f(area_idx, model = 'bym2', graph = '", bundle$inla_graph_path,
    "', scale.model = TRUE, constr = TRUE, ",
    "hyper = list(prec = list(prior = 'pc.prec', param = c(1, 0.01)), ",
    "phi = list(prior = 'pc', param = c(0.5, 0.5))))"
  ))

  t0 <- proc.time()[["elapsed"]]
  fit <- INLA::inla(
    fml,
    family = "poisson",
    E = E,
    data = dat,
    inla.mode = "compact",
    num.threads = if (nrow(sf_df) > 1000L) "2:1" else paste0(MAX_THREADS, ":1"),
    control.fixed = list(prec = 0.001, prec.intercept = 0.001),
    control.compute = list(dic = TRUE, waic = TRUE, cpo = TRUE, config = TRUE),
    control.predictor = list(compute = TRUE, link = 1)
  )
  dt <- proc.time()[["elapsed"]] - t0
  cli::cli_inform("  Full BYM2 fit finished in {round(dt, 1)}s (RSS={round(get_rss_mb(), 0)} MB); running LGOCV...")

  # Automatic LGOCV with shared reference group sets (Adin et al. 2024)
  t_g <- proc.time()[["elapsed"]]
  gcv_m3 <- INLA::inla.group.cv(fit, num.level.sets = 3L)
  cli::cli_inform("  LGOCV m=3 done ({round(proc.time()[['elapsed']] - t_g, 1)}s)")
  t_g <- proc.time()[["elapsed"]]
  gcv_m5 <- INLA::inla.group.cv(fit, num.level.sets = 5L)
  cli::cli_inform("  LGOCV m=5 done ({round(proc.time()[['elapsed']] - t_g, 1)}s)")
  t_g <- proc.time()[["elapsed"]]
  gcv_m10 <- INLA::inla.group.cv(fit, num.level.sets = 10L)
  cli::cli_inform("  LGOCV m=10 done ({round(proc.time()[['elapsed']] - t_g, 1)}s); sampling posterior...")

  n_samp_full <- if (nrow(sf_df) > 1000L) 300L else 500L
  pp <- extract_inla_post_pred(fit, sf_df$E, all_idx, n_samp = n_samp_full)
  cli::cli_inform("  Posterior sampling done (RSS={round(get_rss_mb(), 0)} MB)")

  out_obj <- list(
    dataset = bundle$dataset,
    dic = fit$dic$dic,
    waic = fit$waic$waic,
    cpo_ls = -mean(log(pmax(fit$cpo$cpo, 1e-12)), na.rm = TRUE),
    lgocv_ls_m3 = -mean(log(pmax(gcv_m3$cv, 1e-12)), na.rm = TRUE),
    lgocv_ls_m5 = -mean(log(pmax(gcv_m5$cv, 1e-12)), na.rm = TRUE),
    lgocv_ls_m10 = -mean(log(pmax(gcv_m10$cv, 1e-12)), na.rm = TRUE),
    groups_m3 = gcv_m3$groups,
    groups_m5 = gcv_m5$groups,
    groups_m10 = gcv_m10$groups,
    hyperpar = fit$summary.hyperpar,
    fixed = fit$summary.fixed,
    rr_mean = pp$rr_hat,
    mu_mean = pp$mu_hat,
    exceed_125 = pp$exceed_125,
    runtime_sec = dt
  )

  out_dir <- file.path(PROJECT_ROOT, "outputs", "metrics")
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  saveRDS(out_obj, file.path(out_dir, sprintf("%s_bym2_full.rds", bundle$dataset)))
  rm(fit, gcv_m3, gcv_m5, gcv_m10)
  gc(verbose = FALSE)
  cli::cli_inform(
    "BYM2 full ({round(dt, 2)}s): DIC={round(out_obj$dic, 1)}, WAIC={round(out_obj$waic, 1)}, LGOCV LS(m=3/5/10)={round(out_obj$lgocv_ls_m3, 3)}/{round(out_obj$lgocv_ls_m5, 3)}/{round(out_obj$lgocv_ls_m10, 3)}"
  )
  invisible(out_obj)
}

run_t2_cv <- function(bundle, regime, run_leroux = TRUE) {
  cli::cli_h2("Tier 2 CV ({regime}): {bundle$dataset}")
  sf_df <- bundle$sf
  folds <- bundle$folds[[regime]]
  fold_ids <- sort(unique(folds))
  n <- nrow(sf_df)

  bym2_list <- list()
  gam_list <- list()
  leroux_list <- list()

  do_leroux <- run_leroux && (n <= 1200L)
  if (run_leroux && !do_leroux) {
    cli::cli_warn("Skipping CARBayes S.CARleroux on N = {n} (dense MCMC guardrail in AGENTS.md).")
  }
  w_bin <- if (do_leroux) as.matrix(bundle$adj_queen) else NULL

  for (f in fold_ids) {
    train_idx <- which(folds != f)
    test_idx <- which(folds == f)
    cli::cli_inform("  [{regime}] Fold {f}/{length(fold_ids)} (train={length(train_idx)}, test={length(test_idx)}, RSS={round(get_rss_mb(), 0)} MB)")
    x_df <- build_cov_df(bundle, train_idx)
    cov_terms <- paste(names(x_df), collapse = " + ")

    # --- T2-BYM2 (R-INLA, transductive Y_test = NA) ---
    t0 <- proc.time()[["elapsed"]]
    dat <- x_df
    dat$y <- sf_df$y
    dat$y[test_idx] <- NA_real_
    dat$E <- sf_df$E
    dat$area_idx <- sf_df$area_idx

    fml <- stats::as.formula(paste0(
      "y ~ ", cov_terms,
      " + f(area_idx, model = 'bym2', graph = '", bundle$inla_graph_path,
      "', scale.model = TRUE, constr = TRUE, ",
      "hyper = list(prec = list(prior = 'pc.prec', param = c(1, 0.01)), ",
      "phi = list(prior = 'pc', param = c(0.5, 0.5))))"
    ))
    fit_inla <- INLA::inla(
      fml,
      family = "poisson",
      E = E,
      data = dat,
      inla.mode = "compact",
      num.threads = if (n > 1000L) "2:1" else paste0(MAX_THREADS, ":1"),
      control.fixed = list(prec = 0.001, prec.intercept = 0.001),
      control.compute = list(config = TRUE),
      control.predictor = list(compute = TRUE, link = 1)
    )
    n_samp_cv <- if (n > 1000L) 300L else 500L
    pp <- extract_inla_post_pred(fit_inla, sf_df$E[test_idx], test_idx, n_samp = n_samp_cv)
    dt_inla <- proc.time()[["elapsed"]] - t0
    rm(fit_inla)
    gc(verbose = FALSE)
    cli::cli_inform("    BYM2 done in {round(dt_inla, 1)}s (RSS={round(get_rss_mb(), 0)} MB)")

    bym2_list[[length(bym2_list) + 1L]] <- build_pred_tibble(
      id = sf_df$id[test_idx], fold = f,
      y_obs = sf_df$y[test_idx], e_obs = sf_df$E[test_idx],
      mu_hat = pp$mu_hat, rr_hat = pp$rr_hat,
      lo95 = pp$lo95, hi95 = pp$hi95, exceed_125 = pp$exceed_125,
      runtime_sec = dt_inla, peak_ram_mb = get_rss_mb()
    )

    # --- T2-PSpline-GAM (mgcv 2D thin-plate spline, REML) ---
    t0 <- proc.time()[["elapsed"]]
    coord_sc <- scale_train_test(sf::st_drop_geometry(sf_df), c("easting", "northing"), train_idx)$x_scaled
    gam_df <- dplyr::bind_cols(x_df, coord_sc)
    gam_df$y <- sf_df$y
    gam_df$log_e <- log(sf_df$E)
    k_sp <- if (n <= 400L) 25L else 60L
    fml_gam <- stats::as.formula(paste0(
      "y ~ ", cov_terms, " + s(easting, northing, k = ", k_sp, ") + offset(log_e)"
    ))
    fit_gam <- mgcv::gam(
      fml_gam, data = gam_df[train_idx, , drop = FALSE],
      family = stats::poisson(), method = "REML"
    )
    lp_mat <- stats::predict(fit_gam, newdata = gam_df[test_idx, , drop = FALSE], type = "lpmatrix")
    set.seed(BENCHMARK_SEED)
    coef_draws <- MASS::mvrnorm(n = 500L, mu = stats::coef(fit_gam), Sigma = stats::vcov(fit_gam))
    eta_draws <- lp_mat %*% t(coef_draws)
    rr_draws <- exp(eta_draws)
    mu_draws <- rr_draws * sf_df$E[test_idx]
    y_draws <- matrix(
      stats::rpois(length(mu_draws), lambda = pmax(mu_draws, 1e-8)),
      nrow = nrow(mu_draws), ncol = ncol(mu_draws)
    )
    dt_gam <- proc.time()[["elapsed"]] - t0

    gam_list[[length(gam_list) + 1L]] <- build_pred_tibble(
      id = sf_df$id[test_idx], fold = f,
      y_obs = sf_df$y[test_idx], e_obs = sf_df$E[test_idx],
      mu_hat = rowMeans(mu_draws), rr_hat = rowMeans(rr_draws),
      lo95 = apply(y_draws, 1L, stats::quantile, probs = 0.025, names = FALSE),
      hi95 = apply(y_draws, 1L, stats::quantile, probs = 0.975, names = FALSE),
      exceed_125 = rowMeans(rr_draws > 1.25),
      runtime_sec = dt_gam, peak_ram_mb = get_rss_mb()
    )

    # --- T2-Leroux (CARBayes MCMC, Glasgow / subset only) ---
    if (do_leroux) {
      t0 <- proc.time()[["elapsed"]]
      cb_df <- x_df
      cb_df$y <- sf_df$y
      cb_df$y[test_idx] <- NA_real_
      cb_df$log_e <- log(sf_df$E)
      fml_cb <- stats::as.formula(paste0("y ~ ", cov_terms, " + offset(log_e)"))
      set.seed(BENCHMARK_SEED + f)
      fit_cb <- CARBayes::S.CARleroux(
        formula = fml_cb,
        data = cb_df,
        family = "poisson",
        W = w_bin,
        burnin = 20000L,
        n.sample = 120000L,
        thin = 10L,
        verbose = FALSE
      )
      # fit_cb$samples$fitted holds posterior mu_i = E_i * theta_i on all rows (or Y_miss for NA).
      fitted_samps <- fit_cb$samples$fitted[, test_idx, drop = FALSE]
      rr_samps <- sweep(fitted_samps, 2L, sf_df$E[test_idx], "/")
      y_samps <- matrix(
        stats::rpois(length(fitted_samps), lambda = pmax(fitted_samps, 1e-8)),
        nrow = nrow(fitted_samps), ncol = ncol(fitted_samps)
      )
      dt_cb <- proc.time()[["elapsed"]] - t0

      leroux_list[[length(leroux_list) + 1L]] <- build_pred_tibble(
        id = sf_df$id[test_idx], fold = f,
        y_obs = sf_df$y[test_idx], e_obs = sf_df$E[test_idx],
        mu_hat = colMeans(fitted_samps), rr_hat = colMeans(rr_samps),
        lo95 = apply(y_samps, 2L, stats::quantile, probs = 0.025, names = FALSE),
        hi95 = apply(y_samps, 2L, stats::quantile, probs = 0.975, names = FALSE),
        exceed_125 = colMeans(rr_samps > 1.25),
        runtime_sec = dt_cb, peak_ram_mb = get_rss_mb()
      )
    }
  }

  save_predictions(dplyr::bind_rows(bym2_list), bundle$dataset, regime, "t2_bym2")
  save_predictions(dplyr::bind_rows(gam_list), bundle$dataset, regime, "t2_pspline_gam")
  if (do_leroux) {
    save_predictions(dplyr::bind_rows(leroux_list), bundle$dataset, regime, "t2_leroux")
  }
}

run_leroux_diag <- function(bundle) {
  if (nrow(bundle$sf) > 1200L) {
    return(invisible(NULL))
  }
  cli::cli_h2("Tier 2 CARBayes Convergence Diagnostics (2 chains): {bundle$dataset}")
  sf_df <- bundle$sf
  x_df <- build_cov_df(bundle, seq_len(nrow(sf_df)))
  cb_df <- x_df
  cb_df$y <- sf_df$y
  cb_df$log_e <- log(sf_df$E)
  fml_cb <- stats::as.formula(paste0("y ~ ", paste(names(x_df), collapse = " + "), " + offset(log_e)"))
  w_bin <- as.matrix(bundle$adj_queen)

  set.seed(BENCHMARK_SEED)
  c1 <- CARBayes::S.CARleroux(fml_cb, data = cb_df, family = "poisson", W = w_bin,
                              burnin = 20000L, n.sample = 120000L, thin = 10L, verbose = FALSE)
  set.seed(BENCHMARK_SEED + 100L)
  c2 <- CARBayes::S.CARleroux(fml_cb, data = cb_df, family = "poisson", W = w_bin,
                              burnin = 20000L, n.sample = 120000L, thin = 10L, verbose = FALSE)

  beta_list <- coda::mcmc.list(c1$samples$beta, c2$samples$beta)
  gelman <- coda::gelman.diag(beta_list, multivariate = FALSE)$psrf
  ess <- coda::effectiveSize(beta_list)
  out_dir <- file.path(PROJECT_ROOT, "outputs", "metrics")
  saveRDS(
    list(
      dic = c1$modelfit[["DIC"]],
      waic = c1$modelfit[["WAIC"]],
      gelman_psrf = gelman,
      ess_beta = ess,
      rho_mean = mean(c1$samples$rho),
      rho_ci = stats::quantile(c1$samples$rho, c(0.025, 0.975))
    ),
    file.path(out_dir, sprintf("%s_leroux_diag.rds", bundle$dataset))
  )
  cli::cli_inform(
    "Leroux max R-hat (beta): {round(max(gelman[, 1L]), 4)} | min ESS: {round(min(ess), 1)} | rho: {round(mean(c1$samples$rho), 3)}"
  )
}

args <- commandArgs(trailingOnly = TRUE)
dataset_name <- if (length(args) == 0L) "glasgow" else args[1L]
bundle <- readRDS(file.path(PROJECT_ROOT, "data", "processed", sprintf("%s_bundle.rds", dataset_name)))

run_bym2_full(bundle)
run_leroux_diag(bundle)
run_t2_cv(bundle, "random", run_leroux = TRUE)
run_t2_cv(bundle, "spatial", run_leroux = TRUE)
cli::cli_alert_success("Tier 2 complete for {dataset_name}")
