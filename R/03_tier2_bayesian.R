# Script 03: Tier 2 — Bayesian Hierarchical Disease Mapping & Smooth GAMs
# Models:
#   - t2_bym2           : R-INLA BYM2 with PC priors (compact mode, warm-started CV)
#                         + full-data fit with DIC, WAIC, CPO, and inla.group.cv()
#   - t2_pspline_gam    : mgcv 2D thin-plate spline Poisson GAM (REML)
#   - t2_pspline_nb_gam : mgcv 2D thin-plate spline Negative Binomial GAM (REML)
#                         (isolates coordinate-spline extrapolation from Poisson overdispersion)
#   - t2_leroux         : CARBayes S.CARleroux MCMC (Glasgow N=271 only)
#
# CLI flags:
#   --only-gam   : run only t2_pspline_gam and t2_pspline_nb_gam (fast local CPU)
#   --skip-full  : skip full-data BYM2 + Leroux 2-chain diag (use existing .rds)

suppressPackageStartupMessages({
  library(sf)
  library(spdep)
  library(mgcv)
  library(parallel)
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

extract_inla_post_pred <- function(fit, y_test, e_test, test_idx, n_samp = 300L, seed_val = BENCHMARK_SEED) {
  set.seed(seed_val)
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
  rr_mat <- exp(lp_mat)
  mu_mat <- rr_mat * e_test
  set.seed(seed_val + 11L)
  y_pred_mat <- matrix(
    stats::rpois(length(mu_mat), lambda = pmax(mu_mat, 1e-8)),
    nrow = nrow(mu_mat),
    ncol = ncol(mu_mat)
  )
  ps <- compute_count_proper_scores_draws(
    y_obs = y_test, e_obs = e_test,
    mu_draws = mu_mat, y_pred_mat = y_pred_mat,
    theta_nb = NULL, seed_val = seed_val
  )
  out <- list(
    mu_hat = rowMeans(mu_mat),
    rr_hat = rowMeans(rr_mat),
    lo95 = apply(y_pred_mat, 1L, stats::quantile, probs = 0.025, names = FALSE),
    hi95 = apply(y_pred_mat, 1L, stats::quantile, probs = 0.975, names = FALSE),
    exceed_125 = rowMeans(rr_mat > 1.25),
    pred_loglik = ps$pred_loglik,
    pred_rps = ps$pred_rps,
    pit_u = ps$pit_u,
    exceed_obs_125 = ps$exceed_obs_125
  )
  rm(lp_mat, rr_mat, mu_mat, y_pred_mat)
  out
}

run_bym2_full <- function(bundle) {
  suppressPackageStartupMessages(library(INLA))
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

  gcv_m3 <- INLA::inla.group.cv(fit, num.level.sets = 3L)
  gcv_m5 <- INLA::inla.group.cv(fit, num.level.sets = 5L)
  gcv_m10 <- INLA::inla.group.cv(fit, num.level.sets = 10L)

  n_samp_full <- if (nrow(sf_df) > 1000L) 300L else 500L
  pp <- extract_inla_post_pred(fit, sf_df$y, sf_df$E, all_idx, n_samp = n_samp_full)

  out_obj <- list(
    dataset = bundle$dataset,
    dic = fit$dic$dic,
    waic = fit$waic$waic,
    cpo_ls = -mean(log(pmax(fit$cpo$cpo, 1e-12)), na.rm = TRUE),
    cpo_pit = fit$cpo$pit,
    lgocv_ls_m3 = -mean(log(pmax(gcv_m3$cv, 1e-12)), na.rm = TRUE),
    lgocv_ls_m5 = -mean(log(pmax(gcv_m5$cv, 1e-12)), na.rm = TRUE),
    lgocv_ls_m10 = -mean(log(pmax(gcv_m10$cv, 1e-12)), na.rm = TRUE),
    groups_m3 = gcv_m3$groups,
    groups_m5 = gcv_m5$groups,
    groups_m10 = gcv_m10$groups,
    hyperpar = fit$summary.hyperpar,
    fixed = fit$summary.fixed,
    theta_mode = fit$mode$theta,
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
    "BYM2 full ({round(dt, 1)}s): DIC={round(out_obj$dic, 1)}, WAIC={round(out_obj$waic, 1)}"
  )
  invisible(out_obj)
}

run_t2_gams_cv <- function(bundle, regime) {
  cli::cli_h2("Tier 2 Smooth GAMs — Poisson & Negative Binomial ({regime}): {bundle$dataset}")
  sf_df <- bundle$sf
  folds <- bundle$folds[[regime]]
  fold_ids <- sort(unique(folds))
  n <- nrow(sf_df)
  k_sp <- if (n <= 400L) 25L else 60L

  gam_pois_list <- list()
  gam_nb_list <- list()

  for (f in fold_ids) {
    train_idx <- which(folds != f)
    test_idx <- which(folds == f)
    x_df <- build_cov_df(bundle, train_idx)
    cov_terms <- paste(names(x_df), collapse = " + ")
    coord_sc <- scale_train_test(sf::st_drop_geometry(sf_df), c("easting", "northing"), train_idx)$x_scaled
    gam_df <- dplyr::bind_cols(x_df, coord_sc)
    gam_df$y <- sf_df$y
    gam_df$log_e <- log(sf_df$E)
    fml_gam <- stats::as.formula(paste0(
      "y ~ ", cov_terms, " + s(easting, northing, k = ", k_sp, ") + offset(log_e)"
    ))

    # --- 1. Pure Poisson 2D P-Spline GAM ---
    t0 <- proc.time()[["elapsed"]]
    fit_gam <- mgcv::gam(
      fml_gam, data = gam_df[train_idx, , drop = FALSE],
      family = stats::poisson(), method = "REML"
    )
    lp_mat <- stats::predict(fit_gam, newdata = gam_df[test_idx, , drop = FALSE], type = "lpmatrix")
    set.seed(BENCHMARK_SEED + f)
    coef_draws <- MASS::mvrnorm(n = 400L, mu = stats::coef(fit_gam), Sigma = stats::vcov(fit_gam))
    rr_draws <- exp(lp_mat %*% t(coef_draws))
    mu_draws <- rr_draws * sf_df$E[test_idx]
    y_draws <- matrix(
      stats::rpois(length(mu_draws), lambda = pmax(mu_draws, 1e-8)),
      nrow = nrow(mu_draws), ncol = ncol(mu_draws)
    )
    ps_p <- compute_count_proper_scores_draws(
      y_obs = sf_df$y[test_idx], e_obs = sf_df$E[test_idx],
      mu_draws = mu_draws, y_pred_mat = y_draws,
      theta_nb = NULL, seed_val = BENCHMARK_SEED + f
    )
    dt_p <- proc.time()[["elapsed"]] - t0

    gam_pois_list[[length(gam_pois_list) + 1L]] <- build_pred_tibble(
      id = sf_df$id[test_idx], fold = f,
      y_obs = sf_df$y[test_idx], e_obs = sf_df$E[test_idx],
      mu_hat = rowMeans(mu_draws), rr_hat = rowMeans(rr_draws),
      lo95 = apply(y_draws, 1L, stats::quantile, probs = 0.025, names = FALSE),
      hi95 = apply(y_draws, 1L, stats::quantile, probs = 0.975, names = FALSE),
      exceed_125 = rowMeans(rr_draws > 1.25),
      runtime_sec = dt_p, peak_ram_mb = get_rss_mb(),
      pred_loglik = ps_p$pred_loglik, pred_rps = ps_p$pred_rps,
      pit_u = ps_p$pit_u, exceed_obs_125 = ps_p$exceed_obs_125
    )

    # --- 2. Overdispersed Negative Binomial 2D P-Spline GAM ---
    t0 <- proc.time()[["elapsed"]]
    fit_nb_gam <- mgcv::gam(
      fml_gam, data = gam_df[train_idx, , drop = FALSE],
      family = mgcv::nb(), method = "REML"
    )
    theta_hat <- fit_nb_gam$family$getTheta(TRUE)
    lp_nb <- stats::predict(fit_nb_gam, newdata = gam_df[test_idx, , drop = FALSE], type = "lpmatrix")
    set.seed(BENCHMARK_SEED + f)
    coef_nb <- MASS::mvrnorm(n = 400L, mu = stats::coef(fit_nb_gam), Sigma = stats::vcov(fit_nb_gam))
    rr_nb <- exp(lp_nb %*% t(coef_nb))
    mu_nb <- rr_nb * sf_df$E[test_idx]
    y_nb <- matrix(
      stats::rnbinom(length(mu_nb), mu = pmax(mu_nb, 1e-8), size = theta_hat),
      nrow = nrow(mu_nb), ncol = ncol(mu_nb)
    )
    ps_nb <- compute_count_proper_scores_draws(
      y_obs = sf_df$y[test_idx], e_obs = sf_df$E[test_idx],
      mu_draws = mu_nb, y_pred_mat = y_nb,
      theta_nb = theta_hat, seed_val = BENCHMARK_SEED + f
    )
    dt_nb <- proc.time()[["elapsed"]] - t0

    gam_nb_list[[length(gam_nb_list) + 1L]] <- build_pred_tibble(
      id = sf_df$id[test_idx], fold = f,
      y_obs = sf_df$y[test_idx], e_obs = sf_df$E[test_idx],
      mu_hat = rowMeans(mu_nb), rr_hat = rowMeans(rr_nb),
      lo95 = apply(y_nb, 1L, stats::quantile, probs = 0.025, names = FALSE),
      hi95 = apply(y_nb, 1L, stats::quantile, probs = 0.975, names = FALSE),
      exceed_125 = rowMeans(rr_nb > 1.25),
      runtime_sec = dt_nb, peak_ram_mb = get_rss_mb(),
      pred_loglik = ps_nb$pred_loglik, pred_rps = ps_nb$pred_rps,
      pit_u = ps_nb$pit_u, exceed_obs_125 = ps_nb$exceed_obs_125
    )
    cli::cli_inform("  [{regime}] Fold {f}/{length(fold_ids)}: Pois-GAM {round(dt_p,1)}s | NB-GAM {round(dt_nb,1)}s (theta={round(theta_hat,2)})")
  }

  save_predictions(dplyr::bind_rows(gam_pois_list), bundle$dataset, regime, "t2_pspline_gam")
  save_predictions(dplyr::bind_rows(gam_nb_list), bundle$dataset, regime, "t2_pspline_nb_gam")
}

run_t2_bym2_leroux_cv <- function(bundle, regime, run_leroux = TRUE) {
  suppressPackageStartupMessages(library(INLA))
  cli::cli_h2("Tier 2 BYM2 & Leroux CV ({regime}): {bundle$dataset}")
  sf_df <- bundle$sf
  folds <- bundle$folds[[regime]]
  fold_ids <- sort(unique(folds))
  n <- nrow(sf_df)

  do_leroux <- run_leroux && (n <= 1200L) && requireNamespace("CARBayes", quietly = TRUE)
  if (run_leroux && n > 1200L) {
    cli::cli_warn("Skipping CARBayes S.CARleroux on N = {n} (dense MCMC guardrail).")
  }
  w_bin <- if (do_leroux) as.matrix(bundle$adj_queen) else NULL

  fit_one_bym2_fold <- function(f, theta_init = NULL, int_strat = "eb", n_thr = "1:1") {
    train_idx <- which(folds != f)
    test_idx <- which(folds == f)
    x_df <- build_cov_df(bundle, train_idx)
    cov_terms <- paste(names(x_df), collapse = " + ")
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
    t0 <- proc.time()[["elapsed"]]
    fit_inla <- fit_inla_cv_fast(
      fml = fml, dat = dat, theta_init = theta_init,
      need_config = TRUE, non_planar = FALSE,
      int_strategy = int_strat, strategy = "adaptive", n_threads = n_thr
    )
    n_samp_cv <- if (n > 1000L) 300L else 500L
    pp <- extract_inla_post_pred(fit_inla, sf_df$y[test_idx], sf_df$E[test_idx], test_idx,
                                 n_samp = n_samp_cv, seed_val = BENCHMARK_SEED + f)
    dt <- proc.time()[["elapsed"]] - t0
    th_mode <- fit_inla$mode$theta
    rm(fit_inla)
    gc(verbose = FALSE)
    list(
      pred = build_pred_tibble(
        id = sf_df$id[test_idx], fold = f,
        y_obs = sf_df$y[test_idx], e_obs = sf_df$E[test_idx],
        mu_hat = pp$mu_hat, rr_hat = pp$rr_hat,
        lo95 = pp$lo95, hi95 = pp$hi95, exceed_125 = pp$exceed_125,
        runtime_sec = dt, peak_ram_mb = get_rss_mb(),
        pred_loglik = pp$pred_loglik, pred_rps = pp$pred_rps,
        pit_u = pp$pit_u, exceed_obs_125 = pp$exceed_obs_125
      ),
      theta_mode = th_mode,
      runtime_sec = dt
    )
  }

  # Fit fold 1 first to capture warm-start theta (and log auto-vs-eb parity once on England spatial).
  int_strat_cv <- if (n > 1000L) "eb" else "auto"
  f1_res <- fit_one_bym2_fold(fold_ids[1L], theta_init = NULL, int_strat = int_strat_cv,
                              n_thr = if (n > 1000L) "2:1" else paste0(MAX_THREADS, ":1"))
  theta_warm <- f1_res$theta_mode
  cli::cli_inform("  [{regime}] BYM2 Fold 1/{length(fold_ids)} done in {round(f1_res$runtime_sec, 1)}s")

  if (bundle$dataset == "england" && regime == "spatial") {
    f1_auto <- fit_one_bym2_fold(fold_ids[1L], theta_init = theta_warm, int_strat = "auto", n_thr = "2:1")
    p_eb <- f1_res$pred
    p_au <- f1_auto$pred
    dev_fn <- function(y, mu) {
      ms <- pmax(mu, 1e-8)
      2 * mean(ifelse(y > 0, y * log(y / ms) - (y - ms), -(y - ms)))
    }
    parity <- tibble::tibble(
      dataset = "england", regime = "spatial", fold = fold_ids[1L],
      dev_eb = dev_fn(p_eb$y_obs, p_eb$mu_hat),
      dev_auto = dev_fn(p_au$y_obs, p_au$mu_hat),
      abs_delta_dev = abs(dev_fn(p_eb$y_obs, p_eb$mu_hat) - dev_fn(p_au$y_obs, p_au$mu_hat)),
      rr_cor = stats::cor(p_eb$rr_hat, p_au$rr_hat),
      sec_eb = f1_res$runtime_sec,
      sec_auto = f1_auto$runtime_sec
    )
    saveRDS(parity, file.path(PROJECT_ROOT, "outputs", "metrics", "inla_eb_parity.rds"))
    cli::cli_inform("  INLA EB-vs-Auto Fold 1 parity: |Delta dev|={round(parity$abs_delta_dev, 5)}, r_RR={round(parity$rr_cor, 5)}")
  }

  n_workers <- if (n > 1000L && .Platform$OS.type == "unix") {
    min(length(fold_ids) - 1L, max(1L, min(4L, parallel::detectCores(logical = FALSE))))
  } else {
    1L
  }
  if (n_workers > 1L) {
    cli::cli_inform("  Running remaining {length(fold_ids) - 1L} BYM2 folds across {n_workers} workers (1:1 thread each)...")
    rest_res <- parallel::mclapply(
      fold_ids[-1L],
      \(f) fit_one_bym2_fold(f, theta_init = theta_warm, int_strat = int_strat_cv, n_thr = "1:1"),
      mc.cores = n_workers,
      mc.preschedule = FALSE
    )
  } else {
    rest_res <- lapply(fold_ids[-1L], \(f) {
      r <- fit_one_bym2_fold(f, theta_init = theta_warm, int_strat = int_strat_cv,
                             n_thr = if (n > 1000L) "2:1" else paste0(MAX_THREADS, ":1"))
      cli::cli_inform("  [{regime}] BYM2 Fold {f}/{length(fold_ids)} done in {round(r$runtime_sec, 1)}s")
      r
    })
  }
  bym2_tbl <- dplyr::bind_rows(c(list(f1_res$pred), purrr::map(rest_res, "pred")))
  save_predictions(bym2_tbl, bundle$dataset, regime, "t2_bym2")

  if (do_leroux) {
    suppressPackageStartupMessages(library(CARBayes))
    leroux_list <- list()
    for (f in fold_ids) {
      train_idx <- which(folds != f)
      test_idx <- which(folds == f)
      x_df <- build_cov_df(bundle, train_idx)
      cov_terms <- paste(names(x_df), collapse = " + ")
      t0 <- proc.time()[["elapsed"]]
      cb_df <- x_df
      cb_df$y <- sf_df$y
      cb_df$y[test_idx] <- NA_real_
      cb_df$log_e <- log(sf_df$E)
      fml_cb <- stats::as.formula(paste0("y ~ ", cov_terms, " + offset(log_e)"))
      set.seed(BENCHMARK_SEED + f)
      fit_cb <- CARBayes::S.CARleroux(
        formula = fml_cb, data = cb_df, family = "poisson", W = w_bin,
        burnin = 20000L, n.sample = 120000L, thin = 10L, verbose = FALSE
      )
      # Transpose to n_test x S matrix for compute_count_proper_scores_draws
      mu_mat <- t(fit_cb$samples$fitted[, test_idx, drop = FALSE])
      rr_mat <- sweep(mu_mat, 1L, sf_df$E[test_idx], "/")
      set.seed(BENCHMARK_SEED + f)
      y_mat <- matrix(stats::rpois(length(mu_mat), lambda = pmax(mu_mat, 1e-8)),
                      nrow = nrow(mu_mat), ncol = ncol(mu_mat))
      ps_cb <- compute_count_proper_scores_draws(
        y_obs = sf_df$y[test_idx], e_obs = sf_df$E[test_idx],
        mu_draws = mu_mat, y_pred_mat = y_mat,
        theta_nb = NULL, seed_val = BENCHMARK_SEED + f
      )
      dt_cb <- proc.time()[["elapsed"]] - t0

      leroux_list[[length(leroux_list) + 1L]] <- build_pred_tibble(
        id = sf_df$id[test_idx], fold = f,
        y_obs = sf_df$y[test_idx], e_obs = sf_df$E[test_idx],
        mu_hat = rowMeans(mu_mat), rr_hat = rowMeans(rr_mat),
        lo95 = apply(y_mat, 1L, stats::quantile, probs = 0.025, names = FALSE),
        hi95 = apply(y_mat, 1L, stats::quantile, probs = 0.975, names = FALSE),
        exceed_125 = rowMeans(rr_mat > 1.25),
        runtime_sec = dt_cb, peak_ram_mb = get_rss_mb(),
        pred_loglik = ps_cb$pred_loglik, pred_rps = ps_cb$pred_rps,
        pit_u = ps_cb$pit_u, exceed_obs_125 = ps_cb$exceed_obs_125
      )
    }
    save_predictions(dplyr::bind_rows(leroux_list), bundle$dataset, regime, "t2_leroux")
  }
}

run_leroux_diag <- function(bundle) {
  if (nrow(bundle$sf) > 1200L || !requireNamespace("CARBayes", quietly = TRUE)) {
    return(invisible(NULL))
  }
  suppressPackageStartupMessages(library(CARBayes))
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
  saveRDS(
    list(
      dic = c1$modelfit[["DIC"]],
      waic = c1$modelfit[["WAIC"]],
      gelman_psrf = gelman,
      ess_beta = ess,
      rho_mean = mean(c1$samples$rho),
      rho_ci = stats::quantile(c1$samples$rho, c(0.025, 0.975))
    ),
    file.path(PROJECT_ROOT, "outputs", "metrics", sprintf("%s_leroux_diag.rds", bundle$dataset))
  )
  cli::cli_inform("Leroux max R-hat: {round(max(gelman[, 1L]), 4)} | min ESS: {round(min(ess), 1)}")
}

args <- commandArgs(trailingOnly = TRUE)
dataset_name <- if (length(args) == 0L || startsWith(args[1L], "--")) "glasgow" else args[1L]
only_gam <- "--only-gam" %in% args
skip_full <- "--skip-full" %in% args
bundle <- readRDS(file.path(PROJECT_ROOT, "data", "processed", sprintf("%s_bundle.rds", dataset_name)))

if (!only_gam) {
  if (!skip_full) {
    run_bym2_full(bundle)
    run_leroux_diag(bundle)
  }
  run_t2_bym2_leroux_cv(bundle, "random", run_leroux = TRUE)
  run_t2_bym2_leroux_cv(bundle, "spatial", run_leroux = TRUE)
}
run_t2_gams_cv(bundle, "random")
run_t2_gams_cv(bundle, "spatial")
cli::cli_alert_success("Tier 2 complete for {dataset_name}")
