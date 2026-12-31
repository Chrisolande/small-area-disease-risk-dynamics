# Script 04b: Tier 3 Hybrid — Iterative XGB-BYM2 (MacBride et al., 2023)
# Uses 5-fold inner out-of-fold Poisson XGBoost offsets (zero in-sample leakage
# into INLA) + pure epistemic estimator variance across inner models (no Poisson
# noise double-counting), warm-started fast INLA, 4-core parallel folds on England,
# and strictly proper count scoring columns.
#
# Usage:
#   Rscript R/04b_xgb_bym2.R glasgow
#   Rscript R/04b_xgb_bym2.R england

suppressPackageStartupMessages({
  library(sf)
  library(spdep)
  library(xgboost)
  library(INLA)
  library(Matrix)
  library(parallel)
  library(dplyr)
  library(purrr)
  library(cli)
})

source("R/00_helpers.R")
init_benchmark_env()

build_xgb_bym2_matrix <- function(bundle, train_idx) {
  df_raw <- sf::st_drop_geometry(bundle$sf)
  sc <- scale_train_test(df_raw, bundle$cont_covs, train_idx)
  parts <- list(sc$x_scaled)
  if (length(bundle$cat_covs) > 0L) {
    for (cv in bundle$cat_covs) {
      fac <- df_raw[[cv]]
      tr_levels <- unique(as.character(fac[train_idx]))
      mode_lvl <- names(which.max(table(as.character(fac[train_idx]))))
      vals <- ifelse(as.character(fac) %in% tr_levels, as.character(fac), mode_lvl)
      parts[[length(parts) + 1L]] <- tibble::tibble(!!cv := factor(vals, levels = tr_levels))
    }
  }
  full_df <- dplyr::bind_cols(parts)
  stats::model.matrix(~ . - 1, data = full_df)
}

# Fit 5-fold inner OOF count:poisson XGBoost given current spatial field phi_cur.
# Returns strictly OOF training offsets, averaged test offsets, and pure epistemic
# variance across the inner ensemble models (never raw residual MSE against y).
fit_oof_xgb_offset <- function(
  x_mat, y_all, e_all, phi_cur, train_idx, test_idx, inner_folds,
  nthread = 1L, seed_val = BENCHMARK_SEED
) {
  u_in <- sort(unique(inner_folds))
  if (length(u_in) > 5L) {
    # Group 8 inner regions into 5 balanced spatial validation groups for speed & stability.
    set.seed(seed_val)
    grp_map <- stats::setNames(rep(seq_len(5L), length.out = length(u_in)), as.character(u_in))
    inner_grp <- as.integer(grp_map[as.character(inner_folds)])
  } else {
    inner_grp <- match(inner_folds, u_in)
  }
  k_in <- max(inner_grp)

  x_tr <- x_mat[train_idx, , drop = FALSE]
  y_tr <- y_all[train_idx]
  bm_tr <- log(pmax(e_all[train_idx], 1e-8)) + phi_cur[train_idx]
  x_te <- x_mat[test_idx, , drop = FALSE]
  d_te_zero <- xgboost::xgb.DMatrix(data = x_te)

  m_tr_oof <- numeric(length(train_idx))
  m_te_mat <- matrix(0, nrow = length(test_idx), ncol = k_in)

  params <- list(
    objective = "count:poisson",
    eval_metric = "poisson-nloglik",
    tree_method = "hist",
    nthread = nthread,
    max_depth = 3L,
    eta = 0.05,
    min_child_weight = 5,
    subsample = 0.8,
    colsample_bytree = 0.8,
    lambda = 2.0
  )

  for (k in seq_len(k_in)) {
    val_loc <- which(inner_grp == k)
    fit_loc <- which(inner_grp != k)
    d_fit <- xgboost::xgb.DMatrix(data = x_tr[fit_loc, , drop = FALSE], label = y_tr[fit_loc], base_margin = bm_tr[fit_loc])
    d_val <- xgboost::xgb.DMatrix(data = x_tr[val_loc, , drop = FALSE], label = y_tr[val_loc], base_margin = bm_tr[val_loc])

    set.seed(seed_val + k)
    mod <- xgboost::xgb.train(
      params = params, data = d_fit, nrounds = 300L,
      watchlist = list(val = d_val), early_stopping_rounds = 20L,
      verbose = 0L
    )
    # Predict pure log-RR tree contribution (base_margin = 0 on fresh DMatrix).
    d_val_zero <- xgboost::xgb.DMatrix(data = x_tr[val_loc, , drop = FALSE])
    m_tr_oof[val_loc] <- as.numeric(stats::predict(mod, d_val_zero, outputmargin = TRUE))
    m_te_mat[, k] <- as.numeric(stats::predict(mod, d_te_zero, outputmargin = TRUE))
  }

  m_te <- rowMeans(m_te_mat)
  # Pure epistemic variance across inner-CV tree ensembles (capped to prevent instability).
  ep_var <- apply(m_te_mat, 1L, stats::var)
  sigma2_m <- mean(ep_var[is.finite(ep_var)], na.rm = TRUE)
  if (!is.finite(sigma2_m)) sigma2_m <- 1e-4
  sigma2_m <- min(max(sigma2_m, 1e-4), 0.25)

  list(m_tr = m_tr_oof, m_te = m_te, sigma2_m = sigma2_m)
}

fit_predict_xgb_bym2_fold <- function(
  bundle, regime, f, max_iter = 3L, theta_init = NULL,
  n_thr_inla = "1:1", xgb_thr = 1L
) {
  sf_df <- bundle$sf
  folds <- bundle$folds[[regime]]
  n <- nrow(sf_df)
  train_idx <- which(folds != f)
  test_idx <- which(folds == f)
  y_all <- sf_df$y
  e_all <- sf_df$E

  inner_raw <- folds[train_idx]
  if (length(unique(inner_raw)) < 3L) {
    set.seed(BENCHMARK_SEED + f)
    inner_raw <- sample(rep(seq_len(5L), length.out = length(train_idx)))
  }

  x_mat <- build_xgb_bym2_matrix(bundle, train_idx)
  phi_cur <- rep(0, n)
  prev_eta <- rep(0, n)
  theta_cur <- theta_init
  last_fit <- NULL
  int_strat_fin <- if (n > 1000L) "eb" else "auto"

  t0 <- proc.time()[["elapsed"]]
  for (iter in seq_len(max_iter)) {
    xgb_res <- fit_oof_xgb_offset(
      x_mat = x_mat, y_all = y_all, e_all = e_all, phi_cur = phi_cur,
      train_idx = train_idx, test_idx = test_idx, inner_folds = inner_raw,
      nthread = xgb_thr, seed_val = BENCHMARK_SEED + f * 100L + iter
    )
    m_all <- numeric(n)
    m_all[train_idx] <- xgb_res$m_tr
    m_all[test_idx] <- xgb_res$m_te
    m_all <- pmin(pmax(m_all - mean(m_all[train_idx], na.rm = TRUE), -4.0), 4.0)
    sigma2_m <- xgb_res$sigma2_m

    is_last <- (iter == max_iter)
    inla_df <- tibble::tibble(
      y = y_all, E = e_all, m_off = m_all,
      area_idx = seq_len(n), berk_idx = seq_len(n)
    )
    inla_df$y[test_idx] <- NA_real_

    fml <- stats::as.formula(paste0(
      "y ~ 1 + offset(m_off)",
      " + f(berk_idx, model = 'iid', hyper = list(prec = list(initial = ",
      log(1 / sigma2_m), ", fixed = TRUE)))",
      " + f(area_idx, model = 'bym2', graph = '", bundle$inla_graph_path,
      "', scale.model = TRUE, constr = TRUE, ",
      "hyper = list(prec = list(prior = 'pc.prec', param = c(1, 0.01)), ",
      "phi = list(prior = 'pc', param = c(0.5, 0.5))))"
    ))

    fit_inla <- fit_inla_cv_fast(
      fml = fml, dat = inla_df, theta_init = theta_cur,
      need_config = is_last, non_planar = FALSE,
      int_strategy = if (is_last) int_strat_fin else "eb",
      strategy = if (is_last) "adaptive" else "gaussian",
      n_threads = n_thr_inla
    )
    last_fit <- fit_inla
    theta_cur <- fit_inla$mode$theta

    eta_now <- fit_inla$summary.linear.predictor$mean
    diff_eta <- mean(abs(eta_now - prev_eta), na.rm = TRUE)
    prev_eta <- eta_now
    b0_m <- fit_inla$summary.fixed$mean[1L]
    phi_cur <- b0_m + fit_inla$summary.random$area_idx$mean[seq_len(n)]

    if (iter >= 2L && diff_eta < 1e-3 && !is_last) {
      last_fit <- fit_inla_cv_fast(
        fml = fml, dat = inla_df, theta_init = theta_cur,
        need_config = TRUE, non_planar = FALSE,
        int_strategy = int_strat_fin, strategy = "adaptive",
        n_threads = n_thr_inla
      )
      theta_cur <- last_fit$mode$theta
      break
    }
    gc(verbose = FALSE)
  }

  set.seed(BENCHMARK_SEED + f)
  n_samp <- if (n > 1000L) 300L else 500L
  samps <- INLA::inla.posterior.sample(n_samp, last_fit, selection = list(Predictor = test_idx), num.threads = "1:1")
  lp_mat <- vapply(samps, \(s) as.numeric(s$latent[, 1L]), FUN.VALUE = numeric(length(test_idx)))
  rm(samps, last_fit)
  gc(verbose = FALSE)

  rr_mat <- exp(lp_mat)
  mu_mat <- rr_mat * e_all[test_idx]
  set.seed(BENCHMARK_SEED + f + 11L)
  y_pred_mat <- matrix(stats::rpois(length(mu_mat), lambda = pmax(mu_mat, 1e-8)),
                       nrow = nrow(mu_mat), ncol = ncol(mu_mat))
  ps <- compute_count_proper_scores_draws(
    y_obs = y_all[test_idx], e_obs = e_all[test_idx],
    mu_draws = mu_mat, y_pred_mat = y_pred_mat,
    theta_nb = NULL, seed_val = BENCHMARK_SEED + f
  )
  dt <- proc.time()[["elapsed"]] - t0

  list(
    pred = build_pred_tibble(
      id = sf_df$id[test_idx], fold = f,
      y_obs = y_all[test_idx], e_obs = e_all[test_idx],
      mu_hat = rowMeans(mu_mat), rr_hat = rowMeans(rr_mat),
      lo95 = apply(y_pred_mat, 1L, stats::quantile, probs = 0.025, names = FALSE),
      hi95 = apply(y_pred_mat, 1L, stats::quantile, probs = 0.975, names = FALSE),
      exceed_125 = rowMeans(rr_mat > 1.25),
      runtime_sec = dt, peak_ram_mb = get_rss_mb(),
      pred_loglik = ps$pred_loglik, pred_rps = ps$pred_rps,
      pit_u = ps$pit_u, exceed_obs_125 = ps$exceed_obs_125
    ),
    theta_mode = theta_cur,
    dt = dt
  )
}

run_xgb_bym2_cv <- function(bundle, regime) {
  cli::cli_h2("Tier 3 XGB-BYM2 ({regime}): {bundle$dataset}")
  folds <- bundle$folds[[regime]]
  fold_ids <- sort(unique(folds))
  n <- nrow(bundle$sf)
  max_it <- if (n <= 400L) 4L else 3L

  f1 <- fit_predict_xgb_bym2_fold(
    bundle, regime, fold_ids[1L], max_iter = max_it, theta_init = NULL,
    n_thr_inla = if (n > 1000L) "2:1" else paste0(MAX_THREADS, ":1"),
    xgb_thr = MAX_THREADS
  )
  theta_warm <- f1$theta_mode
  cli::cli_inform("  [{regime}] XGB-BYM2 Fold 1/{length(fold_ids)} done in {round(f1$dt, 1)}s")

  # Run folds sequentially with warm-start theta + multi-threaded XGBoost/INLA:
  # forking via mclapply() after OpenMP xgboost init deadlocks child workers.
  n_workers <- 1L
  if (n_workers > 1L) {
    cli::cli_inform("  Running remaining {length(fold_ids) - 1L} XGB-BYM2 folds across {n_workers} workers...")
    rest <- parallel::mclapply(
      fold_ids[-1L],
      \(f) fit_predict_xgb_bym2_fold(bundle, regime, f, max_iter = max_it,
                                     theta_init = theta_warm, n_thr_inla = "1:1", xgb_thr = 1L),
      mc.cores = n_workers,
      mc.preschedule = FALSE
    )
  } else {
    rest <- lapply(fold_ids[-1L], \(f) {
      r <- fit_predict_xgb_bym2_fold(bundle, regime, f, max_iter = max_it,
                                     theta_init = theta_warm,
                                     n_thr_inla = if (n > 1000L) "2:1" else paste0(MAX_THREADS, ":1"),
                                     xgb_thr = MAX_THREADS)
      cli::cli_inform("  [{regime}] XGB-BYM2 Fold {f}/{length(fold_ids)} done in {round(r$dt, 1)}s")
      r
    })
  }
  pred_tbl <- dplyr::bind_rows(c(list(f1$pred), purrr::map(rest, "pred")))
  save_predictions(pred_tbl, bundle$dataset, regime, "t3_xgb_bym2")
}

args <- commandArgs(trailingOnly = TRUE)
dataset_name <- if (length(args) == 0L || startsWith(args[1L], "--")) "glasgow" else args[1L]
bundle <- readRDS(file.path(PROJECT_ROOT, "data", "processed", sprintf("%s_bundle.rds", dataset_name)))

run_xgb_bym2_cv(bundle, "random")
run_xgb_bym2_cv(bundle, "spatial")
cli::cli_alert_success("XGB-BYM2 complete for {dataset_name}")
