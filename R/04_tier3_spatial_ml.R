# Script 04: Tier 3 — Spatial Machine Learning & Hybrid CAR-ML
# Models (zero-leakage, train-fold scaling, NO pre-save conformalization):
#   - t3_xgb_raw        : xgboost count:poisson with base_margin = log(E), X only
#   - t3_xgb_spatial    : xgboost count:poisson + log(E), X + W_r X + MESF (nested spatial CV)
#   - t3_rf_spatial     : ranger RF on safe_log_rate(Y, E), X + W_r X + MESF
#   - t3_spar_forest    : Poisson RF + BYM2 hybrid (Lee & Davies 2026) with pure
#                         estimator variance (IJ / cross-draw), warm-started fast INLA,
#                         4-core parallel folds on England, and proper count scores
#   - t3_spar_forest_r1 : Glasgow non-iterative R = 1 ablation
#   - t3_spar_nobk      : Glasgow no-Berkson identifiability ablation
#
# CLI flags:
#   --force       : overwrite existing t3_*.rds predictions
#   --only-trees  : run standalone ML only (no INLA dependency; fast local CPU)
#   --only-spar   : run SPAR-Forest (and Glasgow ablations) only

suppressPackageStartupMessages({
  library(sf)
  library(spdep)
  library(xgboost)
  library(ranger)
  library(Matrix)
  library(parallel)
  library(jsonlite)
  library(dplyr)
  library(purrr)
  library(cli)
})

source("R/00_helpers.R")
init_benchmark_env()

build_spatial_ml_matrix <- function(bundle, train_idx, include_spatial = TRUE) {
  df_raw <- sf::st_drop_geometry(bundle$sf)
  sc <- scale_train_test(df_raw, bundle$cont_covs, train_idx)
  x_cont <- sc$x_scaled
  parts <- list(x_cont)

  if (include_spatial) {
    lag_df <- compute_cov_lags(x_cont, bundle$lw_queen_w, prefix = "lag_")
    mesf_df <- tibble::as_tibble(bundle$mesf$vectors)
    parts <- c(parts, list(lag_df, mesf_df))
  }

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
  mm <- stats::model.matrix(~ . - 1, data = full_df)
  list(df = full_df, matrix = mm)
}

fit_predict_xgb_poisson <- function(
  x_all, y_all, e_all, train_idx, test_idx, inner_folds, seed_val, nthread = MAX_THREADS
) {
  y_tr <- y_all[train_idx]
  margin_tr <- log(e_all[train_idx])
  margin_te <- log(e_all[test_idx])

  set.seed(seed_val)
  n_grid <- 20L
  grid <- tibble::tibble(
    max_depth = sample(2L:5L, n_grid, replace = TRUE),
    eta = exp(stats::runif(n_grid, log(0.02), log(0.15))),
    min_child_weight = stats::runif(n_grid, 1, 10),
    subsample = stats::runif(n_grid, 0.65, 1.0),
    colsample_bytree = stats::runif(n_grid, 0.6, 1.0),
    lambda = exp(stats::runif(n_grid, log(0.1), log(10)))
  )

  dtr <- xgboost::xgb.DMatrix(data = x_all[train_idx, , drop = FALSE], label = y_tr, base_margin = margin_tr)
  dte <- xgboost::xgb.DMatrix(data = x_all[test_idx, , drop = FALSE], base_margin = margin_te)

  u_in <- sort(unique(inner_folds))
  fold_list <- lapply(u_in, \(uf) which(inner_folds == uf))
  fold_list <- fold_list[vapply(fold_list, length, integer(1L)) >= 5L]

  best_score <- Inf
  best_params <- NULL
  best_nrounds <- 100L

  for (g in seq_len(n_grid)) {
    params <- list(
      objective = "count:poisson",
      eval_metric = "poisson-nloglik",
      tree_method = "hist",
      nthread = nthread,
      max_depth = grid$max_depth[g],
      eta = grid$eta[g],
      min_child_weight = grid$min_child_weight[g],
      subsample = grid$subsample[g],
      colsample_bytree = grid$colsample_bytree[g],
      lambda = grid$lambda[g]
    )
    set.seed(seed_val + g)
    cv_res <- xgboost::xgb.cv(
      params = params, data = dtr, nrounds = 400L,
      folds = fold_list, early_stopping_rounds = 25L, verbose = 0L
    )
    best_it <- cv_res$best_iteration
    if (is.null(best_it) || length(best_it) == 0L) {
      best_it <- which.min(cv_res$evaluation_log$test_poisson_nloglik_mean)
    }
    sc <- cv_res$evaluation_log$test_poisson_nloglik_mean[best_it]
    if (is.finite(sc) && sc < best_score) {
      best_score <- sc
      best_params <- params
      best_nrounds <- best_it
    }
  }

  set.seed(seed_val)
  mod <- xgboost::xgb.train(
    params = best_params, data = dtr,
    nrounds = max(10L, as.integer(best_nrounds)), verbose = 0L
  )
  as.numeric(stats::predict(mod, dte))
}

fit_predict_rf_spatial <- function(df_all, y_all, e_all, train_idx, test_idx, seed_val, nthread = MAX_THREADS) {
  z_all <- safe_log_rate(y_all, e_all)
  tr_df <- df_all[train_idx, , drop = FALSE]
  tr_df$z <- z_all[train_idx]
  te_df <- df_all[test_idx, , drop = FALSE]

  p <- ncol(df_all)
  fit_rf <- ranger::ranger(
    z ~ ., data = tr_df, num.trees = 500L,
    mtry = max(1L, floor(p / 3)), min.node.size = 5L,
    num.threads = nthread, seed = seed_val
  )
  oob_err <- z_all[train_idx] - fit_rf$predictions
  sig2_oob <- stats::var(oob_err, na.rm = TRUE)
  pred_z <- stats::predict(fit_rf, data = te_df)$predictions
  mu_hat <- pmax((e_all[test_idx] + 0.5) * exp(pred_z + 0.5 * sig2_oob) - 0.5, 1e-8)
  list(mu_hat = mu_hat, rr_hat = mu_hat / e_all[test_idx])
}

fit_predict_spar_forest <- function(
  bundle,
  x_df,
  train_idx,
  test_idx,
  max_iter = 6L,
  bidirectional_uq = TRUE,
  use_berkson = TRUE,
  q_draws = 50L,
  theta_init = NULL,
  n_threads_inla = "1:1",
  rf_threads = MAX_THREADS,
  seed_val = BENCHMARK_SEED,
  fold_id = NA_integer_,
  regime = ""
) {
  suppressPackageStartupMessages(library(INLA))
  sf_df <- bundle$sf
  n <- nrow(sf_df)
  y_all <- sf_df$y
  e_all <- sf_df$E
  z_all <- safe_log_rate(y_all, e_all)

  phi_draws <- matrix(0, nrow = n, ncol = if (bidirectional_uq) q_draws else 1L)
  prev_eta <- rep(0, n)
  theta_cur <- theta_init
  last_fit <- NULL
  fallbacks <- list()
  p <- ncol(x_df)
  mtry_val <- max(1L, floor(p / 3))
  int_strat_fin <- if (n > 1000L) "eb" else "auto"

  for (iter in seq_len(max_iter)) {
    # Step 1: OOB Random Forest(s) + pure estimator variance (never raw residual MSE against z_i)
    if (bidirectional_uq && iter > 1L) {
      n_trees_q <- max(10L, as.integer(round(1000L / q_draws)))
      oob_mat <- matrix(NA_real_, nrow = length(train_idx), ncol = q_draws)
      te_sum <- numeric(length(test_idx))
      for (q in seq_len(q_draws)) {
        r_tr <- z_all[train_idx] - phi_draws[train_idx, q]
        rf_tr <- x_df[train_idx, , drop = FALSE]
        rf_tr$r_target <- r_tr
        fit_q <- ranger::ranger(
          r_target ~ ., data = rf_tr, num.trees = n_trees_q,
          mtry = mtry_val, min.node.size = 5L,
          num.threads = rf_threads, seed = seed_val + iter * 1000L + q
        )
        oob_mat[, q] <- fit_q$predictions
        te_sum <- te_sum + stats::predict(fit_q, data = x_df[test_idx, , drop = FALSE])$predictions
      }
      m_tr <- rowMeans(oob_mat, na.rm = TRUE)
      m_tr[!is.finite(m_tr)] <- 0
      m_te <- te_sum / q_draws
      rf_var <- apply(oob_mat, 1L, stats::var, na.rm = TRUE)
      sigma2_m <- mean(rf_var[is.finite(rf_var)], na.rm = TRUE)
    } else {
      r_tr <- z_all[train_idx] - phi_draws[train_idx, 1L]
      rf_tr <- x_df[train_idx, , drop = FALSE]
      rf_tr$r_target <- r_tr
      n_trees <- if (n <= 400L) 1000L else 350L
      fit_rf <- ranger::ranger(
        r_target ~ ., data = rf_tr, num.trees = n_trees,
        mtry = mtry_val, min.node.size = 5L, keep.inbag = TRUE,
        num.threads = rf_threads, seed = seed_val + iter * 100L
      )
      m_tr <- fit_rf$predictions
      pred_te_obj <- stats::predict(fit_rf, data = x_df[test_idx, , drop = FALSE], type = "se")
      m_te <- pred_te_obj$predictions
      ij_var <- pred_te_obj$se^2
      sigma2_m <- mean(ij_var[is.finite(ij_var)], na.rm = TRUE)
    }
    if (!is.finite(sigma2_m)) sigma2_m <- 1e-4
    sigma2_m <- min(max(sigma2_m, 1e-4), 0.25)

    m_all <- numeric(n)
    m_all[train_idx] <- m_tr
    m_all[test_idx] <- m_te
    m_all <- pmin(pmax(m_all - mean(m_all[train_idx], na.rm = TRUE), -4.0), 4.0)

    # Step 2: Fast warm-started INLA BYM2
    # Intermediate non-bidirectional passes skip config & Laplace refinement for 3-4x speedup.
    is_last <- (iter == max_iter)
    need_cfg <- is_last || bidirectional_uq

    inla_df <- tibble::tibble(
      y = y_all, E = e_all, m_off = m_all,
      area_idx = seq_len(n), berk_idx = seq_len(n)
    )
    inla_df$y[test_idx] <- NA_real_

    berk_term <- if (use_berkson) {
      paste0(" + f(berk_idx, model = 'iid', hyper = list(prec = list(initial = ",
             log(1 / sigma2_m), ", fixed = TRUE)))")
    } else {
      ""
    }
    fml <- stats::as.formula(paste0(
      "y ~ 1 + offset(m_off)", berk_term,
      " + f(area_idx, model = 'bym2', graph = '", bundle$inla_graph_path,
      "', scale.model = TRUE, constr = TRUE, ",
      "hyper = list(prec = list(prior = 'pc.prec', param = c(1, 0.01)), ",
      "phi = list(prior = 'pc', param = c(0.5, 0.5))))"
    ))

    fit_inla <- tryCatch(
      fit_inla_cv_fast(
        fml = fml, dat = inla_df, theta_init = theta_cur,
        need_config = need_cfg, non_planar = FALSE,
        int_strategy = if (need_cfg) int_strat_fin else "eb",
        strategy = if (need_cfg) "adaptive" else "gaussian",
        n_threads = n_threads_inla
      ),
      error = function(e) {
        fallbacks[[length(fallbacks) + 1L]] <<- list(
          model = "t3_spar_forest", dataset = bundle$dataset, regime = regime,
          fold = fold_id, iter = iter, stage = "classic_gaussian_eb",
          sigma2_m = sigma2_m, msg = conditionMessage(e)
        )
        tryCatch(
          INLA::inla(
            fml, family = "poisson", E = E, data = inla_df,
            inla.mode = "classic", num.threads = "1:1",
            control.inla = list(strategy = "gaussian", int.strategy = "eb", cmin = 1e-3, step.len = 0.5, restart = 2L),
            control.mode = list(theta = c(1.0, 0.0), restart = TRUE),
            control.fixed = list(prec.intercept = 0.01),
            control.compute = list(config = need_cfg, dic = FALSE, waic = FALSE, cpo = FALSE,
                                   return.marginals = FALSE, return.marginals.predictor = FALSE),
            control.predictor = list(compute = TRUE, link = 1)
          ),
          error = function(e2) {
            fallbacks[[length(fallbacks) + 1L]] <<- list(
              model = "t3_spar_forest", dataset = bundle$dataset, regime = regime,
              fold = fold_id, iter = iter, stage = "reused_prev",
              sigma2_m = sigma2_m, msg = conditionMessage(e2)
            )
            NULL
          }
        )
      }
    )

    if (is.null(fit_inla)) {
      if (is.null(last_fit)) cli::cli_abort("SPAR-Forest failed on iter 1 with no prior fit.")
      break
    }

    last_fit <- fit_inla
    theta_cur <- fit_inla$mode$theta
    eta_now <- fit_inla$summary.linear.predictor$mean
    diff_eta <- mean(abs(eta_now - prev_eta), na.rm = TRUE)
    prev_eta <- eta_now

    if (bidirectional_uq && !is_last) {
      set.seed(seed_val + iter)
      samps <- INLA::inla.posterior.sample(q_draws, fit_inla, num.threads = "1:1")
      b0_idx <- grep("^\\(Intercept\\)$", rownames(samps[[1L]]$latent))
      ar_names <- paste0("area_idx:", seq_len(n))
      for (q in seq_len(q_draws)) {
        b0_q <- if (length(b0_idx) > 0L) samps[[q]]$latent[b0_idx[1L], 1L] else 0
        phi_draws[, q] <- b0_q + as.numeric(samps[[q]]$latent[ar_names, 1L])
      }
      rm(samps)
    } else if (!is_last) {
      b0_m <- fit_inla$summary.fixed$mean[1L]
      phi_draws[, 1L] <- b0_m + fit_inla$summary.random$area_idx$mean[seq_len(n)]
    }

    tol_eta <- if (n <= 400L) 5e-4 else 1e-3
    if (iter >= 2L && diff_eta < tol_eta) {
      # Ensure final converged fit has config = TRUE for posterior sampling
      if (!need_cfg) {
        last_fit <- fit_inla_cv_fast(
          fml = fml, dat = inla_df, theta_init = theta_cur,
          need_config = TRUE, non_planar = FALSE,
          int_strategy = int_strat_fin, strategy = "adaptive",
          n_threads = n_threads_inla
        )
        theta_cur <- last_fit$mode$theta
      }
      break
    }
    gc(verbose = FALSE)
  }

  # Final posterior predictive draws + strictly proper count scores
  set.seed(seed_val)
  n_samp_fin <- if (n > 1000L) 300L else 500L
  samps_fin <- INLA::inla.posterior.sample(
    n_samp_fin, last_fit,
    selection = list(Predictor = test_idx),
    num.threads = "1:1"
  )
  lp_mat <- vapply(samps_fin, \(s) as.numeric(s$latent[, 1L]), FUN.VALUE = numeric(length(test_idx)))
  rm(samps_fin, last_fit)
  gc(verbose = FALSE)

  rr_mat <- exp(lp_mat)
  mu_mat <- rr_mat * e_all[test_idx]
  set.seed(seed_val + 11L)
  y_pred_mat <- matrix(stats::rpois(length(mu_mat), lambda = pmax(mu_mat, 1e-8)),
                       nrow = nrow(mu_mat), ncol = ncol(mu_mat))
  ps <- compute_count_proper_scores_draws(
    y_obs = y_all[test_idx], e_obs = e_all[test_idx],
    mu_draws = mu_mat, y_pred_mat = y_pred_mat,
    theta_nb = NULL, seed_val = seed_val
  )

  list(
    mu_hat = rowMeans(mu_mat),
    rr_hat = rowMeans(rr_mat),
    lo95 = apply(y_pred_mat, 1L, stats::quantile, probs = 0.025, names = FALSE),
    hi95 = apply(y_pred_mat, 1L, stats::quantile, probs = 0.975, names = FALSE),
    exceed_125 = rowMeans(rr_mat > 1.25),
    pred_loglik = ps$pred_loglik,
    pred_rps = ps$pred_rps,
    pit_u = ps$pit_u,
    exceed_obs_125 = ps$exceed_obs_125,
    theta_mode = theta_cur,
    fallbacks = fallbacks
  )
}

append_fallback_log <- function(events) {
  if (length(events) == 0L) return(invisible(NULL))
  log_path <- file.path(PROJECT_ROOT, "outputs", "metrics", "inla_fallbacks.json")
  prev <- if (file.exists(log_path)) jsonlite::read_json(log_path, simplifyVector = FALSE) else list()
  jsonlite::write_json(c(prev, events), log_path, auto_unbox = TRUE, pretty = TRUE)
}

run_t3_trees_cv <- function(bundle, regime, force = FALSE) {
  out_dir <- file.path(PROJECT_ROOT, "outputs", "predictions")
  req_files <- file.path(out_dir, sprintf("%s_%s_%s.rds", bundle$dataset, regime,
                                          c("t3_xgb_raw", "t3_xgb_spatial", "t3_rf_spatial")))
  if (!force && all(file.exists(req_files))) {
    cli::cli_alert_info("Tier 3 standalone trees ({regime}) exist for {bundle$dataset}; pass --force to rerun.")
    return(invisible(NULL))
  }
  cli::cli_h2("Tier 3 Standalone ML ({regime}): {bundle$dataset}")
  sf_df <- bundle$sf
  folds <- bundle$folds[[regime]]
  fold_ids <- sort(unique(folds))

  xgb_raw_list <- list()
  xgb_sp_list <- list()
  rf_sp_list <- list()

  for (f in fold_ids) {
    train_idx <- which(folds != f)
    test_idx <- which(folds == f)
    inner_raw <- folds[train_idx]
    if (length(unique(inner_raw)) < 3L) {
      set.seed(BENCHMARK_SEED + f)
      inner_raw <- sample(rep(seq_len(4L), length.out = length(train_idx)))
    }
    ml_raw <- build_spatial_ml_matrix(bundle, train_idx, include_spatial = FALSE)
    ml_sp <- build_spatial_ml_matrix(bundle, train_idx, include_spatial = TRUE)

    t0 <- proc.time()[["elapsed"]]
    mu_xraw <- fit_predict_xgb_poisson(ml_raw$matrix, sf_df$y, sf_df$E, train_idx, test_idx, inner_raw, BENCHMARK_SEED + f)
    dt <- proc.time()[["elapsed"]] - t0
    xgb_raw_list[[length(xgb_raw_list) + 1L]] <- build_pred_tibble(
      id = sf_df$id[test_idx], fold = f, y_obs = sf_df$y[test_idx], e_obs = sf_df$E[test_idx],
      mu_hat = mu_xraw, runtime_sec = dt, peak_ram_mb = get_rss_mb()
    )

    t0 <- proc.time()[["elapsed"]]
    mu_xsp <- fit_predict_xgb_poisson(ml_sp$matrix, sf_df$y, sf_df$E, train_idx, test_idx, inner_raw, BENCHMARK_SEED + f)
    dt <- proc.time()[["elapsed"]] - t0
    xgb_sp_list[[length(xgb_sp_list) + 1L]] <- build_pred_tibble(
      id = sf_df$id[test_idx], fold = f, y_obs = sf_df$y[test_idx], e_obs = sf_df$E[test_idx],
      mu_hat = mu_xsp, runtime_sec = dt, peak_ram_mb = get_rss_mb()
    )

    t0 <- proc.time()[["elapsed"]]
    rf_res <- fit_predict_rf_spatial(ml_sp$df, sf_df$y, sf_df$E, train_idx, test_idx, BENCHMARK_SEED + f)
    dt <- proc.time()[["elapsed"]] - t0
    rf_sp_list[[length(rf_sp_list) + 1L]] <- build_pred_tibble(
      id = sf_df$id[test_idx], fold = f, y_obs = sf_df$y[test_idx], e_obs = sf_df$E[test_idx],
      mu_hat = rf_res$mu_hat, rr_hat = rf_res$rr_hat, runtime_sec = dt, peak_ram_mb = get_rss_mb()
    )
    cli::cli_inform("  [{regime}] Fold {f}/{length(fold_ids)} standalone trees complete")
  }

  # Keep raw intervals NA; split-conformal PI is computed strictly inside R/06.
  save_predictions(dplyr::bind_rows(xgb_raw_list), bundle$dataset, regime, "t3_xgb_raw")
  save_predictions(dplyr::bind_rows(xgb_sp_list), bundle$dataset, regime, "t3_xgb_spatial")
  save_predictions(dplyr::bind_rows(rf_sp_list), bundle$dataset, regime, "t3_rf_spatial")
}

run_t3_spar_cv <- function(bundle, regime, force = FALSE) {
  out_dir <- file.path(PROJECT_ROOT, "outputs", "predictions")
  target_file <- file.path(out_dir, sprintf("%s_%s_t3_spar_forest.rds", bundle$dataset, regime))
  if (!force && file.exists(target_file)) {
    cli::cli_alert_info("SPAR-Forest ({regime}) exists for {bundle$dataset}; pass --force to rerun.")
    return(invisible(NULL))
  }
  if (!requireNamespace("INLA", quietly = TRUE)) {
    cli::cli_abort("Package 'INLA' is required for SPAR-Forest.")
  }

  cli::cli_h2("Tier 3 SPAR-Forest ({regime}): {bundle$dataset}")
  sf_df <- bundle$sf
  folds <- bundle$folds[[regime]]
  fold_ids <- sort(unique(folds))
  n <- nrow(sf_df)
  is_small <- n <= 400L

  run_one_spar_fold <- function(f, theta_init = NULL, n_thr_inla = "1:1", rf_thr = 1L) {
    train_idx <- which(folds != f)
    test_idx <- which(folds == f)
    ml_raw <- build_spatial_ml_matrix(bundle, train_idx, include_spatial = FALSE)

    t0 <- proc.time()[["elapsed"]]
    sp_res <- fit_predict_spar_forest(
      bundle, ml_raw$df, train_idx, test_idx,
      max_iter = if (is_small) 6L else 3L,
      bidirectional_uq = is_small,
      use_berkson = TRUE,
      q_draws = 50L,
      theta_init = theta_init,
      n_threads_inla = n_thr_inla,
      rf_threads = rf_thr,
      seed_val = BENCHMARK_SEED + f,
      fold_id = f, regime = regime
    )
    dt <- proc.time()[["elapsed"]] - t0

    pred_main <- build_pred_tibble(
      id = sf_df$id[test_idx], fold = f, y_obs = sf_df$y[test_idx], e_obs = sf_df$E[test_idx],
      mu_hat = sp_res$mu_hat, rr_hat = sp_res$rr_hat,
      lo95 = sp_res$lo95, hi95 = sp_res$hi95, exceed_125 = sp_res$exceed_125,
      runtime_sec = dt, peak_ram_mb = get_rss_mb(),
      pred_loglik = sp_res$pred_loglik, pred_rps = sp_res$pred_rps,
      pit_u = sp_res$pit_u, exceed_obs_125 = sp_res$exceed_obs_125
    )

    pred_r1 <- NULL
    pred_nobk <- NULL
    if (is_small) {
      t0 <- proc.time()[["elapsed"]]
      r1 <- fit_predict_spar_forest(
        bundle, ml_raw$df, train_idx, test_idx,
        max_iter = 1L, bidirectional_uq = FALSE, use_berkson = TRUE,
        theta_init = sp_res$theta_mode, n_threads_inla = n_thr_inla, rf_threads = rf_thr,
        seed_val = BENCHMARK_SEED + f, fold_id = f, regime = regime
      )
      dt1 <- proc.time()[["elapsed"]] - t0
      pred_r1 <- build_pred_tibble(
        id = sf_df$id[test_idx], fold = f, y_obs = sf_df$y[test_idx], e_obs = sf_df$E[test_idx],
        mu_hat = r1$mu_hat, rr_hat = r1$rr_hat, lo95 = r1$lo95, hi95 = r1$hi95,
        exceed_125 = r1$exceed_125, runtime_sec = dt1, peak_ram_mb = get_rss_mb(),
        pred_loglik = r1$pred_loglik, pred_rps = r1$pred_rps,
        pit_u = r1$pit_u, exceed_obs_125 = r1$exceed_obs_125
      )

      t0 <- proc.time()[["elapsed"]]
      nbk <- fit_predict_spar_forest(
        bundle, ml_raw$df, train_idx, test_idx,
        max_iter = 6L, bidirectional_uq = TRUE, use_berkson = FALSE,
        q_draws = 50L, theta_init = sp_res$theta_mode,
        n_threads_inla = n_thr_inla, rf_threads = rf_thr,
        seed_val = BENCHMARK_SEED + f, fold_id = f, regime = regime
      )
      dtn <- proc.time()[["elapsed"]] - t0
      pred_nobk <- build_pred_tibble(
        id = sf_df$id[test_idx], fold = f, y_obs = sf_df$y[test_idx], e_obs = sf_df$E[test_idx],
        mu_hat = nbk$mu_hat, rr_hat = nbk$rr_hat, lo95 = nbk$lo95, hi95 = nbk$hi95,
        exceed_125 = nbk$exceed_125, runtime_sec = dtn, peak_ram_mb = get_rss_mb(),
        pred_loglik = nbk$pred_loglik, pred_rps = nbk$pred_rps,
        pit_u = nbk$pit_u, exceed_obs_125 = nbk$exceed_obs_125
      )
    }

    list(
      spar = pred_main, spar_r1 = pred_r1, spar_nobk = pred_nobk,
      theta_mode = sp_res$theta_mode, fallbacks = sp_res$fallbacks, dt = dt
    )
  }

  # Warm-start Fold 1, then run remaining folds in parallel at 1:1 threads each on large N.
  f1 <- run_one_spar_fold(fold_ids[1L], theta_init = NULL,
                          n_thr_inla = if (n > 1000L) "2:1" else paste0(MAX_THREADS, ":1"),
                          rf_thr = MAX_THREADS)
  theta_warm <- f1$theta_mode
  cli::cli_inform("  [{regime}] SPAR-Forest Fold 1/{length(fold_ids)} done in {round(f1$dt, 1)}s")

  n_workers <- if (n > 1000L && .Platform$OS.type == "unix") {
    min(length(fold_ids) - 1L, max(1L, min(4L, parallel::detectCores(logical = FALSE))))
  } else {
    1L
  }
  if (n_workers > 1L) {
    cli::cli_inform("  Running remaining {length(fold_ids) - 1L} SPAR-Forest folds across {n_workers} workers...")
    rest <- parallel::mclapply(
      fold_ids[-1L],
      \(f) run_one_spar_fold(f, theta_init = theta_warm, n_thr_inla = "1:1", rf_thr = 1L),
      mc.cores = n_workers,
      mc.preschedule = FALSE
    )
  } else {
    rest <- lapply(fold_ids[-1L], \(f) {
      r <- run_one_spar_fold(f, theta_init = theta_warm,
                             n_thr_inla = if (n > 1000L) "2:1" else paste0(MAX_THREADS, ":1"),
                             rf_thr = MAX_THREADS)
      cli::cli_inform("  [{regime}] SPAR-Forest Fold {f}/{length(fold_ids)} done in {round(r$dt, 1)}s")
      r
    })
  }

  all_res <- c(list(f1), rest)
  append_fallback_log(unlist(purrr::map(all_res, "fallbacks"), recursive = FALSE))

  save_predictions(dplyr::bind_rows(purrr::map(all_res, "spar")), bundle$dataset, regime, "t3_spar_forest")
  if (is_small) {
    save_predictions(dplyr::bind_rows(purrr::map(all_res, "spar_r1")), bundle$dataset, regime, "t3_spar_forest_r1")
    save_predictions(dplyr::bind_rows(purrr::map(all_res, "spar_nobk")), bundle$dataset, regime, "t3_spar_nobk")
  }
}

args <- commandArgs(trailingOnly = TRUE)
dataset_name <- if (length(args) == 0L || startsWith(args[1L], "--")) "glasgow" else args[1L]
force_flag <- "--force" %in% args
only_trees <- "--only-trees" %in% args
only_spar <- "--only-spar" %in% args

bundle <- readRDS(file.path(PROJECT_ROOT, "data", "processed", sprintf("%s_bundle.rds", dataset_name)))

for (rg in c("random", "spatial")) {
  if (!only_spar) run_t3_trees_cv(bundle, rg, force = force_flag)
  if (!only_trees) run_t3_spar_cv(bundle, rg, force = force_flag)
}
cli::cli_alert_success("Tier 3 complete for {dataset_name}")
