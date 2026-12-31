# Script 04: Tier 3 — Spatial Machine Learning & Hybrid CAR-ML
# Models (all zero-leakage, standardized covariates fit on train fold only):
#   - t3_xgb_raw      : xgboost count:poisson with base_margin = log(E), X only
#   - t3_xgb_spatial  : xgboost count:poisson + log(E), X + W_r X + MESF
#                       (nested spatial/spatial CV tuning in spatial regime!)
#   - t3_rf_spatial   : ranger Random Forest on safe_log_rate(Y, E), X + W_r X + MESF
#   - t3_spar_forest  : Poisson RF + BYM2 hybrid (Lee & Davies 2026):
#                       * Glasgow (N=271): full bidirectional UQ (Q=50 x 20-tree RF)
#                         + non-iterative R=1 ablation (t3_spar_forest_r1)
#                       * England MSOA (N=6,791): streamlined R=5 OOB-offset ranger
#                         (300-500 trees) + INLA BYM2 with Berkson variance MSE

suppressPackageStartupMessages({
  library(sf)
  library(spdep)
  library(xgboost)
  library(ranger)
  library(INLA)
  library(Matrix)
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
  # One-hot encode safely with model.matrix (drop intercept).
  mm <- stats::model.matrix(~ . - 1, data = full_df)
  list(df = full_df, matrix = mm)
}

fit_predict_xgb_poisson <- function(x_all, y_all, e_all, train_idx, test_idx, inner_folds, seed_val) {
  y_tr <- y_all[train_idx]
  margin_tr <- log(e_all[train_idx])
  margin_te <- log(e_all[test_idx])

  # Random search over a compact, disciplined grid (per Schratz 2018 saturation).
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

  dtr <- xgboost::xgb.DMatrix(
    data = x_all[train_idx, , drop = FALSE],
    label = y_tr,
    base_margin = margin_tr
  )
  dte <- xgboost::xgb.DMatrix(
    data = x_all[test_idx, , drop = FALSE],
    base_margin = margin_te
  )

  # Build inner fold index list for nested CV (spatial folds in spatial regime!).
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
      nthread = MAX_THREADS,
      max_depth = grid$max_depth[g],
      eta = grid$eta[g],
      min_child_weight = grid$min_child_weight[g],
      subsample = grid$subsample[g],
      colsample_bytree = grid$colsample_bytree[g],
      lambda = grid$lambda[g]
    )
    set.seed(seed_val + g)
    cv_res <- xgboost::xgb.cv(
      params = params,
      data = dtr,
      nrounds = 400L,
      folds = fold_list,
      early_stopping_rounds = 25L,
      verbose = 0L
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
    params = best_params,
    data = dtr,
    nrounds = max(10L, as.integer(best_nrounds)),
    verbose = 0L
  )
  as.numeric(stats::predict(mod, dte))
}

fit_predict_rf_spatial <- function(df_all, y_all, e_all, train_idx, test_idx, seed_val) {
  z_all <- safe_log_rate(y_all, e_all)
  tr_df <- df_all[train_idx, , drop = FALSE]
  tr_df$z <- z_all[train_idx]
  te_df <- df_all[test_idx, , drop = FALSE]

  p <- ncol(df_all)
  fit_rf <- ranger::ranger(
    z ~ .,
    data = tr_df,
    num.trees = 500L,
    mtry = max(1L, floor(p / 3)),
    min.node.size = 5L,
    num.threads = MAX_THREADS,
    seed = seed_val
  )
  oob_err <- z_all[train_idx] - fit_rf$predictions
  sig2_oob <- stats::var(oob_err, na.rm = TRUE)
  pred_z <- stats::predict(fit_rf, data = te_df)$predictions
  rr <- exp(pred_z + 0.5 * sig2_oob)
  list(mu_hat = e_all[test_idx] * rr, rr_hat = rr)
}

# SPAR-Forest (Lee & Davies 2026) adapted with:
#   - continuity-corrected log-rate residual R_i = log((Y+0.5)/(E+0.5)) - phi_i
#   - Berkson variance sigma_m^2 = MSE(R_tilde - m_hat_OOB)
#   - full bidirectional UQ (Q=50 x 20-tree RF) on Glasgow; streamlined R=5 on MSOA
fit_predict_spar_forest <- function(
  bundle,
  x_df,
  train_idx,
  test_idx,
  max_iter = 6L,
  bidirectional_uq = TRUE,
  q_draws = 50L,
  seed_val = BENCHMARK_SEED
) {
  sf_df <- bundle$sf
  n <- nrow(sf_df)
  y_all <- sf_df$y
  e_all <- sf_df$E
  z_all <- safe_log_rate(y_all, e_all)

  phi_draws <- matrix(0, nrow = n, ncol = if (bidirectional_uq) q_draws else 1L)
  prev_eta <- rep(0, n)
  last_fit <- NULL
  p <- ncol(x_df)
  mtry_val <- max(1L, floor(p / 3))

  for (iter in seq_len(max_iter)) {
    # Step 1: Fit OOB Random Forest(s) to decorrelated log-rate residuals.
    if (bidirectional_uq && iter > 1L) {
      # Q=50 posterior draws x 20 trees each = 1,000-tree combined ensemble.
      n_trees_q <- max(10L, as.integer(round(1000L / q_draws)))
      oob_sum <- numeric(length(train_idx))
      r_sum <- numeric(length(train_idx))
      oob_cnt <- numeric(length(train_idx))
      te_sum <- numeric(length(test_idx))

      for (q in seq_len(q_draws)) {
        r_tr <- z_all[train_idx] - phi_draws[train_idx, q]
        rf_tr <- x_df[train_idx, , drop = FALSE]
        rf_tr$r_target <- r_tr
        fit_q <- ranger::ranger(
          r_target ~ .,
          data = rf_tr,
          num.trees = n_trees_q,
          mtry = mtry_val,
          min.node.size = 5L,
          num.threads = MAX_THREADS,
          seed = seed_val + iter * 1000L + q
        )
        oob_q <- fit_q$predictions
        ok <- is.finite(oob_q)
        oob_sum[ok] <- oob_sum[ok] + oob_q[ok]
        r_sum[ok] <- r_sum[ok] + r_tr[ok]
        oob_cnt[ok] <- oob_cnt[ok] + 1
        te_sum <- te_sum + stats::predict(fit_q, data = x_df[test_idx, , drop = FALSE])$predictions
      }
      oob_cnt[oob_cnt == 0] <- 1
      m_tr <- oob_sum / oob_cnt
      r_tilde <- r_sum / oob_cnt
      m_te <- te_sum / q_draws
      sigma2_m <- mean((r_tilde - m_tr)^2, na.rm = TRUE)
    } else {
      r_tr <- z_all[train_idx] - phi_draws[train_idx, 1L]
      rf_tr <- x_df[train_idx, , drop = FALSE]
      rf_tr$r_target <- r_tr
      n_trees <- if (n <= 400L) 1000L else 350L
      fit_rf <- ranger::ranger(
        r_target ~ .,
        data = rf_tr,
        num.trees = n_trees,
        mtry = mtry_val,
        min.node.size = 5L,
        num.threads = MAX_THREADS,
        seed = seed_val + iter * 100L
      )
      m_tr <- fit_rf$predictions
      m_te <- stats::predict(fit_rf, data = x_df[test_idx, , drop = FALSE])$predictions
      sigma2_m <- mean((r_tr - m_tr)^2, na.rm = TRUE)
    }

    m_all <- numeric(n)
    m_all[train_idx] <- m_tr
    m_all[test_idx] <- m_te
    # Center on training fold and clamp RF offset to keep INLA Newton-Raphson well-conditioned.
    m_all <- pmin(pmax(m_all - mean(m_all[train_idx], na.rm = TRUE), -4.0), 4.0)
    sigma2_m <- max(sigma2_m, 1e-4)

    # Step 2: Fit Poisson BYM2 in R-INLA with RF OOB prediction as offset +
    # Berkson error term (iid random effect with fixed precision = 1 / sigma2_m).
    inla_df <- tibble::tibble(
      y = y_all,
      E = e_all,
      m_off = m_all,
      area_idx = seq_len(n),
      berk_idx = seq_len(n)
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

    fit_inla <- tryCatch(
      INLA::inla(
        fml,
        family = "poisson",
        E = E,
        data = inla_df,
        inla.mode = "compact",
        num.threads = if (n > 1000L) "2:1" else paste0(MAX_THREADS, ":1"),
        control.fixed = list(prec.intercept = 0.001),
        control.compute = list(config = TRUE),
        control.predictor = list(compute = TRUE, link = 1)
      ),
      error = function(e) {
        cli::cli_warn("  SPAR-Forest compact INLA failed ({conditionMessage(e)}); retrying classic/gaussian+eb with mode restart...")
        tryCatch(
          INLA::inla(
            fml,
            family = "poisson",
            E = E,
            data = inla_df,
            inla.mode = "classic",
            num.threads = "1:1",
            control.inla = list(strategy = "gaussian", int.strategy = "eb", cmin = 1e-3, step.len = 0.5, restart = 2L, h = 0.01),
            control.mode = list(theta = c(1.0, 0.0), restart = TRUE),
            control.fixed = list(prec.intercept = 0.01),
            control.compute = list(config = TRUE),
            control.predictor = list(compute = TRUE, link = 1)
          ),
          error = function(e2) {
            cli::cli_warn("  SPAR-Forest fallback 2 (sigma2_m floor + cmin=1e-2) on iter {iter}...")
            fml_fb <- stats::as.formula(paste0(
              "y ~ 1 + offset(m_off)",
              " + f(berk_idx, model = 'iid', hyper = list(prec = list(initial = ",
              log(1 / max(sigma2_m, 0.25)), ", fixed = TRUE)))",
              " + f(area_idx, model = 'bym2', graph = '", bundle$inla_graph_path,
              "', scale.model = TRUE, constr = TRUE, ",
              "hyper = list(prec = list(prior = 'pc.prec', param = c(1, 0.01)), ",
              "phi = list(prior = 'pc', param = c(0.5, 0.5))))"
            ))
            tryCatch(
              INLA::inla(
                fml_fb,
                family = "poisson",
                E = E,
                data = inla_df,
                inla.mode = "compact",
                num.threads = "1:1",
                control.inla = list(strategy = "gaussian", int.strategy = "eb", cmin = 1e-2),
                control.mode = list(theta = c(1.0, 0.0), restart = TRUE),
                control.fixed = list(prec.intercept = 0.1),
                control.compute = list(config = TRUE),
                control.predictor = list(compute = TRUE, link = 1)
              ),
              error = function(e3) {
                cli::cli_warn("  SPAR-Forest iter {iter} failed all INLA fallbacks; reusing previous converged iter.")
                NULL
              }
            )
          }
        )
      }
    )
    if (is.null(fit_inla)) {
      if (is.null(last_fit)) {
        cli::cli_abort("SPAR-Forest failed on iter 1 with no prior fit.")
      }
      break
    }
    last_fit <- fit_inla

    # Update spatial effect draws & check convergence on linear predictor.
    eta_now <- fit_inla$summary.linear.predictor$mean
    diff_eta <- mean(abs(eta_now - prev_eta), na.rm = TRUE)
    prev_eta <- eta_now
    cli::cli_inform("  SPAR-Forest iter {iter}/{max_iter}: diff_eta={round(diff_eta, 5)}, sigma2_m={round(sigma2_m, 4)}")

    if (bidirectional_uq && iter < max_iter) {
      set.seed(seed_val + iter)
      samps <- INLA::inla.posterior.sample(q_draws, fit_inla)
      b0_idx <- grep("^\\(Intercept\\)$", rownames(samps[[1L]]$latent))
      ar_names <- paste0("area_idx:", seq_len(n))
      for (q in seq_len(q_draws)) {
        b0_q <- if (length(b0_idx) > 0L) samps[[q]]$latent[b0_idx[1L], 1L] else 0
        phi_draws[, q] <- b0_q + as.numeric(samps[[q]]$latent[ar_names, 1L])
      }
    } else {
      b0_m <- fit_inla$summary.fixed$mean[1L]
      phi_draws[, 1L] <- b0_m + fit_inla$summary.random$area_idx$mean[seq_len(n)]
    }

    tol_eta <- if (n <= 400L) 5e-4 else 1e-3
    if (iter >= 2L && diff_eta < tol_eta) {
      break
    }
    gc(verbose = FALSE)
  }

  # Final posterior predictive draws on test nodes (single-threaded at large N to avoid fork OOM).
  set.seed(seed_val)
  n_samp_fin <- if (n > 1000L) 300L else 500L
  samps_fin <- INLA::inla.posterior.sample(
    n_samp_fin, last_fit,
    selection = list(Predictor = test_idx),
    num.threads = if (n > 1000L) "1:1" else "2:1"
  )
  lp_mat <- vapply(
    samps_fin,
    \(s) as.numeric(s$latent[, 1L]),
    FUN.VALUE = numeric(length(test_idx))
  )
  rm(samps_fin, last_fit)
  gc(verbose = FALSE)
  rr_mat <- exp(lp_mat)
  mu_mat <- rr_mat * e_all[test_idx]
  y_pred_mat <- matrix(
    stats::rpois(length(mu_mat), lambda = pmax(mu_mat, 1e-8)),
    nrow = nrow(mu_mat), ncol = ncol(mu_mat)
  )
  list(
    mu_hat = rowMeans(mu_mat),
    rr_hat = rowMeans(rr_mat),
    lo95 = apply(y_pred_mat, 1L, stats::quantile, probs = 0.025, names = FALSE),
    hi95 = apply(y_pred_mat, 1L, stats::quantile, probs = 0.975, names = FALSE),
    exceed_125 = rowMeans(rr_mat > 1.25)
  )
}

run_t3_cv <- function(bundle, regime) {
  out_dir <- file.path(PROJECT_ROOT, "outputs", "predictions")
  req_files <- file.path(out_dir, sprintf("%s_%s_%s.rds", bundle$dataset, regime, c("t3_xgb_raw", "t3_xgb_spatial", "t3_rf_spatial", "t3_spar_forest")))
  if (all(file.exists(req_files))) {
    cli::cli_alert_info("Tier 3 CV ({regime}) already complete for {bundle$dataset}; skipping.")
    return(invisible(NULL))
  }
  cli::cli_h2("Tier 3 CV ({regime}): {bundle$dataset}")
  sf_df <- bundle$sf
  folds <- bundle$folds[[regime]]
  fold_ids <- sort(unique(folds))
  n <- nrow(sf_df)
  is_small <- n <= 400L

  ckpt_dir <- file.path(out_dir, sprintf("t3_ckpt_%s_%s", bundle$dataset, regime))
  dir.create(ckpt_dir, recursive = TRUE, showWarnings = FALSE)

  xgb_raw_list <- list()
  xgb_sp_list <- list()
  rf_sp_list <- list()
  spar_list <- list()
  spar_r1_list <- list()

  for (f in fold_ids) {
    ckpt_file <- file.path(ckpt_dir, sprintf("fold_%02d.rds", f))
    if (file.exists(ckpt_file)) {
      ck <- readRDS(ckpt_file)
      xgb_raw_list[[length(xgb_raw_list) + 1L]] <- ck$xgb_raw
      xgb_sp_list[[length(xgb_sp_list) + 1L]] <- ck$xgb_sp
      rf_sp_list[[length(rf_sp_list) + 1L]] <- ck$rf_sp
      spar_list[[length(spar_list) + 1L]] <- ck$spar
      if (is_small && !is.null(ck$spar_r1)) spar_r1_list[[length(spar_r1_list) + 1L]] <- ck$spar_r1
      cli::cli_inform("Fold {f}/{length(fold_ids)} loaded from checkpoint.")
      next
    }
    train_idx <- which(folds != f)
    test_idx <- which(folds == f)
    cli::cli_inform("Fold {f}/{length(fold_ids)} (train={length(train_idx)}, test={length(test_idx)})")

    # Inner folds for nested CV (spatial folds inside spatial regime!).
    inner_raw <- folds[train_idx]
    if (length(unique(inner_raw)) < 3L) {
      set.seed(BENCHMARK_SEED + f)
      inner_raw <- sample(rep(seq_len(4L), length.out = length(train_idx)))
    }

    ml_raw <- build_spatial_ml_matrix(bundle, train_idx, include_spatial = FALSE)
    ml_sp <- build_spatial_ml_matrix(bundle, train_idx, include_spatial = TRUE)

    # --- T3-XGB-Raw ---
    t0 <- proc.time()[["elapsed"]]
    mu_xraw <- fit_predict_xgb_poisson(
      ml_raw$matrix, sf_df$y, sf_df$E, train_idx, test_idx, inner_raw, BENCHMARK_SEED + f
    )
    dt <- proc.time()[["elapsed"]] - t0
    cli::cli_inform("  XGB-raw: {round(dt, 1)}s")
    xgb_raw_list[[length(xgb_raw_list) + 1L]] <- build_pred_tibble(
      id = sf_df$id[test_idx], fold = f, y_obs = sf_df$y[test_idx], e_obs = sf_df$E[test_idx],
      mu_hat = mu_xraw, runtime_sec = dt, peak_ram_mb = get_rss_mb()
    )

    # --- T3-XGB-Spatial (X + W_r X + MESF, no target lags) ---
    t0 <- proc.time()[["elapsed"]]
    mu_xsp <- fit_predict_xgb_poisson(
      ml_sp$matrix, sf_df$y, sf_df$E, train_idx, test_idx, inner_raw, BENCHMARK_SEED + f
    )
    dt <- proc.time()[["elapsed"]] - t0
    cli::cli_inform("  XGB-spatial: {round(dt, 1)}s")
    xgb_sp_list[[length(xgb_sp_list) + 1L]] <- build_pred_tibble(
      id = sf_df$id[test_idx], fold = f, y_obs = sf_df$y[test_idx], e_obs = sf_df$E[test_idx],
      mu_hat = mu_xsp, runtime_sec = dt, peak_ram_mb = get_rss_mb()
    )

    # --- T3-RF-Spatial ---
    t0 <- proc.time()[["elapsed"]]
    rf_res <- fit_predict_rf_spatial(ml_sp$df, sf_df$y, sf_df$E, train_idx, test_idx, BENCHMARK_SEED + f)
    dt <- proc.time()[["elapsed"]] - t0
    rf_sp_list[[length(rf_sp_list) + 1L]] <- build_pred_tibble(
      id = sf_df$id[test_idx], fold = f, y_obs = sf_df$y[test_idx], e_obs = sf_df$E[test_idx],
      mu_hat = rf_res$mu_hat, rr_hat = rf_res$rr_hat, runtime_sec = dt, peak_ram_mb = get_rss_mb()
    )

    # --- T3-SPAR-Forest (Lee & Davies 2026 Poisson RF + BYM2) ---
    t0 <- proc.time()[["elapsed"]]
    sp_res <- fit_predict_spar_forest(
      bundle, ml_raw$df, train_idx, test_idx,
      max_iter = if (is_small) 6L else 3L,
      bidirectional_uq = is_small,
      q_draws = 50L,
      seed_val = BENCHMARK_SEED + f
    )
    dt <- proc.time()[["elapsed"]] - t0
    cli::cli_inform("  SPAR-Forest: {round(dt, 1)}s (RSS={round(get_rss_mb(), 0)} MB)")
    spar_list[[length(spar_list) + 1L]] <- build_pred_tibble(
      id = sf_df$id[test_idx], fold = f, y_obs = sf_df$y[test_idx], e_obs = sf_df$E[test_idx],
      mu_hat = sp_res$mu_hat, rr_hat = sp_res$rr_hat,
      lo95 = sp_res$lo95, hi95 = sp_res$hi95, exceed_125 = sp_res$exceed_125,
      runtime_sec = dt, peak_ram_mb = get_rss_mb()
    )

    # --- T3-SPAR-Forest R=1 Ablation (Glasgow only) ---
    if (is_small) {
      t0 <- proc.time()[["elapsed"]]
      sp1_res <- fit_predict_spar_forest(
        bundle, ml_raw$df, train_idx, test_idx,
        max_iter = 1L, bidirectional_uq = FALSE, seed_val = BENCHMARK_SEED + f
      )
      dt <- proc.time()[["elapsed"]] - t0
      spar_r1_list[[length(spar_r1_list) + 1L]] <- build_pred_tibble(
        id = sf_df$id[test_idx], fold = f, y_obs = sf_df$y[test_idx], e_obs = sf_df$E[test_idx],
        mu_hat = sp1_res$mu_hat, rr_hat = sp1_res$rr_hat,
        lo95 = sp1_res$lo95, hi95 = sp1_res$hi95, exceed_125 = sp1_res$exceed_125,
        runtime_sec = dt, peak_ram_mb = get_rss_mb()
      )
    }
    # Save per-fold checkpoint immediately so crashes never lose work.
    saveRDS(
      list(
        xgb_raw = xgb_raw_list[[length(xgb_raw_list)]],
        xgb_sp = xgb_sp_list[[length(xgb_sp_list)]],
        rf_sp = rf_sp_list[[length(rf_sp_list)]],
        spar = spar_list[[length(spar_list)]],
        spar_r1 = if (is_small) spar_r1_list[[length(spar_r1_list)]] else NULL
      ),
      ckpt_file
    )
  }

  save_predictions(dplyr::bind_rows(xgb_raw_list) |> add_oof_conformal_pi(), bundle$dataset, regime, "t3_xgb_raw")
  save_predictions(dplyr::bind_rows(xgb_sp_list) |> add_oof_conformal_pi(), bundle$dataset, regime, "t3_xgb_spatial")
  save_predictions(dplyr::bind_rows(rf_sp_list) |> add_oof_conformal_pi(), bundle$dataset, regime, "t3_rf_spatial")
  save_predictions(dplyr::bind_rows(spar_list), bundle$dataset, regime, "t3_spar_forest")
  if (is_small) {
    save_predictions(dplyr::bind_rows(spar_r1_list), bundle$dataset, regime, "t3_spar_forest_r1")
  }
  unlink(ckpt_dir, recursive = TRUE)
}

args <- commandArgs(trailingOnly = TRUE)
dataset_name <- if (length(args) == 0L) "glasgow" else args[1L]
bundle <- readRDS(file.path(PROJECT_ROOT, "data", "processed", sprintf("%s_bundle.rds", dataset_name)))

run_t3_cv(bundle, "random")
run_t3_cv(bundle, "spatial")
cli::cli_alert_success("Tier 3 complete for {dataset_name}")
