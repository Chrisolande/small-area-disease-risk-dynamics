# Script 05c: Tier 5 Principled Pooling & Nested Bayesian Stacking
# Produces three estimators per dataset x regime:
#   - t5_eq3_pool     : Equal 1/3 geometric mean (BYM2 + SPAR-Forest + XGB-BYM2)
#                       with NB moment-matched Law-of-Total-Variance intervals
#   - t5_prespec_pool : Pre-specified one-per-family probabilistic pool
#                       (BYM2 + SPAR-Forest + NB-GATv2; zero post-hoc selection)
#   - t5_stack_loo    : Nested leave-one-fold-out Bayesian predictive-density
#                       stacking on the simplex (Yao et al., 2018, Bayesian Anal.)

suppressPackageStartupMessages({
  library(dplyr)
  library(purrr)
  library(cli)
})

source("R/00_helpers.R")
init_benchmark_env()

# Recover per-area NB excess variance (overdisp_i = Var(Y_i) - mu_i >= 0)
# whose 95% count interval width matches (hi95 - lo95), accounting cleanly
# for left truncation at 0 on sparse English MSOAs.
invert_nb_overdisp_from_pi <- function(mu_vec, lo_vec, hi_vec, n_iter = 20L) {
  mu_s <- pmax(as.numeric(mu_vec), 1e-6)
  w_obs <- pmax(as.numeric(hi_vec) - as.numeric(lo_vec), 0)
  w_pois <- stats::qpois(0.975, lambda = mu_s) - stats::qpois(0.025, lambda = mu_s)

  need <- is.finite(w_obs) & (w_obs > w_pois)
  od <- numeric(length(mu_s))
  if (!any(need)) {
    return(od)
  }

  mu_n <- mu_s[need]
  w_t <- w_obs[need]
  lo_b <- rep(-8.0, length(mu_n))
  hi_b <- log(pmax(w_t^2, mu_n * 10, 10))

  for (it in seq_len(n_iter)) {
    mid <- 0.5 * (lo_b + hi_b)
    od_m <- exp(mid)
    sz_m <- pmax(mu_n^2 / od_m, 1e-4)
    w_m <- stats::qnbinom(0.975, mu = mu_n, size = sz_m) -
      stats::qnbinom(0.025, mu = mu_n, size = sz_m)
    go_up <- w_m < w_t
    lo_b <- ifelse(go_up, mid, lo_b)
    hi_b <- ifelse(go_up, hi_b, mid)
  }
  od[need] <- exp(0.5 * (lo_b + hi_b))
  od
}

# Build NB moment-matched count predictive intervals & proper count scores
# from weighted component means and Law-of-Total-Variance total variance.
build_nb_matched_mixture <- function(
  base,
  mu_mat,
  rr_mat,
  lo_mat,
  hi_mat,
  ex_mat,
  weights_mat,
  mean_mode = c("loglinear", "linear"),
  total_rt = NA_real_,
  peak_ram = NA_real_
) {
  mean_mode <- match.arg(mean_mode)
  n <- nrow(mu_mat)
  k_cnt <- ncol(mu_mat)

  # Weighted point mean (geometric/log-linear or linear mixture)
  if (mean_mode == "loglinear") {
    rr_pool <- exp(rowSums(weights_mat * log(pmax(rr_mat, 1e-8))))
    mu_pool <- base$E_obs * rr_pool
  } else {
    mu_pool <- pmax(rowSums(weights_mat * mu_mat), 1e-8)
    rr_pool <- mu_pool / base$E_obs
  }
  ex_pool <- rowSums(weights_mat * ex_mat, na.rm = TRUE)

  # Recover within-component count variances via NB interval inversion (no Gaussian zero-clamp bias).
  var_mat <- matrix(0, nrow = n, ncol = k_cnt)
  for (k in seq_len(k_cnt)) {
    od_k <- invert_nb_overdisp_from_pi(mu_mat[, k], lo_mat[, k], hi_mat[, k])
    var_mat[, k] <- pmax(mu_mat[, k], 1e-6) + od_k
  }

  # Law of Total Variance for weighted mixture:
  #   Var_mix = sum_k w_k * Var_k + sum_k w_k * (mu_k - mu_lin)^2
  mu_lin <- rowSums(weights_mat * mu_mat)
  var_within <- rowSums(weights_mat * var_mat)
  var_between <- rowSums(weights_mat * (mu_mat - mu_lin)^2)
  var_total <- pmax(var_within + var_between, mu_pool)

  # Asymmetric NB moment-matched quantiles (falls back to Poisson when var_total <= mu_pool).
  overdisp <- var_total > (mu_pool + 1e-6)
  size_nb <- ifelse(overdisp, pmax(mu_pool^2 / pmax(var_total - mu_pool, 1e-6), 1e-4), NA_real_)
  lo95_pool <- ifelse(
    overdisp,
    stats::qnbinom(0.025, mu = mu_pool, size = size_nb),
    stats::qpois(0.025, lambda = mu_pool)
  )
  hi95_pool <- ifelse(
    overdisp,
    stats::qnbinom(0.975, mu = mu_pool, size = size_nb),
    stats::qpois(0.975, lambda = mu_pool)
  )

  # Proper probabilistic count scores for the NB moment-matched predictive distribution.
  ps <- compute_count_proper_scores_parametric(
    y_obs = base$y_obs,
    e_obs = base$E_obs,
    mu_hat = mu_pool,
    size_nb = size_nb,
    seed_val = BENCHMARK_SEED
  )

  n_folds <- length(unique(base$fold))
  rt_per_fold <- rep(total_rt / n_folds, n)

  build_pred_tibble(
    id = base$id,
    fold = base$fold,
    y_obs = base$y_obs,
    e_obs = base$E_obs,
    mu_hat = mu_pool,
    rr_hat = rr_pool,
    lo95 = lo95_pool,
    hi95 = hi95_pool,
    exceed_125 = ex_pool,
    runtime_sec = rt_per_fold,
    peak_ram_mb = peak_ram,
    pred_loglik = ps$pred_loglik,
    pred_rps = ps$pred_rps,
    pit_u = ps$pit_u,
    exceed_obs_125 = ps$exceed_obs_125
  )
}

load_component_preds <- function(dataset_name, regime, components) {
  paths <- file.path(
    PROJECT_ROOT, "outputs", "predictions",
    sprintf("%s_%s_%s.rds", dataset_name, regime, components)
  )
  missing <- paths[!file.exists(paths)]
  if (length(missing) > 0L) {
    return(list(ok = FALSE, missing = basename(missing)))
  }
  preds <- purrr::map(paths, \(p) readRDS(p) |> dplyr::arrange(id))
  base <- preds[[1L]]
  for (k in seq_along(preds)[-1L]) {
    stopifnot(identical(base$id, preds[[k]]$id))
  }
  total_rt <- sum(purrr::map_dbl(preds, \(p) {
    p |> dplyr::summarise(t = max(runtime_sec, na.rm = TRUE), .by = fold) |> dplyr::pull(t) |> sum()
  }))
  peak_ram <- max(purrr::map_dbl(preds, \(p) max(p$peak_ram_mb, na.rm = TRUE)))
  list(ok = TRUE, preds = preds, base = base, total_rt = total_rt, peak_ram = peak_ram)
}

build_equal_pool <- function(dataset_name, regime, components, out_name) {
  loaded <- load_component_preds(dataset_name, regime, components)
  if (!loaded$ok) {
    cli::cli_warn("Skipping {dataset_name}/{regime} {out_name}; missing: {paste(loaded$missing, collapse = ', ')}")
    return(invisible(NULL))
  }
  preds <- loaded$preds
  base <- loaded$base
  n <- nrow(base)
  k_cnt <- length(preds)

  mu_mat <- do.call(cbind, purrr::map(preds, \(p) pmax(p$mu_hat, 1e-8)))
  rr_mat <- do.call(cbind, purrr::map(preds, \(p) pmax(p$rr_hat, 1e-8)))
  lo_mat <- do.call(cbind, purrr::map(preds, \(p) p$lo95))
  hi_mat <- do.call(cbind, purrr::map(preds, \(p) p$hi95))
  ex_mat <- do.call(cbind, purrr::map(preds, \(p) p$exceed_125))
  w_mat <- matrix(1 / k_cnt, nrow = n, ncol = k_cnt)

  pool_tbl <- build_nb_matched_mixture(
    base = base, mu_mat = mu_mat, rr_mat = rr_mat,
    lo_mat = lo_mat, hi_mat = hi_mat, ex_mat = ex_mat,
    weights_mat = w_mat, mean_mode = "loglinear",
    total_rt = loaded$total_rt, peak_ram = loaded$peak_ram
  )
  save_predictions(pool_tbl, dataset_name, regime, out_name)
  invisible(pool_tbl)
}

# Simplex softmax helper for unconstrained BFGS optimization.
softmax_w <- function(par) {
  z <- c(0, par)
  z <- z - max(z)
  ez <- exp(z)
  ez / sum(ez)
}

# Nested Leave-One-Fold-Out Bayesian Stacking (Yao et al., 2018):
# Optimizes simplex weights strictly on calibration folds (fold != f) to
# maximize log predictive mixture density sum_i log(sum_k w_k * p_{k,-f}(y_i)).
# Falls back to nested Poisson-deviance log-linear stacking if pred_loglik is NA.
build_nested_stack <- function(dataset_name, regime, candidates, out_name = "t5_stack_loo") {
  loaded <- load_component_preds(dataset_name, regime, candidates)
  if (!loaded$ok) {
    cli::cli_warn("Skipping {dataset_name}/{regime} {out_name}; missing: {paste(loaded$missing, collapse = ', ')}")
    return(invisible(NULL))
  }
  preds <- loaded$preds
  base <- loaded$base
  n <- nrow(base)
  k_cnt <- length(preds)

  mu_mat <- do.call(cbind, purrr::map(preds, \(p) pmax(p$mu_hat, 1e-8)))
  rr_mat <- do.call(cbind, purrr::map(preds, \(p) pmax(p$rr_hat, 1e-8)))
  lo_mat <- do.call(cbind, purrr::map(preds, \(p) p$lo95))
  hi_mat <- do.call(cbind, purrr::map(preds, \(p) p$hi95))
  ex_mat <- do.call(cbind, purrr::map(preds, \(p) p$exceed_125))

  has_ll <- all(purrr::map_lgl(preds, \(p) "pred_loglik" %in% names(p) && all(is.finite(p$pred_loglik))))
  ll_mat <- if (has_ll) {
    do.call(cbind, purrr::map(preds, \(p) p$pred_loglik))
  } else {
    NULL
  }

  folds <- sort(unique(base$fold))
  w_mat <- matrix(0, nrow = n, ncol = k_cnt)
  fold_weights <- vector("list", length(folds))
  names(fold_weights) <- as.character(folds)

  for (idx_f in seq_along(folds)) {
    f <- folds[idx_f]
    cal <- which(base$fold != f)
    te <- which(base$fold == f)

    if (has_ll) {
      ll_cal <- ll_mat[cal, , drop = FALSE]
      row_max <- apply(ll_cal, 1L, max)
      p_rel <- exp(ll_cal - row_max)
      obj_fn <- function(par) {
        w <- softmax_w(par)
        mix_p <- pmax(as.numeric(p_rel %*% w), 1e-300)
        -mean(row_max + log(mix_p))
      }
    } else {
      y_cal <- base$y_obs[cal]
      log_mu_cal <- log(mu_mat[cal, , drop = FALSE])
      obj_fn <- function(par) {
        w <- softmax_w(par)
        mu_m <- pmax(exp(as.numeric(log_mu_cal %*% w)), 1e-8)
        term <- ifelse(y_cal > 0, y_cal * log(y_cal / mu_m) - (y_cal - mu_m), -(y_cal - mu_m))
        2 * mean(term)
      }
    }

    opt <- stats::optim(
      par = rep(0, k_cnt - 1L),
      fn = obj_fn,
      method = "BFGS",
      control = list(maxit = 300L, reltol = 1e-10)
    )
    w_hat <- softmax_w(opt$par)
    w_mat[te, ] <- matrix(rep(w_hat, each = length(te)), nrow = length(te), ncol = k_cnt)
    fold_weights[[idx_f]] <- stats::setNames(w_hat, candidates)
  }

  mode_used <- if (has_ll) "bayesian_density_stacking" else "deviance_loglinear_stacking"
  cli::cli_inform(
    "Nested stacking ({dataset_name}/{regime}, {mode_used}): mean weights = {paste(sprintf('%s=%.2f', candidates, colMeans(w_mat)), collapse = ', ')}"
  )

  stack_tbl <- build_nb_matched_mixture(
    base = base, mu_mat = mu_mat, rr_mat = rr_mat,
    lo_mat = lo_mat, hi_mat = hi_mat, ex_mat = ex_mat,
    weights_mat = w_mat,
    mean_mode = if (has_ll) "linear" else "loglinear",
    total_rt = loaded$total_rt, peak_ram = loaded$peak_ram
  )

  # If true component log-likelihoods are present, use the exact mixture log-likelihood.
  if (has_ll) {
    row_max <- apply(ll_mat, 1L, max)
    mix_p <- pmax(rowSums(w_mat * exp(ll_mat - row_max)), 1e-300)
    stack_tbl$pred_loglik <- row_max + log(mix_p)
  }

  save_predictions(stack_tbl, dataset_name, regime, out_name)
  out_meta <- file.path(PROJECT_ROOT, "outputs", "metrics", sprintf("%s_%s_stack_weights.rds", dataset_name, regime))
  saveRDS(list(mode = mode_used, candidates = candidates, fold_weights = fold_weights, mean_weights = colMeans(w_mat)), out_meta)
  invisible(stack_tbl)
}

args <- commandArgs(trailingOnly = TRUE)
datasets <- if (length(args) == 0L) c("glasgow", "england") else args

for (ds in datasets) {
  for (rg in c("random", "spatial")) {
    # 1. Headline equal 1/3 log-linear pool (BYM2 + SPAR-Forest + XGB-BYM2)
    build_equal_pool(ds, rg, c("t2_bym2", "t3_spar_forest", "t3_xgb_bym2"), "t5_eq3_pool")
    # 2. Pre-specified one-per-family probabilistic pool (Bayesian + Hybrid + GNN)
    build_equal_pool(ds, rg, c("t2_bym2", "t3_spar_forest", "t4b_nb_gat"), "t5_prespec_pool")
    # 3. Nested leave-one-fold-out Bayesian stacking (5 probabilistic candidates)
    build_nested_stack(
      ds, rg,
      c("t2_bym2", "t3_spar_forest", "t3_xgb_bym2", "t4a_dualgraph", "t4b_nb_gat"),
      "t5_stack_loo"
    )
  }
}
cli::cli_alert_success("Tier 5 pooling & nested stacking complete.")
