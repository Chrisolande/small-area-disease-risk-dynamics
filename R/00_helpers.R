# Shared helpers for the 4-tier R spatial disease mapping benchmark.
# Adheres strictly to native pipe |>, snake_case, cli, and sparse Matrix.

BENCHMARK_SEED <- 20261229L
MAX_THREADS <- 3L
PROJECT_ROOT <- normalizePath(".", mustWork = TRUE)

init_benchmark_env <- function(seed = BENCHMARK_SEED, max_threads = MAX_THREADS) {
  set.seed(seed)
  options(mc.cores = max_threads)
  if (requireNamespace("INLA", quietly = TRUE)) {
    INLA::inla.setOption(num.threads = paste0(max_threads, ":1"))
  }
  invisible(seed)
}

get_rss_mb <- function() {
  status_path <- "/proc/self/status"
  if (!file.exists(status_path)) {
    return(NA_real_)
  }
  lines <- readLines(status_path, warn = FALSE)
  hit <- grep("^VmHWM:", lines, value = TRUE)
  if (length(hit) == 0L) {
    hit <- grep("^VmRSS:", lines, value = TRUE)
  }
  if (length(hit) == 0L) {
    return(NA_real_)
  }
  kb <- as.numeric(gsub("[^0-9]", "", hit[1L]))
  kb / 1024
}

safe_log_rate <- function(y, e_exp, eps = 0.5) {
  log((y + eps) / (e_exp + eps))
}

build_pred_tibble <- function(
  id,
  fold,
  y_obs,
  e_obs,
  mu_hat,
  rr_hat = NULL,
  lo95 = NA_real_,
  hi95 = NA_real_,
  exceed_125 = NA_real_,
  runtime_sec = NA_real_,
  peak_ram_mb = NA_real_,
  pred_loglik = NA_real_,
  pred_rps = NA_real_,
  pit_u = NA_real_,
  exceed_obs_125 = NA_real_
) {
  mu_safe <- pmax(as.numeric(mu_hat), 1e-8)
  if (is.null(rr_hat)) {
    rr_hat <- mu_safe / e_obs
  }
  tibble::tibble(
    id = as.character(id),
    fold = as.integer(fold),
    y_obs = as.numeric(y_obs),
    E_obs = as.numeric(e_obs),
    mu_hat = mu_safe,
    rr_hat = as.numeric(rr_hat),
    lo95 = as.numeric(lo95),
    hi95 = as.numeric(hi95),
    exceed_125 = as.numeric(exceed_125),
    runtime_sec = as.numeric(runtime_sec),
    peak_ram_mb = as.numeric(peak_ram_mb),
    pred_loglik = as.numeric(pred_loglik),
    pred_rps = as.numeric(pred_rps),
    pit_u = as.numeric(pit_u),
    exceed_obs_125 = as.numeric(exceed_obs_125)
  )
}

save_predictions <- function(pred_tbl, dataset, regime, model_name) {
  core_cols <- c(
    "id", "fold", "y_obs", "E_obs", "mu_hat", "rr_hat",
    "lo95", "hi95", "exceed_125", "runtime_sec", "peak_ram_mb"
  )
  prob_cols <- c("pred_loglik", "pred_rps", "pit_u", "exceed_obs_125")
  missing_cols <- setdiff(core_cols, names(pred_tbl))
  if (length(missing_cols) > 0L) {
    cli::cli_abort("Prediction tibble missing columns: {paste(missing_cols, collapse = ', ')}")
  }
  for (pc in prob_cols) {
    if (!(pc %in% names(pred_tbl))) {
      pred_tbl[[pc]] <- NA_real_
    }
  }
  all_cols <- c(core_cols, prob_cols)
  out_dir <- file.path(PROJECT_ROOT, "outputs", "predictions")
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  out_path <- file.path(out_dir, sprintf("%s_%s_%s.rds", dataset, regime, model_name))
  saveRDS(dplyr::select(pred_tbl, dplyr::all_of(all_cols)), out_path)
  cli::cli_inform("Saved {out_path} ({nrow(pred_tbl)} rows)")
  invisible(out_path)
}

# Fair finite-sample discrete CRPS / RPS from predictive count draws (n x S matrix).
# Exact identity: E|Y - y| - 0.5 * E|Y - Y'| computed in O(n * S log S).
crps_from_draws <- function(y_obs, y_draws_mat) {
  n <- length(y_obs)
  s_cnt <- ncol(y_draws_mat)
  if (s_cnt < 2L) {
    return(rep(NA_real_, n))
  }
  w_j <- 2 * seq_len(s_cnt) - s_cnt - 1
  term1 <- rowMeans(abs(y_draws_mat - as.numeric(y_obs)))
  term2 <- apply(y_draws_mat, 1L, \(z) {
    zs <- sort(z)
    sum(w_j * zs) / (s_cnt * (s_cnt - 1))
  })
  pmax(term1 - term2, 0)
}

# Strictly proper count scoring rules (Czado, Gneiting & Held, 2009) from an
# n x S matrix of conditional Poisson mean draws (INLA BYM2, Leroux, Hybrids, GCN).
# If theta_draws (scalar or length-S vector) is supplied, integrates NB conditional
# distributions instead (for NB-GATv2 / NB-GAM).
compute_count_proper_scores_draws <- function(
  y_obs,
  e_obs,
  mu_draws,
  y_pred_mat = NULL,
  theta_nb = NULL,
  seed_val = BENCHMARK_SEED
) {
  y_int <- as.integer(round(y_obs))
  n <- length(y_int)
  s_cnt <- ncol(mu_draws)
  mu_safe <- pmax(mu_draws, 1e-8)
  thresh_int <- floor(1.25 * e_obs)

  log_pmf <- matrix(0, nrow = n, ncol = s_cnt)
  cdf_lo <- matrix(0, nrow = n, ncol = s_cnt)
  cdf_hi <- matrix(0, nrow = n, ncol = s_cnt)
  exc_mat <- matrix(0, nrow = n, ncol = s_cnt)

  if (is.null(theta_nb)) {
    for (s in seq_len(s_cnt)) {
      lam <- mu_safe[, s]
      log_pmf[, s] <- stats::dpois(y_int, lambda = lam, log = TRUE)
      cdf_lo[, s] <- ifelse(y_int > 0L, stats::ppois(y_int - 1L, lambda = lam), 0)
      cdf_hi[, s] <- stats::ppois(y_int, lambda = lam)
      exc_mat[, s] <- stats::ppois(thresh_int, lambda = lam, lower.tail = FALSE)
    }
  } else {
    th_vec <- if (length(theta_nb) == 1L) rep(theta_nb, s_cnt) else as.numeric(theta_nb)
    for (s in seq_len(s_cnt)) {
      lam <- mu_safe[, s]
      sz <- max(th_vec[s], 1e-4)
      log_pmf[, s] <- stats::dnbinom(y_int, mu = lam, size = sz, log = TRUE)
      cdf_lo[, s] <- ifelse(y_int > 0L, stats::pnbinom(y_int - 1L, mu = lam, size = sz), 0)
      cdf_hi[, s] <- stats::pnbinom(y_int, mu = lam, size = sz)
      exc_mat[, s] <- stats::pnbinom(thresh_int, mu = lam, size = sz, lower.tail = FALSE)
    }
  }

  # Stable log-mean-exp for predictive log-likelihood log(1/S * sum_s p(y_i | theta_s)).
  max_lp <- apply(log_pmf, 1L, max)
  pred_loglik <- max_lp + log(rowMeans(exp(log_pmf - max_lp)))

  # Randomized out-of-fold PIT (Czado et al. 2009).
  set.seed(seed_val)
  f_lo <- pmin(pmax(rowMeans(cdf_lo), 0), 1)
  f_hi <- pmin(pmax(rowMeans(cdf_hi), f_lo), 1)
  pit_u <- stats::runif(n, min = f_lo, max = f_hi)

  # Discrete RPS from posterior predictive count draws.
  if (is.null(y_pred_mat)) {
    set.seed(seed_val + 17L)
    if (is.null(theta_nb)) {
      y_pred_mat <- matrix(stats::rpois(length(mu_safe), lambda = mu_safe), nrow = n, ncol = s_cnt)
    } else {
      th_vec <- if (length(theta_nb) == 1L) rep(theta_nb, s_cnt) else as.numeric(theta_nb)
      y_pred_mat <- matrix(0, nrow = n, ncol = s_cnt)
      for (s in seq_len(s_cnt)) {
        y_pred_mat[, s] <- stats::rnbinom(n, mu = mu_safe[, s], size = max(th_vec[s], 1e-4))
      }
    }
  }
  pred_rps <- crps_from_draws(y_int, y_pred_mat)

  list(
    pred_loglik = as.numeric(pred_loglik),
    pred_rps = as.numeric(pred_rps),
    pit_u = as.numeric(pit_u),
    exceed_obs_125 = as.numeric(rowMeans(exc_mat))
  )
}

# Exact parametric proper count scores for Poisson (size_nb = NULL or NA)
# or Negative Binomial (size_nb > 0, scalar or length-n vector).
compute_count_proper_scores_parametric <- function(
  y_obs,
  e_obs,
  mu_hat,
  size_nb = NULL,
  seed_val = BENCHMARK_SEED
) {
  y_int <- as.integer(round(y_obs))
  n <- length(y_int)
  mu_s <- pmax(as.numeric(mu_hat), 1e-8)
  thresh_int <- floor(1.25 * e_obs)

  sz_vec <- if (is.null(size_nb)) {
    rep(NA_real_, n)
  } else if (length(size_nb) == 1L) {
    rep(as.numeric(size_nb), n)
  } else {
    as.numeric(size_nb)
  }
  is_nb <- is.finite(sz_vec) & sz_vec > 0

  pred_loglik <- numeric(n)
  f_lo <- numeric(n)
  f_hi <- numeric(n)
  exceed_obs <- numeric(n)
  pred_rps <- numeric(n)

  # Poisson entries
  if (any(!is_nb)) {
    idx <- which(!is_nb)
    pred_loglik[idx] <- stats::dpois(y_int[idx], lambda = mu_s[idx], log = TRUE)
    f_lo[idx] <- ifelse(y_int[idx] > 0L, stats::ppois(y_int[idx] - 1L, lambda = mu_s[idx]), 0)
    f_hi[idx] <- stats::ppois(y_int[idx], lambda = mu_s[idx])
    exceed_obs[idx] <- stats::ppois(thresh_int[idx], lambda = mu_s[idx], lower.tail = FALSE)
    q_hi <- max(stats::qpois(1 - 1e-6, lambda = max(mu_s[idx])), max(y_int[idx]) + 10L)
    if (q_hi <= 1500L) {
      ks <- 0L:as.integer(q_hi)
      for (i in idx) {
        fk <- stats::ppois(ks, lambda = mu_s[i])
        pred_rps[i] <- sum((fk - as.numeric(y_int[i] <= ks))^2)
      }
    } else {
      set.seed(seed_val)
      draws <- matrix(stats::rpois(length(idx) * 400L, lambda = rep(mu_s[idx], times = 400L)),
                      nrow = length(idx), ncol = 400L)
      pred_rps[idx] <- crps_from_draws(y_int[idx], draws)
    }
  }

  # Negative Binomial entries
  if (any(is_nb)) {
    idx <- which(is_nb)
    pred_loglik[idx] <- stats::dnbinom(y_int[idx], mu = mu_s[idx], size = sz_vec[idx], log = TRUE)
    f_lo[idx] <- ifelse(y_int[idx] > 0L, stats::pnbinom(y_int[idx] - 1L, mu = mu_s[idx], size = sz_vec[idx]), 0)
    f_hi[idx] <- stats::pnbinom(y_int[idx], mu = mu_s[idx], size = sz_vec[idx])
    exceed_obs[idx] <- stats::pnbinom(thresh_int[idx], mu = mu_s[idx], size = sz_vec[idx], lower.tail = FALSE)
    # Vectorized exact RPS up to adaptive upper support per row (capped for extreme tails).
    set.seed(seed_val)
    for (i in idx) {
      k_top <- max(stats::qnbinom(1 - 1e-6, mu = mu_s[i], size = sz_vec[i]), y_int[i] + 5L)
      if (is.finite(k_top) && k_top <= 1200L) {
        ks <- 0L:as.integer(k_top)
        fk <- stats::pnbinom(ks, mu = mu_s[i], size = sz_vec[i])
        pred_rps[i] <- sum((fk - as.numeric(y_int[i] <= ks))^2)
      } else {
        dr <- matrix(stats::rnbinom(400L, mu = mu_s[i], size = sz_vec[i]), nrow = 1L)
        pred_rps[i] <- crps_from_draws(y_int[i], dr)
      }
    }
  }

  set.seed(seed_val)
  pit_u <- stats::runif(n, min = pmin(pmax(f_lo, 0), 1), max = pmin(pmax(f_hi, f_lo), 1))

  list(
    pred_loglik = pred_loglik,
    pred_rps = pred_rps,
    pit_u = pit_u,
    exceed_obs_125 = exceed_obs
  )
}

# Fast warm-started R-INLA wrapper for CV folds: disables unused marginals &
# criteria, supports warm-start theta and METIS reordering on non-planar graphs.
fit_inla_cv_fast <- function(
  fml,
  dat,
  theta_init = NULL,
  need_config = TRUE,
  non_planar = FALSE,
  int_strategy = "eb",
  strategy = NULL,
  n_threads = "1:1",
  prec_fixed = 0.001,
  prec_intercept = 0.001
) {
  if (is.null(strategy)) {
    strategy <- if (need_config) "adaptive" else "gaussian"
  }
  ctrl_mode <- if (!is.null(theta_init) && all(is.finite(theta_init))) {
    list(theta = theta_init, restart = TRUE)
  } else {
    list()
  }
  INLA::inla(
    fml,
    family = "poisson",
    E = E,
    data = dat,
    inla.mode = "compact",
    num.threads = n_threads,
    control.mode = ctrl_mode,
    control.inla = list(
      strategy = strategy,
      int.strategy = int_strategy,
      reordering = if (non_planar) "metis" else "auto"
    ),
    control.fixed = list(prec = prec_fixed, prec.intercept = prec_intercept),
    control.compute = list(
      config = need_config,
      dic = FALSE,
      waic = FALSE,
      cpo = FALSE,
      return.marginals = FALSE,
      return.marginals.predictor = FALSE
    ),
    control.predictor = list(compute = TRUE, link = 1)
  )
}

add_symmetric_edge <- function(nb, i, j) {
  i <- as.integer(i)
  j <- as.integer(j)
  if (i == j) {
    return(nb)
  }
  ni <- nb[[i]]
  if (length(ni) == 1L && ni == 0L) {
    nb[[i]] <- j
  } else if (!(j %in% ni)) {
    nb[[i]] <- sort(c(ni, j))
  }
  nj <- nb[[j]]
  if (length(nj) == 1L && nj == 0L) {
    nb[[j]] <- i
  } else if (!(i %in% nj)) {
    nb[[j]] <- sort(c(nj, i))
  }
  nb
}

build_connected_queen_nb <- function(sf_obj, coords) {
  nb <- spdep::poly2nb(sf_obj, queen = TRUE)
  added_edges <- list()

  # Step 1: connect degree-0 islands to their nearest centroid.
  deg <- spdep::card(nb)
  islands <- which(deg == 0L)
  if (length(islands) > 0L) {
    knn1 <- spdep::knearneigh(coords, k = 1L)$nn
    for (idx in islands) {
      nbr <- knn1[idx, 1L]
      nb <- add_symmetric_edge(nb, idx, nbr)
      added_edges[[length(added_edges) + 1L]] <- list(
        from = idx, to = as.integer(nbr), reason = "island_k1"
      )
    }
  }

  # Step 2: bridge any remaining disconnected components to the largest component.
  comp <- spdep::n.comp.nb(nb)
  if (comp$nc > 1L) {
    comp_sizes <- table(comp$comp.id)
    main_id <- as.integer(names(which.max(comp_sizes)))
    other_ids <- setdiff(sort(unique(comp$comp.id)), main_id)
    main_idx <- which(comp$comp.id == main_id)
    for (cid in other_ids) {
      sub_idx <- which(comp$comp.id == cid)
      best_d <- Inf
      best_pair <- c(sub_idx[1L], main_idx[1L])
      for (si in sub_idx) {
        dx <- coords[main_idx, 1L] - coords[si, 1L]
        dy <- coords[main_idx, 2L] - coords[si, 2L]
        d2 <- dx^2 + dy^2
        min_pos <- which.min(d2)
        if (d2[min_pos] < best_d) {
          best_d <- d2[min_pos]
          best_pair <- c(si, main_idx[min_pos])
        }
      }
      nb <- add_symmetric_edge(nb, best_pair[1L], best_pair[2L])
      added_edges[[length(added_edges) + 1L]] <- list(
        from = best_pair[1L], to = best_pair[2L], reason = "component_bridge"
      )
    }
  }

  comp_final <- spdep::n.comp.nb(nb)
  if (comp_final$nc != 1L) {
    cli::cli_abort("Failed to make Queen graph connected (components = {comp_final$nc}).")
  }
  attr(nb, "added_edges") <- added_edges
  nb
}

build_sym_knn_nb <- function(coords, k = 6L) {
  knn <- spdep::knearneigh(coords, k = k)
  nb <- spdep::knn2nb(knn, sym = TRUE)
  comp <- spdep::n.comp.nb(nb)
  if (comp$nc > 1L) {
    comp_sizes <- table(comp$comp.id)
    main_id <- as.integer(names(which.max(comp_sizes)))
    main_idx <- which(comp$comp.id == main_id)
    for (cid in setdiff(sort(unique(comp$comp.id)), main_id)) {
      sub_idx <- which(comp$comp.id == cid)
      best_d <- Inf
      best_pair <- c(sub_idx[1L], main_idx[1L])
      for (si in sub_idx) {
        d2 <- (coords[main_idx, 1L] - coords[si, 1L])^2 +
          (coords[main_idx, 2L] - coords[si, 2L])^2
        min_pos <- which.min(d2)
        if (d2[min_pos] < best_d) {
          best_d <- d2[min_pos]
          best_pair <- c(si, main_idx[min_pos])
        }
      }
      nb <- add_symmetric_edge(nb, best_pair[1L], best_pair[2L])
    }
  }
  nb
}

listw_to_sparse <- function(lw_row) {
  n <- length(lw_row$neighbours)
  lens <- spdep::card(lw_row$neighbours)
  rows <- rep(seq_len(n), times = lens)
  cols <- unlist(lw_row$neighbours, use.names = FALSE)
  vals <- unlist(lw_row$weights, use.names = FALSE)
  keep <- cols > 0L
  Matrix::sparseMatrix(
    i = rows[keep],
    j = cols[keep],
    x = as.numeric(vals[keep]),
    dims = c(n, n)
  ) |>
    methods::as("generalMatrix") |>
    methods::as("CsparseMatrix")
}

nb_to_sparse_adj <- function(nb) {
  n <- length(nb)
  rows <- rep(seq_len(n), times = spdep::card(nb))
  cols <- unlist(nb, use.names = FALSE)
  keep <- cols > 0L
  Matrix::sparseMatrix(
    i = rows[keep],
    j = cols[keep],
    x = 1.0,
    dims = c(n, n),
    symmetric = FALSE
  ) |>
    Matrix::forceSymmetric() |>
    methods::as("generalMatrix") |>
    methods::as("CsparseMatrix")
}

compute_mesf_features <- function(lw_row, k = 15L) {
  n <- length(lw_row$neighbours)
  w_mat <- listw_to_sparse(lw_row)
  w_sym <- 0.5 * (w_mat + Matrix::t(w_mat))
  ax <- function(x, args) {
    xc <- x - mean(x)
    wx <- as.numeric(args$w %*% xc)
    wx - mean(wx)
  }
  eig <- RSpectra::eigs_sym(
    A = ax,
    k = min(k, n - 2L),
    which = "LA",
    n = n,
    args = list(w = w_sym)
  )
  pos <- eig$values > 0
  vecs <- eig$vectors[, pos, drop = FALSE]
  colnames(vecs) <- sprintf("mesf_%02d", seq_len(ncol(vecs)))
  list(vectors = vecs, values = eig$values[pos])
}

build_cov_cstar <- function(x_all_std, k_feat = 5L) {
  x_mat <- as.matrix(x_all_std)
  n <- nrow(x_mat)
  if (requireNamespace("FNN", quietly = TRUE)) {
    nn_idx <- FNN::get.knn(x_mat, k = k_feat)$nn.index
  } else {
    nn_idx <- matrix(0L, nrow = n, ncol = k_feat)
    x_norm2 <- rowSums(x_mat^2)
    block_sz <- 500L
    for (s in seq(1L, n, by = block_sz)) {
      e <- min(s + block_sz - 1L, n)
      d2 <- outer(x_norm2[s:e], x_norm2, "+") - 2 * tcrossprod(x_mat[s:e, , drop = FALSE], x_mat)
      for (r in seq_len(e - s + 1L)) {
        d2[r, s + r - 1L] <- Inf
        nn_idx[s + r - 1L, ] <- order(d2[r, ])[seq_len(k_feat)]
      }
    }
  }
  rows <- rep(seq_len(n), each = k_feat)
  cols <- as.integer(t(nn_idx))
  w_dir <- Matrix::sparseMatrix(i = rows, j = cols, x = 1.0, dims = c(n, n))
  w_sym <- (w_dir + Matrix::t(w_dir)) > 0
  w_sym <- methods::as(w_sym * 1.0, "dgCMatrix")
  Matrix::diag(w_sym) <- 0
  deg <- Matrix::rowSums(w_sym)
  lap <- Matrix::Diagonal(n, x = deg) - w_sym
  med_deg <- stats::median(deg[deg > 0])
  c_mat <- methods::as(lap / med_deg, "dgCMatrix")
  c_sym <- 0.5 * (c_mat + Matrix::t(c_mat))
  lam_max <- RSpectra::eigs_sym(c_sym, k = 1L, which = "LA")$values[1L]
  c_star <- methods::as(Matrix::Diagonal(n, x = lam_max) - c_sym, "dgCMatrix")
  list(c_star = c_star, c_mat = c_sym, lambda_max = lam_max, w_sym = w_sym)
}

# Method-of-moments Negative Binomial inverse-dispersion (alpha_nb = 1 / theta)
# estimated strictly on calibration fold counts: E[(Y - mu)^2 - mu] = alpha_nb * mu^2.
estimate_nb_alpha_mom <- function(y, mu) {
  excess <- (y - mu)^2 - mu
  denom <- sum(mu^2)
  if (!is.finite(denom) || denom <= 1e-8) {
    return(0)
  }
  max(0, sum(excess) / denom)
}

# Finite-sample leave-one-fold-out split-conformal PI with NB variance scaling:
#   score_i = |y_i - mu_i| / sqrt(mu_i + alpha_cal * mu_i^2)
# Exact finite-sample quantile level: ceil((1 - alpha) * (n_cal + 1)) / n_cal.
add_oof_conformal_pi <- function(pred_tbl, alpha = 0.05, scale_mode = c("nb", "poisson")) {
  scale_mode <- match.arg(scale_mode)
  folds <- sort(unique(pred_tbl$fold))
  mu_s <- pmax(pred_tbl$mu_hat, 1e-6)
  lo <- numeric(nrow(pred_tbl))
  hi <- numeric(nrow(pred_tbl))

  for (f in folds) {
    cal_idx <- which(pred_tbl$fold != f)
    test_idx <- which(pred_tbl$fold == f)
    n_cal <- length(cal_idx)

    alpha_nb <- if (scale_mode == "nb") {
      estimate_nb_alpha_mom(pred_tbl$y_obs[cal_idx], mu_s[cal_idx])
    } else {
      0
    }
    scale_cal <- sqrt(mu_s[cal_idx] + alpha_nb * mu_s[cal_idx]^2)
    scale_te <- sqrt(mu_s[test_idx] + alpha_nb * mu_s[test_idx]^2)

    scores_cal <- abs(pred_tbl$y_obs[cal_idx] - mu_s[cal_idx]) / scale_cal
    k_rank <- min(n_cal, max(1L, as.integer(ceiling((1 - alpha) * (n_cal + 1L)))))
    q_hat <- sort(scores_cal)[k_rank]

    half_w <- q_hat * scale_te
    lo[test_idx] <- pmax(0, mu_s[test_idx] - half_w)
    hi[test_idx] <- mu_s[test_idx] + half_w
  }
  pred_tbl$lo95 <- lo
  pred_tbl$hi95 <- hi
  pred_tbl
}

# Geographically weighted non-exchangeable split-conformal PI
# (Barber et al., 2023, Ann. Stat.; Mao, Martin & Reich, 2024, JASA).
# coords must align row-for-row with pred_tbl (projected EPSG:27700 meters).
add_spatial_weighted_conformal_pi <- function(
  pred_tbl,
  coords,
  alpha = 0.05,
  bandwidth_m = NULL,
  scale_mode = c("nb", "poisson")
) {
  scale_mode <- match.arg(scale_mode)
  n <- nrow(pred_tbl)
  stopifnot(nrow(coords) == n)
  if (is.null(bandwidth_m)) {
    # Default bandwidth: 10% of study-region diagonal in projected meters.
    dx <- diff(range(coords[, 1L]))
    dy <- diff(range(coords[, 2L]))
    bandwidth_m <- 0.10 * sqrt(dx^2 + dy^2)
  }

  folds <- sort(unique(pred_tbl$fold))
  mu_s <- pmax(pred_tbl$mu_hat, 1e-6)
  lo <- numeric(n)
  hi <- numeric(n)

  for (f in folds) {
    cal_idx <- which(pred_tbl$fold != f)
    test_idx <- which(pred_tbl$fold == f)

    alpha_nb <- if (scale_mode == "nb") {
      estimate_nb_alpha_mom(pred_tbl$y_obs[cal_idx], mu_s[cal_idx])
    } else {
      0
    }
    scale_cal <- sqrt(mu_s[cal_idx] + alpha_nb * mu_s[cal_idx]^2)
    scale_te <- sqrt(mu_s[test_idx] + alpha_nb * mu_s[test_idx]^2)
    scores_cal <- abs(pred_tbl$y_obs[cal_idx] - mu_s[cal_idx]) / scale_cal
    ord <- order(scores_cal)
    s_sorted <- scores_cal[ord]
    c_cal <- coords[cal_idx[ord], , drop = FALSE]
    c_te <- coords[test_idx, , drop = FALSE]

    # Process test rows in chunks to keep RAM tiny at N = 6,791.
    r2_cal <- rowSums(c_cal^2)
    r2_te <- rowSums(c_te^2)
    block_sz <- 400L
    q_te <- numeric(length(test_idx))
    for (st in seq(1L, length(test_idx), by = block_sz)) {
      en <- min(st + block_sz - 1L, length(test_idx))
      d2 <- outer(r2_te[st:en], r2_cal, "+") - 2 * tcrossprod(c_te[st:en, , drop = FALSE], c_cal)
      dist_m <- sqrt(pmax(d2, 0))
      w_mat <- exp(-dist_m / bandwidth_m)
      # Add self-weight = 1 at +Inf per Barber et al. (2023) weighted quantile rule.
      w_sum <- rowSums(w_mat) + 1.0
      target_mass <- (1 - alpha) * w_sum
      for (r in seq_len(en - st + 1L)) {
        cs <- cumsum(w_mat[r, ])
        hit <- which(cs >= target_mass[r])[1L]
        q_te[st + r - 1L] <- if (is.na(hit)) s_sorted[length(s_sorted)] else s_sorted[hit]
      }
    }
    half_w <- q_te * scale_te
    lo[test_idx] <- pmax(0, mu_s[test_idx] - half_w)
    hi[test_idx] <- mu_s[test_idx] + half_w
  }
  pred_tbl$lo95 <- lo
  pred_tbl$hi95 <- hi
  pred_tbl
}

scale_train_test <- function(df, cols, train_idx) {
  x_train <- df[train_idx, cols, drop = FALSE]
  means <- purrr::map_dbl(x_train, \(col) mean(col, na.rm = TRUE))
  sds <- purrr::map_dbl(x_train, \(col) stats::sd(col, na.rm = TRUE))
  sds[sds == 0 | is.na(sds)] <- 1
  out <- df[, cols, drop = FALSE]
  for (nm in cols) {
    out[[nm]] <- (out[[nm]] - means[[nm]]) / sds[[nm]]
  }
  list(x_scaled = out, means = means, sds = sds)
}

compute_cov_lags <- function(x_scaled_df, lw_row, prefix = "lag_") {
  x_mat <- as.matrix(x_scaled_df)
  lag_mat <- spdep::lag.listw(lw_row, x_mat, zero.policy = TRUE)
  if (!is.matrix(lag_mat) || nrow(lag_mat) != nrow(x_mat)) {
    lag_mat <- apply(x_mat, 2L, \(col) spdep::lag.listw(lw_row, col, zero.policy = TRUE))
  }
  colnames(lag_mat) <- paste0(prefix, colnames(x_mat))
  tibble::as_tibble(lag_mat)
}

unit_poisson_deviance <- function(y, mu) {
  mu_safe <- pmax(mu, 1e-12)
  term1 <- ifelse(y > 0, y * log(y / mu_safe), 0)
  2 * (term1 - (y - mu_safe))
}

poisson_deviance_mean <- function(y, mu) {
  mu_s <- pmax(mu, 1e-8)
  term <- ifelse(y > 0, y * log(y / mu_s) - (y - mu_s), -(y - mu_s))
  2 * mean(term)
}

exact_auc <- function(y_bin, score) {
  y <- as.integer(y_bin)
  pos <- score[y == 1L]
  neg <- score[y == 0L]
  if (length(pos) == 0L || length(neg) == 0L) return(NA_real_)
  r <- rank(c(pos, neg))
  n_pos <- as.numeric(length(pos))
  n_neg <- as.numeric(length(neg))
  (sum(r[seq_len(length(pos))]) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
}

build_spatial_blocks <- function(coords, n_blocks, seed_val = BENCHMARK_SEED) {
  set.seed(seed_val)
  km <- stats::kmeans(coords, centers = n_blocks, iter.max = 60L, nstart = 15L)
  as.integer(km$cluster)
}

prepare_fold_covariates <- function(bundle, train_idx) {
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
  list(x_df = x_df, x_cont_std = sc$x_scaled)
}

bym2_term <- function(graph_path, id_col = "area_idx", sigma_u = 1, phi_med = 0.5, adjust_comp = FALSE) {
  adj_str <- if (isTRUE(adjust_comp)) ", adjust.for.con.comp = TRUE" else ""
  paste0(
    "f(", id_col, ", model = 'bym2', graph = '", graph_path,
    "', scale.model = TRUE, constr = TRUE", adj_str, ", ",
    "hyper = list(prec = list(prior = 'pc.prec', param = c(", sigma_u, ", 0.01)), ",
    "phi = list(prior = 'pc', param = c(", phi_med, ", 0.5))))"
  )
}

generic1_term <- function(cmat = "c_star", id_col = "id_cov") {
  paste0(
    "f(", id_col, ", model = 'generic1', Cmatrix = ", cmat, ", constr = TRUE, ",
    "hyper = list(prec = list(prior = 'loggamma', param = c(1, 1)), ",
    "beta = list(prior = 'gaussian', param = c(0, 10))))"
  )
}

sample_inla_predictions <- function(
  fit,
  y_test,
  e_test,
  test_idx,
  n_samp = 300L,
  seed_val = BENCHMARK_SEED,
  n_threads = "1:1"
) {
  set.seed(seed_val)
  samps <- INLA::inla.posterior.sample(
    n_samp, fit,
    selection = list(Predictor = test_idx),
    num.threads = n_threads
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

# Fits fold 1 first to obtain theta_mode for warm-starting folds 2..K.
run_warm_cv_folds <- function(fold_ids, fit_fn, parallel = FALSE, max_workers = 4L) {
  f1 <- fit_fn(fold_ids[1L], NULL, TRUE)
  if (length(fold_ids) == 1L) {
    return(list(f1))
  }
  theta_warm <- f1$theta_mode
  rest_ids <- fold_ids[-1L]
  n_workers <- if (isTRUE(parallel) && .Platform$OS.type == "unix") {
    min(length(rest_ids), max(1L, min(max_workers, parallel::detectCores(logical = FALSE))))
  } else {
    1L
  }
  rest <- if (n_workers > 1L) {
    parallel::mclapply(
      rest_ids,
      \(f) fit_fn(f, theta_warm, FALSE),
      mc.cores = n_workers,
      mc.preschedule = FALSE
    )
  } else {
    lapply(rest_ids, \(f) fit_fn(f, theta_warm, FALSE))
  }
  c(list(f1), rest)
}

export_gnn_bundle <- function(bundle, regime, tmp_dir, meta) {
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
  sf_df <- bundle$sf
  df_raw <- sf::st_drop_geometry(sf_df)
  export_cols <- c(bundle$cont_covs, bundle$cat_covs)
  nodes_df <- tibble::tibble(
    id = sf_df$id,
    y = sf_df$y,
    E = sf_df$E,
    fold = bundle$folds[[regime]]
  ) |>
    dplyr::bind_cols(df_raw[, export_cols, drop = FALSE])
  utils::write.csv(nodes_df, file.path(tmp_dir, "nodes.csv"), row.names = FALSE)

  adj_t <- Matrix::summary(bundle$adj_queen)
  edge_df <- tibble::tibble(from = adj_t$i - 1L, to = adj_t$j - 1L) |>
    dplyr::filter(from < to)
  utils::write.csv(edge_df, file.path(tmp_dir, "edges.csv"), row.names = FALSE)

  jsonlite::write_json(meta, file.path(tmp_dir, "meta.json"), auto_unbox = TRUE, pretty = TRUE)
  invisible(tmp_dir)
}

read_gnn_predictions <- function(out_csv) {
  gnn_df <- utils::read.csv(out_csv) |> tibble::as_tibble()
  build_pred_tibble(
    id = gnn_df$id,
    fold = gnn_df$fold,
    y_obs = gnn_df$y_obs,
    e_obs = gnn_df$E_obs,
    mu_hat = gnn_df$mu_hat,
    rr_hat = gnn_df$rr_hat,
    lo95 = gnn_df$lo95,
    hi95 = gnn_df$hi95,
    exceed_125 = gnn_df$exceed_125,
    runtime_sec = gnn_df$runtime_sec,
    peak_ram_mb = gnn_df$peak_ram_mb,
    pred_loglik = gnn_df$pred_loglik,
    pred_rps = gnn_df$pred_rps,
    pit_u = gnn_df$pit_u,
    exceed_obs_125 = gnn_df$exceed_obs_125
  )
}
