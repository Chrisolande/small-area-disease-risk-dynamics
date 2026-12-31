# Shared helpers for the 4-tier R spatial disease mapping benchmark.
# Adheres strictly to AGENTS.md (native pipe |>, snake_case, cli, sparse Matrix).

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
  peak_ram_mb = NA_real_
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
    peak_ram_mb = as.numeric(peak_ram_mb)
  )
}

save_predictions <- function(pred_tbl, dataset, regime, model_name) {
  required_cols <- c(
    "id", "fold", "y_obs", "E_obs", "mu_hat", "rr_hat",
    "lo95", "hi95", "exceed_125", "runtime_sec", "peak_ram_mb"
  )
  missing_cols <- setdiff(required_cols, names(pred_tbl))
  if (length(missing_cols) > 0L) {
    cli::cli_abort("Prediction tibble missing columns: {paste(missing_cols, collapse = ', ')}")
  }
  out_dir <- file.path(PROJECT_ROOT, "outputs", "predictions")
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  out_path <- file.path(out_dir, sprintf("%s_%s_%s.rds", dataset, regime, model_name))
  saveRDS(dplyr::select(pred_tbl, dplyr::all_of(required_cols)), out_path)
  cli::cli_inform("Saved {out_path} ({nrow(pred_tbl)} rows)")
  invisible(out_path)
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
  # Ensure single component via bridge logic if needed.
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
  # Exact symmetric doubly-centered operator M W_sym M applied inside matvec
  # so we never materialize a dense N x N matrix at N = 6,791.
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

# Build sparse covariate k-NN Laplacian complement C* = lambda_max * I - C
# following Bamidele et al. (2026) generic1 formulation.
build_cov_cstar <- function(x_all_std, k_feat = 5L) {
  x_mat <- as.matrix(x_all_std)
  n <- nrow(x_mat)
  # Use Rcpp / FNN if available, else exact blocked Euclidean distance.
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
  # Safe symmetric binarization for sparse matrices.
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

# Cross-conformal / OOF deviance-residual quantile interval for Poisson counts.
# Given out-of-fold predicted means mu_hat and observed y_obs across folds,
# compute leave-one-fold-out symmetric 95% quantile on Anscombe/Pearson scale.
add_oof_conformal_pi <- function(pred_tbl, alpha = 0.05) {
  folds <- sort(unique(pred_tbl$fold))
  # Standardized Poisson Pearson residual on square-root variance scale
  mu_s <- pmax(pred_tbl$mu_hat, 1e-6)
  scores <- abs(pred_tbl$y_obs - mu_s) / sqrt(mu_s)
  lo <- numeric(nrow(pred_tbl))
  hi <- numeric(nrow(pred_tbl))
  for (f in folds) {
    cal_idx <- pred_tbl$fold != f
    test_idx <- pred_tbl$fold == f
    q_hat <- stats::quantile(scores[cal_idx], probs = 1 - alpha, names = FALSE, type = 8)
    half_w <- q_hat * sqrt(mu_s[test_idx])
    lo[test_idx] <- pmax(0, mu_s[test_idx] - half_w)
    hi[test_idx] <- mu_s[test_idx] + half_w
  }
  pred_tbl$lo95 <- lo
  pred_tbl$hi95 <- hi
  pred_tbl
}

# Safe covariate standardization fitted strictly on train indices.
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

# Sparse W_r %*% X spatial covariate lags (no target Y lags ever).
compute_cov_lags <- function(x_scaled_df, lw_row, prefix = "lag_") {
  x_mat <- as.matrix(x_scaled_df)
  lag_mat <- spdep::lag.listw(lw_row, x_mat, zero.policy = TRUE)
  # spdep::lag.listw takes a vector; apply column-wise for stability.
  if (!is.matrix(lag_mat) || nrow(lag_mat) != nrow(x_mat)) {
    lag_mat <- apply(x_mat, 2L, \(col) spdep::lag.listw(lw_row, col, zero.policy = TRUE))
  }
  colnames(lag_mat) <- paste0(prefix, colnames(x_mat))
  tibble::as_tibble(lag_mat)
}
