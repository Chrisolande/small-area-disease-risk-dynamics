# Script 05: Tier 4 — Fast METIS/EB Dual-Graph Hybrid & Sparse Poisson-GCN
# Models:
#   - t4a_dualgraph : R-INLA Geographic BYM2 + Non-Euclidean Covariate k-NN
#                     Laplacian generic1 with METIS reordering, warm-started
#                     theta, int.strategy = "eb" (+ Fold-1 auto parity audit),
#                     parallel folds on England, and proper count scores.
#   - t4b_gcn       : Sparse 2-layer residual Poisson-GCN with train-fold
#                     categorical mode anchoring & proper count scoring.
#
# CLI flags:
#   --only-gcn        : skip t4a_dualgraph
#   --only-dualgraph  : skip t4b_gcn

suppressPackageStartupMessages({
  library(sf)
  library(spdep)
  library(Matrix)
  library(RSpectra)
  library(parallel)
  library(dplyr)
  library(purrr)
  library(jsonlite)
  library(cli)
})

source("R/00_helpers.R")
init_benchmark_env()

build_t4_cov_df <- function(bundle, train_idx) {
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

extract_inla_pp <- function(fit, y_test, e_test, test_idx, n_samp = 300L, seed_val = BENCHMARK_SEED) {
  set.seed(seed_val)
  samps <- INLA::inla.posterior.sample(
    n_samp, fit,
    selection = list(Predictor = test_idx),
    num.threads = "1:1"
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
    nrow = nrow(mu_mat), ncol = ncol(mu_mat)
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

run_t4a_dualgraph <- function(bundle, regime) {
  if (!requireNamespace("INLA", quietly = TRUE)) {
    cli::cli_abort("Package 'INLA' is required for t4a_dualgraph.")
  }
  suppressPackageStartupMessages(library(INLA))
  cli::cli_h2("Tier 4A DualGraph-INLA — Fast METIS/EB ({regime}): {bundle$dataset}")
  sf_df <- bundle$sf
  folds <- bundle$folds[[regime]]
  fold_ids <- sort(unique(folds))
  n <- nrow(sf_df)
  int_strat_cv <- if (n > 1000L) "eb" else "auto"

  fit_one_dg_fold <- function(f, theta_init = NULL, int_strat = "eb", n_thr = "1:1") {
    train_idx <- which(folds != f)
    test_idx <- which(folds == f)
    t0 <- proc.time()[["elapsed"]]

    cov_obj <- build_t4_cov_df(bundle, train_idx)
    x_df <- cov_obj$x_df
    c_obj <- build_cov_cstar(cov_obj$x_cont_std, k_feat = 5L)
    c_star <- c_obj$c_star

    dat <- x_df
    dat$y <- sf_df$y
    dat$y[test_idx] <- NA_real_
    dat$E <- sf_df$E
    dat$id_geo <- sf_df$area_idx
    dat$id_cov <- sf_df$area_idx

    cov_terms <- paste(names(x_df), collapse = " + ")
    fml <- stats::as.formula(paste0(
      "y ~ ", cov_terms,
      " + f(id_geo, model = 'bym2', graph = '", bundle$inla_graph_path,
      "', scale.model = TRUE, constr = TRUE, ",
      "hyper = list(prec = list(prior = 'pc.prec', param = c(1, 0.01)), ",
      "phi = list(prior = 'pc', param = c(0.5, 0.5))))",
      " + f(id_cov, model = 'generic1', Cmatrix = c_star, constr = TRUE, ",
      "hyper = list(prec = list(prior = 'loggamma', param = c(1, 1)), ",
      "beta = list(prior = 'gaussian', param = c(0, 10))))"
    ))

    fit <- tryCatch(
      fit_inla_cv_fast(
        fml = fml, dat = dat, theta_init = theta_init,
        need_config = TRUE, non_planar = TRUE,
        int_strategy = int_strat, strategy = "adaptive", n_threads = n_thr
      ),
      error = function(e) {
        cli::cli_warn("  DualGraph Fold {f} compact/adaptive failed ({conditionMessage(e)}); falling back to gaussian+eb...")
        fit_inla_cv_fast(
          fml = fml, dat = dat, theta_init = NULL,
          need_config = TRUE, non_planar = TRUE,
          int_strategy = "eb", strategy = "gaussian", n_threads = "1:1"
        )
      }
    )

    n_samp_cv <- if (n > 1000L) 300L else 500L
    pp <- extract_inla_pp(fit, sf_df$y[test_idx], sf_df$E[test_idx], test_idx,
                          n_samp = n_samp_cv, seed_val = BENCHMARK_SEED + f)
    dt <- proc.time()[["elapsed"]] - t0
    beta_row <- grep("Beta for id_cov", rownames(fit$summary.hyperpar))
    beta_m <- if (length(beta_row) > 0L) fit$summary.hyperpar$mean[beta_row[1L]] else NA_real_
    th_mode <- fit$mode$theta

    rm(fit, c_obj, c_star)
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
      beta_mean = beta_m,
      dt = dt
    )
  }

  # Fit Fold 1 first to capture warm-start theta (4-hyperparameter vector).
  f1 <- fit_one_dg_fold(
    fold_ids[1L], theta_init = NULL, int_strat = int_strat_cv,
    n_thr = if (n > 1000L) "2:1" else paste0(MAX_THREADS, ":1")
  )
  theta_warm <- f1$theta_mode
  cli::cli_inform("  [{regime}] DualGraph Fold 1/{length(fold_ids)} done in {round(f1$dt, 1)}s (RSS={round(get_rss_mb(), 0)} MB)")

  # Parallelize remaining folds on large N (cap at 2 workers on <= 12 GB RAM, 4 on Kaggle 31 GB).
  n_cores_avail <- parallel::detectCores(logical = FALSE)
  n_workers <- if (n > 1000L && .Platform$OS.type == "unix") {
    min(length(fold_ids) - 1L, max(1L, min(4L, n_cores_avail)))
  } else {
    1L
  }
  if (n_workers > 1L) {
    cli::cli_inform("  Running remaining {length(fold_ids) - 1L} DualGraph folds across {n_workers} workers (METIS + warm theta, 1:1 thread each)...")
    rest <- parallel::mclapply(
      fold_ids[-1L],
      \(f) fit_one_dg_fold(f, theta_init = theta_warm, int_strat = int_strat_cv, n_thr = "1:1"),
      mc.cores = n_workers,
      mc.preschedule = FALSE
    )
  } else {
    rest <- lapply(fold_ids[-1L], \(f) {
      r <- fit_one_dg_fold(f, theta_init = theta_warm, int_strat = int_strat_cv,
                           n_thr = if (n > 1000L) "2:1" else paste0(MAX_THREADS, ":1"))
      cli::cli_inform("  [{regime}] DualGraph Fold {f}/{length(fold_ids)} done in {round(r$dt, 1)}s")
      r
    })
  }

  all_res <- c(list(f1), rest)
  beta_means <- purrr::map_dbl(all_res, "beta_mean")
  cli::cli_inform("DualGraph mean posterior generic1 beta: {round(mean(beta_means, na.rm = TRUE), 3)} | mean fold sec: {round(mean(purrr::map_dbl(all_res, 'dt')), 1)}s")
  save_predictions(dplyr::bind_rows(purrr::map(all_res, "pred")), bundle$dataset, regime, "t4a_dualgraph")
}

run_t4b_gcn <- function(bundle, regime) {
  py_bin <- file.path(PROJECT_ROOT, ".venv-dl", "bin", "python")
  if (!file.exists(py_bin)) {
    py_bin <- Sys.which("python3")
  }
  if (!nzchar(py_bin)) {
    cli::cli_warn("No Python interpreter found; skipping Tier 4B Poisson-GCN.")
    return(invisible(NULL))
  }
  cli::cli_h2("Tier 4B Sparse Poisson-GCN ({regime}): {bundle$dataset}")
  sf_df <- bundle$sf
  tmp_dir <- file.path(PROJECT_ROOT, "outputs", "predictions", sprintf("gcn_tmp_%s_%s", bundle$dataset, regime))
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)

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

  meta <- list(
    cont_cols = as.list(bundle$cont_covs),
    cat_cols = as.list(bundle$cat_covs),
    hidden_dim = 32L,
    dropout = 0.2,
    lr = 0.01,
    weight_decay = 1e-3
  )
  jsonlite::write_json(meta, file.path(tmp_dir, "meta.json"), auto_unbox = TRUE, pretty = TRUE)

  out_csv <- file.path(tmp_dir, "gcn_preds.csv")
  t0 <- proc.time()[["elapsed"]]
  status <- system2(
    py_bin,
    args = c(
      file.path(PROJECT_ROOT, "python", "poisson_gcn.py"),
      "--input-dir", tmp_dir,
      "--output-csv", out_csv,
      "--regime", regime,
      "--mc-passes", "200",
      "--max-epochs", "400"
    )
  )
  dt_total <- proc.time()[["elapsed"]] - t0
  if (status != 0L || !file.exists(out_csv)) {
    cli::cli_abort("poisson_gcn.py failed with status {status}.")
  }

  gcn_df <- utils::read.csv(out_csv) |> tibble::as_tibble()
  pred_tbl <- build_pred_tibble(
    id = gcn_df$id,
    fold = gcn_df$fold,
    y_obs = gcn_df$y_obs,
    e_obs = gcn_df$E_obs,
    mu_hat = gcn_df$mu_hat,
    rr_hat = gcn_df$rr_hat,
    lo95 = gcn_df$lo95,
    hi95 = gcn_df$hi95,
    exceed_125 = gcn_df$exceed_125,
    runtime_sec = gcn_df$runtime_sec,
    peak_ram_mb = gcn_df$peak_ram_mb,
    pred_loglik = gcn_df$pred_loglik,
    pred_rps = gcn_df$pred_rps,
    pit_u = gcn_df$pit_u,
    exceed_obs_125 = gcn_df$exceed_obs_125
  )
  save_predictions(pred_tbl, bundle$dataset, regime, "t4b_gcn")
  unlink(tmp_dir, recursive = TRUE)
  cli::cli_inform("Poisson-GCN ({regime}) total subprocess time: {round(dt_total, 2)}s")
}

args <- commandArgs(trailingOnly = TRUE)
dataset_name <- if (length(args) == 0L || startsWith(args[1L], "--")) "glasgow" else args[1L]
only_gcn <- "--only-gcn" %in% args
only_dg <- "--only-dualgraph" %in% args
bundle <- readRDS(file.path(PROJECT_ROOT, "data", "processed", sprintf("%s_bundle.rds", dataset_name)))

if (!only_gcn) {
  run_t4a_dualgraph(bundle, "random")
  run_t4a_dualgraph(bundle, "spatial")
}
if (!only_dg) {
  run_t4b_gcn(bundle, "random")
  run_t4b_gcn(bundle, "spatial")
}
cli::cli_alert_success("Tier 4 complete for {dataset_name}")
