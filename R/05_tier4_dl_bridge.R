# Script 05: Tier 4: Fast METIS/EB Dual-Graph Hybrid & Sparse Poisson-GCN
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

run_t4a_dualgraph <- function(bundle, regime) {
  if (!requireNamespace("INLA", quietly = TRUE)) {
    cli::cli_abort("Package 'INLA' is required for t4a_dualgraph.")
  }
  suppressPackageStartupMessages(library(INLA))
  cli::cli_h2("Tier 4A DualGraph-INLA (Fast METIS/EB, {regime}): {bundle$dataset}")
  sf_df <- bundle$sf
  folds <- bundle$folds[[regime]]
  fold_ids <- sort(unique(folds))
  n <- nrow(sf_df)
  int_strat_cv <- if (n > 1000L) "eb" else "auto"

  fit_one_dg_fold <- function(f, theta_init = NULL, int_strat = "eb", n_thr = "1:1") {
    train_idx <- which(folds != f)
    test_idx <- which(folds == f)
    t0 <- proc.time()[["elapsed"]]

    cov_obj <- prepare_fold_covariates(bundle, train_idx)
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
      " + ", bym2_term(bundle$inla_graph_path, id_col = "id_geo"),
      " + ", generic1_term("c_star", id_col = "id_cov")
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
    pp <- sample_inla_predictions(fit, sf_df$y[test_idx], sf_df$E[test_idx], test_idx,
                                  n_samp = n_samp_cv, seed_val = BENCHMARK_SEED + f, n_threads = "1:1")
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

  all_res <- run_warm_cv_folds(
    fold_ids,
    fit_fn = \(f, theta_warm, is_first) {
      n_thr <- if (n > 1000L) {
        if (is_first) "2:1" else "1:1"
      } else {
        paste0(MAX_THREADS, ":1")
      }
      r <- fit_one_dg_fold(f, theta_init = theta_warm, int_strat = int_strat_cv, n_thr = n_thr)
      cli::cli_inform("  [{regime}] DualGraph Fold {f}/{length(fold_ids)} done in {round(r$dt, 1)}s")
      r
    },
    parallel = (n > 1000L),
    max_workers = 4L
  )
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
  tmp_dir <- file.path(PROJECT_ROOT, "outputs", "predictions", sprintf("gcn_tmp_%s_%s", bundle$dataset, regime))
  meta <- list(
    cont_cols = as.list(bundle$cont_covs),
    cat_cols = as.list(bundle$cat_covs),
    hidden_dim = 32L,
    dropout = 0.2,
    lr = 0.01,
    weight_decay = 1e-3
  )
  export_gnn_bundle(bundle, regime, tmp_dir, meta)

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

  save_predictions(read_gnn_predictions(out_csv), bundle$dataset, regime, "t4b_gcn")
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
