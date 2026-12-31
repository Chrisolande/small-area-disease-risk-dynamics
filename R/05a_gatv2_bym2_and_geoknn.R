# Script 05a: Tier 4A Attention-Weighted GATv2-BYM2 & Geo-kNN BYM2 Control
# Commits both previously untracked Tier 4A pipelines with fast METIS + EB +
# warm-started parallel Stage-2 R-INLA (cutting England Stage 2 from ~11 min/fold
# to ~1.5-2.5 min/fold):
#   - t4a_gatv2_bym2  : Stage-1 PyTorch GATv2 attention export (T4 GPU / CPU)
#                       -> Stage-2 R-INLA BYM2 + attention Laplacian generic1
#   - t4a_geoknn_ctrl : Geographic k=5-NN Laplacian control (tests whether extra
#                       non-planar edges alone explain Dual-Graph behavior)
#
# CLI flags:
#   --only-gatv2   : run t4a_gatv2_bym2 only
#   --only-geoknn  : run t4a_geoknn_ctrl only

suppressPackageStartupMessages({
  library(sf)
  library(spdep)
  library(INLA)
  library(Matrix)
  library(RSpectra)
  library(parallel)
  library(jsonlite)
  library(dplyr)
  library(purrr)
  library(cli)
})

source("R/00_helpers.R")
init_benchmark_env()

build_t4a_cov_df <- function(bundle, train_idx) {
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

build_weighted_cstar <- function(edges_df, n) {
  # Symmetrize directed attention weights W_sym = 0.5 * (W + W^T), zero diagonal.
  w_dir <- Matrix::sparseMatrix(
    i = as.integer(edges_df$from) + 1L,
    j = as.integer(edges_df$to) + 1L,
    x = as.numeric(edges_df$weight),
    dims = c(n, n)
  )
  w_sym <- methods::as(0.5 * (w_dir + Matrix::t(w_dir)), "dgCMatrix")
  Matrix::diag(w_sym) <- 0
  deg <- Matrix::rowSums(w_sym)
  lap <- Matrix::Diagonal(n, x = deg) - w_sym
  med_deg <- stats::median(deg[deg > 0])
  c_sym <- methods::as(0.5 * (lap + Matrix::t(lap)) / med_deg, "dgCMatrix")
  lam_max <- RSpectra::eigs_sym(c_sym, k = 1L, which = "LA")$values[1L]
  methods::as(Matrix::Diagonal(n, x = lam_max) - c_sym, "dgCMatrix")
}

extract_stage2_pp <- function(fit, y_test, e_test, test_idx, n_samp = 300L, seed_val = BENCHMARK_SEED) {
  set.seed(seed_val)
  samps <- INLA::inla.posterior.sample(
    n_samp, fit, selection = list(Predictor = test_idx), num.threads = "1:1"
  )
  lp_mat <- vapply(samps, \(s) as.numeric(s$latent[, 1L]), FUN.VALUE = numeric(length(test_idx)))
  rm(samps)
  rr_mat <- exp(lp_mat)
  mu_mat <- rr_mat * e_test
  set.seed(seed_val + 11L)
  y_pred_mat <- matrix(stats::rpois(length(mu_mat), lambda = pmax(mu_mat, 1e-8)),
                       nrow = nrow(mu_mat), ncol = ncol(mu_mat))
  ps <- compute_count_proper_scores_draws(
    y_obs = y_test, e_obs = e_test,
    mu_draws = mu_mat, y_pred_mat = y_pred_mat,
    theta_nb = NULL, seed_val = seed_val
  )
  out <- list(
    mu_hat = rowMeans(mu_mat), rr_hat = rowMeans(rr_mat),
    lo95 = apply(y_pred_mat, 1L, stats::quantile, probs = 0.025, names = FALSE),
    hi95 = apply(y_pred_mat, 1L, stats::quantile, probs = 0.975, names = FALSE),
    exceed_125 = rowMeans(rr_mat > 1.25),
    pred_loglik = ps$pred_loglik, pred_rps = ps$pred_rps,
    pit_u = ps$pit_u, exceed_obs_125 = ps$exceed_obs_125
  )
  rm(lp_mat, rr_mat, mu_mat, y_pred_mat)
  out
}

run_t4a_gatv2_bym2 <- function(bundle, regime) {
  py_bin <- file.path(PROJECT_ROOT, ".venv-dl", "bin", "python")
  if (!file.exists(py_bin)) py_bin <- Sys.which("python3")
  if (!nzchar(py_bin)) cli::cli_abort("No Python interpreter found for Stage-1 GATv2.")

  cli::cli_h2("Tier 4A GATv2-BYM2 — Fast METIS/EB Stage 2 ({regime}): {bundle$dataset}")
  sf_df <- bundle$sf
  folds <- bundle$folds[[regime]]
  fold_ids <- sort(unique(folds))
  n <- nrow(sf_df)

  tmp_dir <- file.path(PROJECT_ROOT, "outputs", "predictions", sprintf("gatv2_s1_%s_%s", bundle$dataset, regime))
  attn_dir <- file.path(tmp_dir, "attn_out")
  dir.create(attn_dir, recursive = TRUE, showWarnings = FALSE)

  # Export nodes & per-fold train-standardized continuous-covariate k=5 NN edges
  df_raw <- sf::st_drop_geometry(sf_df)
  export_cols <- c(bundle$cont_covs, bundle$cat_covs)
  nodes_df <- tibble::tibble(id = sf_df$id, y = sf_df$y, E = sf_df$E, fold = folds) |>
    dplyr::bind_cols(df_raw[, export_cols, drop = FALSE])
  utils::write.csv(nodes_df, file.path(tmp_dir, "nodes.csv"), row.names = FALSE)

  for (f in fold_ids) {
    train_idx <- which(folds != f)
    cov_obj <- build_t4a_cov_df(bundle, train_idx)
    c_obj <- build_cov_cstar(cov_obj$x_cont_std, k_feat = 5L)
    es <- Matrix::summary(c_obj$w_sym)
    e_df <- tibble::tibble(from = es$i - 1L, to = es$j - 1L) |> dplyr::filter(from < to)
    utils::write.csv(e_df, file.path(tmp_dir, sprintf("cov_edges_fold_%02d.csv", f)), row.names = FALSE)
  }

  meta <- list(
    cont_cols = as.list(bundle$cont_covs),
    cat_cols = as.list(bundle$cat_covs),
    hidden_dim = 16L, heads = 4L, dropout = 0.2, lr = 0.008, weight_decay = 1e-3
  )
  jsonlite::write_json(meta, file.path(tmp_dir, "meta.json"), auto_unbox = TRUE, pretty = TRUE)

  # Stage 1: PyTorch GATv2 attention export (GPU if available)
  status <- system2(
    py_bin,
    args = c(
      file.path(PROJECT_ROOT, "python", "nb_gatv2.py"),
      "--mode", "export_attn",
      "--input-dir", tmp_dir,
      "--output-dir", attn_dir,
      "--regime", regime,
      "--mc-passes", "100",
      "--max-epochs", "400"
    )
  )
  if (status != 0L) cli::cli_abort("Stage-1 GATv2 export_attn failed with status {status}.")
  s1_timings <- jsonlite::read_json(file.path(attn_dir, "stage1_timings.json"), simplifyVector = TRUE)

  # Stage 2: Fast METIS + EB + warm-started parallel R-INLA BYM2 + generic1(C_attn*)
  int_strat_cv <- if (n > 1000L) "eb" else "auto"

  fit_one_s2 <- function(f, theta_init = NULL, n_thr = "1:1") {
    train_idx <- which(folds != f)
    test_idx <- which(folds == f)
    t0 <- proc.time()[["elapsed"]]

    cov_obj <- build_t4a_cov_df(bundle, train_idx)
    x_df <- cov_obj$x_df
    attn_edges <- utils::read.csv(file.path(attn_dir, sprintf("attn_edges_fold_%02d.csv", f)))
    c_star <- build_weighted_cstar(attn_edges, n)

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
        int_strategy = int_strat_cv, strategy = "adaptive", n_threads = n_thr
      ),
      error = function(e) {
        cli::cli_warn("  GATv2-BYM2 Fold {f} compact/adaptive failed ({conditionMessage(e)}); gaussian+eb fallback...")
        fit_inla_cv_fast(
          fml = fml, dat = dat, theta_init = NULL,
          need_config = TRUE, non_planar = TRUE,
          int_strategy = "eb", strategy = "gaussian", n_threads = "1:1"
        )
      }
    )

    n_samp_cv <- if (n > 1000L) 300L else 500L
    pp <- extract_stage2_pp(fit, sf_df$y[test_idx], sf_df$E[test_idx], test_idx,
                            n_samp = n_samp_cv, seed_val = BENCHMARK_SEED + f)
    dt_s2 <- proc.time()[["elapsed"]] - t0
    dt_s1 <- as.numeric(s1_timings[[as.character(f)]])
    beta_row <- grep("Beta for id_cov", rownames(fit$summary.hyperpar))
    beta_m <- if (length(beta_row) > 0L) fit$summary.hyperpar$mean[beta_row[1L]] else NA_real_
    th_mode <- fit$mode$theta

    rm(fit, c_star)
    gc(verbose = FALSE)
    list(
      pred = build_pred_tibble(
        id = sf_df$id[test_idx], fold = f,
        y_obs = sf_df$y[test_idx], e_obs = sf_df$E[test_idx],
        mu_hat = pp$mu_hat, rr_hat = pp$rr_hat,
        lo95 = pp$lo95, hi95 = pp$hi95, exceed_125 = pp$exceed_125,
        runtime_sec = dt_s1 + dt_s2, peak_ram_mb = get_rss_mb(),
        pred_loglik = pp$pred_loglik, pred_rps = pp$pred_rps,
        pit_u = pp$pit_u, exceed_obs_125 = pp$exceed_obs_125
      ),
      theta_mode = th_mode,
      beta_mean = beta_m,
      dt_s1 = dt_s1,
      dt_s2 = dt_s2
    )
  }

  f1 <- fit_one_s2(fold_ids[1L], theta_init = NULL, n_thr = if (n > 1000L) "2:1" else paste0(MAX_THREADS, ":1"))
  theta_warm <- f1$theta_mode
  cli::cli_inform("  [{regime}] GATv2-BYM2 Fold 1/{length(fold_ids)} Stage2={round(f1$dt_s2,1)}s (Stage1={round(f1$dt_s1,1)}s)")

  n_workers <- if (n > 1000L && .Platform$OS.type == "unix") {
    min(length(fold_ids) - 1L, max(1L, min(4L, parallel::detectCores(logical = FALSE))))
  } else {
    1L
  }
  if (n_workers > 1L) {
    cli::cli_inform("  Running remaining {length(fold_ids) - 1L} Stage-2 folds across {n_workers} workers...")
    rest <- parallel::mclapply(
      fold_ids[-1L],
      \(f) fit_one_s2(f, theta_init = theta_warm, n_thr = "1:1"),
      mc.cores = n_workers,
      mc.preschedule = FALSE
    )
  } else {
    rest <- lapply(fold_ids[-1L], \(f) {
      r <- fit_one_s2(f, theta_init = theta_warm, n_thr = if (n > 1000L) "2:1" else paste0(MAX_THREADS, ":1"))
      cli::cli_inform("  [{regime}] GATv2-BYM2 Fold {f}/{length(fold_ids)} Stage2={round(r$dt_s2,1)}s")
      r
    })
  }

  all_res <- c(list(f1), rest)
  save_predictions(dplyr::bind_rows(purrr::map(all_res, "pred")), bundle$dataset, regime, "t4a_gatv2_bym2")
  saveRDS(
    list(
      dataset = bundle$dataset, regime = regime,
      stage1_sec_total = sum(purrr::map_dbl(all_res, "dt_s1")),
      stage2_sec_total = sum(purrr::map_dbl(all_res, "dt_s2")),
      mean_beta = mean(purrr::map_dbl(all_res, "beta_mean"), na.rm = TRUE)
    ),
    file.path(PROJECT_ROOT, "outputs", "metrics", sprintf("%s_%s_gatv2_diag.rds", bundle$dataset, regime))
  )
  unlink(tmp_dir, recursive = TRUE)
}

run_t4a_geoknn_ctrl <- function(bundle, regime) {
  cli::cli_h2("Tier 4A Geo-kNN Control ({regime}): {bundle$dataset}")
  sf_df <- bundle$sf
  folds <- bundle$folds[[regime]]
  fold_ids <- sort(unique(folds))
  n <- nrow(sf_df)
  c_star <- build_cov_cstar(scale(bundle$coords), k_feat = 5L)$c_star
  int_strat_cv <- if (n > 1000L) "eb" else "auto"

  fit_one_gk <- function(f, theta_init = NULL, n_thr = "1:1") {
    train_idx <- which(folds != f)
    test_idx <- which(folds == f)
    t0 <- proc.time()[["elapsed"]]
    x_df <- build_t4a_cov_df(bundle, train_idx)$x_df

    dat <- x_df
    dat$y <- sf_df$y
    dat$y[test_idx] <- NA_real_
    dat$E <- sf_df$E
    dat$id_geo <- sf_df$area_idx
    dat$id_cov <- sf_df$area_idx

    fml <- stats::as.formula(paste0(
      "y ~ ", paste(names(x_df), collapse = " + "),
      " + f(id_geo, model = 'bym2', graph = '", bundle$inla_graph_path,
      "', scale.model = TRUE, constr = TRUE, hyper = list(prec = list(prior = 'pc.prec', param = c(1, 0.01)), phi = list(prior = 'pc', param = c(0.5, 0.5))))",
      " + f(id_cov, model = 'generic1', Cmatrix = c_star, constr = TRUE, hyper = list(prec = list(prior = 'loggamma', param = c(1, 1)), beta = list(prior = 'gaussian', param = c(0, 10))))"
    ))
    fit <- fit_inla_cv_fast(
      fml = fml, dat = dat, theta_init = theta_init,
      need_config = TRUE, non_planar = TRUE,
      int_strategy = int_strat_cv, strategy = "adaptive", n_threads = n_thr
    )
    pp <- extract_stage2_pp(fit, sf_df$y[test_idx], sf_df$E[test_idx], test_idx,
                            n_samp = if (n > 1000L) 300L else 500L, seed_val = BENCHMARK_SEED + f)
    dt <- proc.time()[["elapsed"]] - t0
    th_mode <- fit$mode$theta
    rm(fit)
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
      theta_mode = th_mode, dt = dt
    )
  }

  f1 <- fit_one_gk(fold_ids[1L], theta_init = NULL, n_thr = paste0(MAX_THREADS, ":1"))
  rest <- lapply(fold_ids[-1L], \(f) fit_one_gk(f, theta_init = f1$theta_mode, n_thr = paste0(MAX_THREADS, ":1")))
  all_res <- c(list(f1), rest)
  save_predictions(dplyr::bind_rows(purrr::map(all_res, "pred")), bundle$dataset, regime, "t4a_geoknn_ctrl")
}

args <- commandArgs(trailingOnly = TRUE)
dataset_name <- if (length(args) == 0L || startsWith(args[1L], "--")) "glasgow" else args[1L]
only_gat <- "--only-gatv2" %in% args
only_gk <- "--only-geoknn" %in% args
bundle <- readRDS(file.path(PROJECT_ROOT, "data", "processed", sprintf("%s_bundle.rds", dataset_name)))

for (rg in c("random", "spatial")) {
  if (!only_gk) run_t4a_gatv2_bym2(bundle, rg)
  if (!only_gat && nrow(bundle$sf) <= 500L) run_t4a_geoknn_ctrl(bundle, rg)
}
cli::cli_alert_success("Tier 4A GATv2-BYM2 / Geo-kNN complete for {dataset_name}")
