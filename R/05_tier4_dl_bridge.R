# Script 05: Tier 4 — Dual-Graph Hybrid (R-INLA generic1) & Sparse Poisson-GCN
# Models:
#   - t4a_dualgraph : R-INLA Geographic BYM2 + Non-Euclidean Covariate k-NN
#                     Laplacian generic1 (Bamidele et al. 2026 fixed-binary trick)
#   - t4b_gcn       : CPU PyTorch sparse 2-layer residual Poisson-GCN via clean
#                     CSV/JSON subprocess exchange (inside .venv-dl/)

suppressPackageStartupMessages({
  library(sf)
  library(spdep)
  library(INLA)
  library(Matrix)
  library(RSpectra)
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

extract_inla_pp <- function(fit, e_test, test_idx, n_samp = 300L) {
  set.seed(BENCHMARK_SEED)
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
  y_pred_mat <- matrix(
    stats::rpois(length(mu_mat), lambda = pmax(mu_mat, 1e-8)),
    nrow = nrow(mu_mat), ncol = ncol(mu_mat)
  )
  out <- list(
    mu_hat = rowMeans(mu_mat),
    rr_hat = rowMeans(rr_mat),
    lo95 = apply(y_pred_mat, 1L, stats::quantile, probs = 0.025, names = FALSE),
    hi95 = apply(y_pred_mat, 1L, stats::quantile, probs = 0.975, names = FALSE),
    exceed_125 = rowMeans(rr_mat > 1.25)
  )
  rm(lp_mat, rr_mat, mu_mat, y_pred_mat)
  out
}

run_t4a_dualgraph <- function(bundle, regime) {
  cli::cli_h2("Tier 4A DualGraph-INLA ({regime}): {bundle$dataset}")
  sf_df <- bundle$sf
  folds <- bundle$folds[[regime]]
  fold_ids <- sort(unique(folds))
  preds <- list()
  beta_means <- numeric(length(fold_ids))

  for (idx_f in seq_along(fold_ids)) {
    f <- fold_ids[idx_f]
    train_idx <- which(folds != f)
    test_idx <- which(folds == f)
    t0 <- proc.time()[["elapsed"]]

    cov_obj <- build_t4_cov_df(bundle, train_idx)
    x_df <- cov_obj$x_df
    # Continuous covariates ONLY inside W_cov (strict identifiability rule).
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
      INLA::inla(
        fml,
        family = "poisson",
        E = E,
        data = dat,
        inla.mode = "compact",
        num.threads = if (nrow(sf_df) > 1000L) "2:1" else paste0(MAX_THREADS, ":1"),
        control.fixed = list(prec = 0.001, prec.intercept = 0.001),
        control.compute = list(config = TRUE, dic = TRUE, waic = TRUE),
        control.predictor = list(compute = TRUE, link = 1)
      ),
      error = function(e) {
        cli::cli_warn("  DualGraph compact INLA failed ({conditionMessage(e)}); retrying classic/gaussian+eb...")
        INLA::inla(
          fml,
          family = "poisson",
          E = E,
          data = dat,
          inla.mode = "classic",
          num.threads = if (nrow(sf_df) > 1000L) "2:1" else paste0(MAX_THREADS, ":1"),
          control.inla = list(strategy = "gaussian", int.strategy = "eb"),
          control.fixed = list(prec = 0.001, prec.intercept = 0.001),
          control.compute = list(config = TRUE, dic = TRUE, waic = TRUE),
          control.predictor = list(compute = TRUE, link = 1)
        )
      }
    )
    n_samp_cv <- if (nrow(sf_df) > 1000L) 300L else 500L
    pp <- extract_inla_pp(fit, sf_df$E[test_idx], test_idx, n_samp = n_samp_cv)
    dt <- proc.time()[["elapsed"]] - t0
    cli::cli_inform("  [{regime}] Fold {f}/{length(fold_ids)} DualGraph done in {round(dt, 1)}s (RSS={round(get_rss_mb(), 0)} MB)")

    beta_row <- grep("Beta for id_cov", rownames(fit$summary.hyperpar))
    if (length(beta_row) > 0L) {
      beta_means[idx_f] <- fit$summary.hyperpar$mean[beta_row[1L]]
    }

    preds[[idx_f]] <- build_pred_tibble(
      id = sf_df$id[test_idx], fold = f,
      y_obs = sf_df$y[test_idx], e_obs = sf_df$E[test_idx],
      mu_hat = pp$mu_hat, rr_hat = pp$rr_hat,
      lo95 = pp$lo95, hi95 = pp$hi95, exceed_125 = pp$exceed_125,
      runtime_sec = dt, peak_ram_mb = get_rss_mb()
    )
    rm(fit, c_obj, c_star)
    gc(verbose = FALSE)
  }

  cli::cli_inform("DualGraph mean posterior generic1 beta: {round(mean(beta_means), 3)}")
  save_predictions(dplyr::bind_rows(preds), bundle$dataset, regime, "t4a_dualgraph")
}

run_t4b_gcn <- function(bundle, regime) {
  py_bin <- file.path(PROJECT_ROOT, ".venv-dl", "bin", "python")
  if (!file.exists(py_bin)) {
    cli::cli_warn("Python venv missing at {py_bin}; skipping Tier 4B Poisson-GCN.")
    return(invisible(NULL))
  }
  cli::cli_h2("Tier 4B Sparse Poisson-GCN ({regime}): {bundle$dataset}")
  sf_df <- bundle$sf
  tmp_dir <- file.path(PROJECT_ROOT, "outputs", "predictions", sprintf("gcn_tmp_%s_%s", bundle$dataset, regime))
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)

  df_raw <- sf::st_drop_geometry(sf_df)
  feat_df <- df_raw[, bundle$cont_covs, drop = FALSE]
  if (length(bundle$cat_covs) > 0L) {
    mm_cat <- stats::model.matrix(
      stats::as.formula(paste0("~ ", paste(bundle$cat_covs, collapse = " + "), " - 1")),
      data = df_raw
    )
    feat_df <- dplyr::bind_cols(feat_df, tibble::as_tibble(mm_cat))
  }
  feat_cols <- names(feat_df)
  nodes_df <- tibble::tibble(
    id = sf_df$id,
    y = sf_df$y,
    E = sf_df$E,
    fold = bundle$folds[[regime]]
  ) |>
    dplyr::bind_cols(feat_df)
  utils::write.csv(nodes_df, file.path(tmp_dir, "nodes.csv"), row.names = FALSE)

  # Export undirected binary edges with 0-based indices for PyTorch.
  adj_t <- Matrix::summary(bundle$adj_queen)
  edge_df <- tibble::tibble(from = adj_t$i - 1L, to = adj_t$j - 1L) |>
    dplyr::filter(from < to)
  utils::write.csv(edge_df, file.path(tmp_dir, "edges.csv"), row.names = FALSE)

  meta <- list(
    feature_cols = feat_cols,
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
    peak_ram_mb = get_rss_mb()
  )
  save_predictions(pred_tbl, bundle$dataset, regime, "t4b_gcn")
  unlink(tmp_dir, recursive = TRUE)
  cli::cli_inform("Poisson-GCN ({regime}) total subprocess time: {round(dt_total, 2)}s")
}

args <- commandArgs(trailingOnly = TRUE)
dataset_name <- if (length(args) == 0L) "glasgow" else args[1L]
bundle <- readRDS(file.path(PROJECT_ROOT, "data", "processed", sprintf("%s_bundle.rds", dataset_name)))

run_t4a_dualgraph(bundle, "random")
run_t4a_dualgraph(bundle, "spatial")
run_t4b_gcn(bundle, "random")
run_t4b_gcn(bundle, "spatial")
cli::cli_alert_success("Tier 4 complete for {dataset_name}")
