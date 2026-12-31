# Script 03b: Pre-Modeling & Bayesian Design Sensitivity Audits
# Saves outputs/metrics/<dataset>_design_sensitivity.rds containing:
#   1. Area of Applicability (AOA) & Dissimilarity Index (DI) per spatial CV fold
#      (Meyer & Pebesma, 2021, Methods Ecol. Evol.; Roberts et al., 2017, Ecography)
#   2. BYM2 PC-Prior sensitivity grid: sigma_u in {0.5, 1.0, 2.0} x phi_med in {0.25, 0.50, 0.75}
#      (Riebler et al., 2016, SMMR; Simpson et al., 2017, Stat. Sci.)
#   3. Spatial weights & island-bridge sensitivity inside BYM2:
#      bridged W_queen vs. native unbridged W_queen (Freni-Sterrantino 2018 scaling) vs. W_knn6
#      (Duncan, White & Mengersen, 2017, Int. J. Health Geogr.)
#
# Usage:
#   Rscript R/03b_sensitivity_audits.R glasgow
#   Rscript R/03b_sensitivity_audits.R england --only-aoa     # fast local (<5s)
#   Rscript R/03b_sensitivity_audits.R england                # full grid (Kaggle ~4 min)

suppressPackageStartupMessages({
  library(sf)
  library(spdep)
  library(Matrix)
  library(dplyr)
  library(purrr)
  library(tibble)
  library(cli)
})

source("R/00_helpers.R")
init_benchmark_env()

# Meyer & Pebesma (2021) Dissimilarity Index (DI) & Area of Applicability (AOA)
# computed strictly on standardized continuous covariates inside each spatial fold.
compute_aoa_audit <- function(bundle) {
  cli::cli_h2("Area of Applicability (AOA / DI) Audit: {bundle$dataset}")
  sf_df <- bundle$sf
  df_raw <- sf::st_drop_geometry(sf_df)
  folds <- bundle$folds$spatial
  fold_ids <- sort(unique(folds))
  fold_labels <- if (bundle$dataset == "england") {
    levels(sf_df$region)
  } else {
    paste0("Block ", fold_ids)
  }

  nn1_euclid <- function(x_query, x_ref, exclude_self = FALSE, block_sz = 500L) {
    nq <- nrow(x_query)
    if (requireNamespace("FNN", quietly = TRUE)) {
      if (exclude_self) {
        return(as.numeric(FNN::get.knn(x_ref, k = 1L)$nn.dist[, 1L]))
      } else {
        return(as.numeric(FNN::get.knnx(x_ref, x_query, k = 1L)$nn.dist[, 1L]))
      }
    }
    r2_q <- rowSums(x_query^2)
    r2_r <- rowSums(x_ref^2)
    out <- numeric(nq)
    for (st in seq(1L, nq, by = block_sz)) {
      en <- min(st + block_sz - 1L, nq)
      d2 <- outer(r2_q[st:en], r2_r, "+") - 2 * tcrossprod(x_query[st:en, , drop = FALSE], x_ref)
      if (exclude_self) {
        for (r in seq_len(en - st + 1L)) {
          d2[r, st + r - 1L] <- Inf
        }
      }
      out[st:en] <- sqrt(pmax(apply(d2, 1L, min), 0))
    }
    out
  }

  area_rows <- list()
  fold_rows <- list()

  for (f in fold_ids) {
    tr <- which(folds != f)
    te <- which(folds == f)
    sc <- scale_train_test(df_raw, bundle$cont_covs, tr)
    x_tr <- as.matrix(sc$x_scaled[tr, , drop = FALSE])
    x_te <- as.matrix(sc$x_scaled[te, , drop = FALSE])

    # Average pairwise distance among training points (exact for N <= 1000, 1500-point subsample above).
    set.seed(BENCHMARK_SEED + f)
    sub_idx <- if (nrow(x_tr) > 1500L) sample.int(nrow(x_tr), 1500L) else seq_len(nrow(x_tr))
    d_bar <- mean(stats::dist(x_tr[sub_idx, , drop = FALSE]))

    d_tr_nn <- nn1_euclid(x_tr, x_tr, exclude_self = TRUE)
    d_te_nn <- nn1_euclid(x_te, x_tr, exclude_self = FALSE)

    di_tr <- d_tr_nn / d_bar
    di_te <- d_te_nn / d_bar

    # Meyer & Pebesma (2021) AOA threshold = Q3 + 1.5 * IQR of training-fold DI.
    q_tr <- stats::quantile(di_tr, probs = c(0.25, 0.75), names = FALSE)
    aoa_thresh <- q_tr[2L] + 1.5 * (q_tr[2L] - q_tr[1L])
    out_aoa <- di_te > aoa_thresh

    area_rows[[length(area_rows) + 1L]] <- tibble::tibble(
      id = sf_df$id[te],
      fold = f,
      fold_label = fold_labels[f],
      di = di_te,
      aoa_thresh = aoa_thresh,
      outside_aoa = out_aoa
    )
    fold_rows[[length(fold_rows) + 1L]] <- tibble::tibble(
      dataset = bundle$dataset,
      fold = f,
      fold_label = fold_labels[f],
      n_areas = length(te),
      di_mean = mean(di_te),
      di_median = stats::median(di_te),
      di_p95 = stats::quantile(di_te, 0.95, names = FALSE),
      aoa_thresh = aoa_thresh,
      pct_outside_aoa = 100 * mean(out_aoa)
    )
  }

  aoa_areas <- dplyr::bind_rows(area_rows) |> dplyr::arrange(match(id, sf_df$id))
  aoa_folds <- dplyr::bind_rows(fold_rows)

  # Correlate regional DI against model extrapolation error if deep diagnostics exist.
  dd_path <- file.path(PROJECT_ROOT, "outputs", "metrics", sprintf("%s_deep_diagnostics.rds", bundle$dataset))
  di_dev_cor <- NULL
  if (file.exists(dd_path)) {
    dd <- readRDS(dd_path)
    if (!is.null(dd$fold_breakdown) && nrow(dd$fold_breakdown) > 0L) {
      di_dev_cor <- dd$fold_breakdown |>
        dplyr::left_join(dplyr::select(aoa_folds, fold, di_mean, pct_outside_aoa), by = dplyr::join_by(fold)) |>
        dplyr::summarise(
          spearman_di_dev = stats::cor(di_mean, pois_deviance, method = "spearman"),
          pearson_di_dev = stats::cor(di_mean, pois_deviance),
          spearman_aoa_dev = stats::cor(pct_outside_aoa, pois_deviance, method = "spearman"),
          .by = model
        )
    }
  }

  print(aoa_folds)
  list(areas = aoa_areas, folds = aoa_folds, di_dev_cor = di_dev_cor)
}

build_full_cov_df <- function(bundle) {
  df_raw <- sf::st_drop_geometry(bundle$sf)
  sc <- scale_train_test(df_raw, bundle$cont_covs, seq_len(nrow(df_raw)))
  x_df <- sc$x_scaled
  if (length(bundle$cat_covs) > 0L) {
    for (cv in bundle$cat_covs) {
      x_df[[cv]] <- droplevels(as.factor(df_raw[[cv]]))
    }
  }
  x_df
}

hotspot_jaccard <- function(rr_a, rr_b, frac = 0.10) {
  k <- max(1L, as.integer(ceiling(length(rr_a) * frac)))
  top_a <- order(rr_a, decreasing = TRUE)[seq_len(k)]
  top_b <- order(rr_b, decreasing = TRUE)[seq_len(k)]
  length(intersect(top_a, top_b)) / length(union(top_a, top_b))
}

fit_bym2_sensitivity_single <- function(dat, cov_terms, graph_path, sigma_u = 1.0,
                                        phi_med = 0.5, theta_init = NULL, n_thr = "2:1") {
  fml <- stats::as.formula(paste0(
    "y ~ ", cov_terms,
    " + f(area_idx, model = 'bym2', graph = '", graph_path,
    "', scale.model = TRUE, constr = TRUE, adjust.for.con.comp = TRUE, ",
    "hyper = list(prec = list(prior = 'pc.prec', param = c(", sigma_u, ", 0.01)), ",
    "phi = list(prior = 'pc', param = c(", phi_med, ", 0.5))))"
  ))
  ctrl_mode <- if (!is.null(theta_init) && all(is.finite(theta_init))) {
    list(theta = theta_init, restart = TRUE)
  } else {
    list()
  }
  t0 <- proc.time()[["elapsed"]]
  fit <- INLA::inla(
    fml,
    family = "poisson",
    E = E,
    data = dat,
    inla.mode = "compact",
    num.threads = n_thr,
    control.mode = ctrl_mode,
    control.fixed = list(prec = 0.001, prec.intercept = 0.001),
    control.compute = list(
      dic = TRUE, waic = TRUE, cpo = TRUE, config = TRUE,
      return.marginals = FALSE, return.marginals.predictor = FALSE
    ),
    control.predictor = list(compute = TRUE, link = 1)
  )
  gcv5 <- INLA::inla.group.cv(fit, num.level.sets = 5L)
  dt <- proc.time()[["elapsed"]] - t0

  rr_hat <- as.numeric(fit$summary.fitted.values$mean)
  out <- list(
    dic = fit$dic$dic,
    waic = fit$waic$waic,
    cpo_ls = -mean(log(pmax(fit$cpo$cpo, 1e-12)), na.rm = TRUE),
    lgocv_m5 = -mean(log(pmax(gcv5$cv, 1e-12)), na.rm = TRUE),
    prec_mean = fit$summary.hyperpar$mean[1L],
    phi_mean = fit$summary.hyperpar$mean[2L],
    rr_mean = rr_hat,
    theta_mode = fit$mode$theta,
    runtime_sec = dt
  )
  rm(fit, gcv5)
  gc(verbose = FALSE)
  out
}

run_bym2_prior_and_weights_audit <- function(bundle) {
  if (!requireNamespace("INLA", quietly = TRUE)) {
    cli::cli_warn("Package 'INLA' not installed; skipping BYM2 prior/weights sensitivity.")
    return(list(prior_grid = NULL, weights_grid = NULL))
  }
  suppressPackageStartupMessages(library(INLA))

  sf_df <- bundle$sf
  n <- nrow(sf_df)
  n_thr <- if (n > 1000L) "2:1" else paste0(MAX_THREADS, ":1")
  x_df <- build_full_cov_df(bundle)
  dat <- x_df
  dat$y <- sf_df$y
  dat$E <- sf_df$E
  dat$area_idx <- sf_df$area_idx
  cov_terms <- paste(names(x_df), collapse = " + ")

  # Reference baseline: bridged Queen, sigma_u = 1.0, phi_med = 0.5
  cli::cli_h2("BYM2 PC-Prior Sensitivity Grid (3x3): {bundle$dataset}")
  ref <- fit_bym2_sensitivity_single(
    dat, cov_terms, bundle$inla_graph_path,
    sigma_u = 1.0, phi_med = 0.5, theta_init = NULL, n_thr = n_thr
  )
  theta_warm <- ref$theta_mode
  rr_ref <- ref$rr_mean

  grid <- expand.grid(sigma_u = c(0.5, 1.0, 2.0), phi_med = c(0.25, 0.50, 0.75))
  prior_rows <- list()

  for (i in seq_len(nrow(grid))) {
    su <- grid$sigma_u[i]
    pm <- grid$phi_med[i]
    res <- if (su == 1.0 && pm == 0.50) {
      ref
    } else {
      fit_bym2_sensitivity_single(
        dat, cov_terms, bundle$inla_graph_path,
        sigma_u = su, phi_med = pm, theta_init = theta_warm, n_thr = n_thr
      )
    }
    cli::cli_inform(
      "  PC-prior (sigma_u={su}, phi_med={pm}): DIC={round(res$dic,1)}, phi={round(res$phi_mean,3)}, r_RR={round(stats::cor(rr_ref, res$rr_mean),5)} ({round(res$runtime_sec,1)}s)"
    )
    prior_rows[[i]] <- tibble::tibble(
      dataset = bundle$dataset,
      sigma_u = su,
      phi_prior_med = pm,
      dic = res$dic,
      waic = res$waic,
      cpo_ls = res$cpo_ls,
      lgocv_m5 = res$lgocv_m5,
      post_prec = res$prec_mean,
      post_phi = res$phi_mean,
      rr_pearson_r = stats::cor(rr_ref, res$rr_mean),
      rr_max_abs_diff = max(abs(rr_ref - res$rr_mean)),
      hotspot_jacc10 = hotspot_jaccard(rr_ref, res$rr_mean, 0.10),
      runtime_sec = res$runtime_sec
    )
  }

  # Spatial weights & island-bridge sensitivity (Duncan et al., 2017)
  cli::cli_h2("BYM2 Spatial Weights & Island-Bridge Sensitivity: {bundle$dataset}")
  tmp_dir <- tempdir()
  unbridged_path <- file.path(tmp_dir, sprintf("%s_unbridged_queen.graph", bundle$dataset))
  knn6_path <- file.path(tmp_dir, sprintf("%s_knn6.graph", bundle$dataset))

  nb_raw <- spdep::poly2nb(sf_df, queen = TRUE)
  spdep::nb2INLA(unbridged_path, nb_raw)
  spdep::nb2INLA(knn6_path, bundle$nb_knn6)

  w_specs <- list(
    list(name = "Queen (bridged, baseline)", path = bundle$inla_graph_path, res = ref),
    list(name = "Queen (native unbridged)", path = unbridged_path, res = NULL),
    list(name = "Symmetric kNN-6", path = knn6_path, res = NULL)
  )
  w_rows <- list()
  for (j in seq_along(w_specs)) {
    sp <- w_specs[[j]]
    res <- if (!is.null(sp$res)) {
      sp$res
    } else {
      fit_bym2_sensitivity_single(
        dat, cov_terms, sp$path,
        sigma_u = 1.0, phi_med = 0.50, theta_init = theta_warm, n_thr = n_thr
      )
    }
    cli::cli_inform(
      "  Graph [{sp$name}]: DIC={round(res$dic,1)}, LGOCV(m=5)={round(res$lgocv_m5,4)}, r_RR={round(stats::cor(rr_ref, res$rr_mean),5)}, Jacc@10%={round(hotspot_jaccard(rr_ref, res$rr_mean, 0.10),3)}"
    )
    w_rows[[j]] <- tibble::tibble(
      dataset = bundle$dataset,
      graph_spec = sp$name,
      dic = res$dic,
      waic = res$waic,
      cpo_ls = res$cpo_ls,
      lgocv_m5 = res$lgocv_m5,
      post_prec = res$prec_mean,
      post_phi = res$phi_mean,
      rr_pearson_r = stats::cor(rr_ref, res$rr_mean),
      rr_max_abs_diff = max(abs(rr_ref - res$rr_mean)),
      hotspot_jacc10 = hotspot_jaccard(rr_ref, res$rr_mean, 0.10),
      runtime_sec = res$runtime_sec
    )
  }

  list(
    prior_grid = dplyr::bind_rows(prior_rows),
    weights_grid = dplyr::bind_rows(w_rows)
  )
}

args <- commandArgs(trailingOnly = TRUE)
dataset_name <- if (length(args) == 0L || startsWith(args[1L], "--")) "glasgow" else args[1L]
only_aoa <- "--only-aoa" %in% args

bundle <- readRDS(file.path(PROJECT_ROOT, "data", "processed", sprintf("%s_bundle.rds", dataset_name)))
out_path <- file.path(PROJECT_ROOT, "outputs", "metrics", sprintf("%s_design_sensitivity.rds", dataset_name))
existing <- if (file.exists(out_path)) readRDS(out_path) else list()

aoa_res <- compute_aoa_audit(bundle)
if (only_aoa) {
  out <- existing
  out$dataset <- dataset_name
  out$aoa <- aoa_res
} else {
  inla_res <- run_bym2_prior_and_weights_audit(bundle)
  out <- list(
    dataset = dataset_name,
    aoa = aoa_res,
    prior_grid = inla_res$prior_grid,
    weights_grid = inla_res$weights_grid
  )
}

saveRDS(out, out_path)
cli::cli_alert_success("Saved design sensitivity audit to {out_path}")
