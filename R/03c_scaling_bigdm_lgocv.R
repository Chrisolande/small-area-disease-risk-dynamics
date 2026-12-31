# Script 03c: Reproducible Scaling, Partitioned bigDM & Shared-Reference LGOCV Audits
# Reproduces the three standalone England/London diagnostic artifacts:
#   1. outputs/metrics/london_leroux_scaling.rds  (Sun et al., 2023; N = 983 INLA vs CARBayes)
#   2. outputs/metrics/england_bigdm_regions.rds  (Urdangarin et al., 2024; 9-region k=1 overlap BYM2)
#   3. outputs/metrics/england_lgocv_audit.rds    (Adin et al., 2024; shared-reference LGOCV)
#
# Usage:
#   Rscript R/03c_scaling_bigdm_lgocv.R [--london] [--bigdm] [--lgocv]   (default: all)

suppressPackageStartupMessages({
  library(sf)
  library(spdep)
  library(INLA)
  library(Matrix)
  library(dplyr)
  library(purrr)
  library(tibble)
  library(cli)
})

source("R/00_helpers.R")
init_benchmark_env()

build_full_x <- function(sf_sub, cont_covs, cat_covs) {
  df_raw <- sf::st_drop_geometry(sf_sub)
  sc <- scale_train_test(df_raw, cont_covs, seq_len(nrow(df_raw)))
  x_df <- sc$x_scaled
  for (cv in cat_covs) {
    fac <- droplevels(as.factor(df_raw[[cv]]))
    if (nlevels(fac) >= 2L) x_df[[cv]] <- fac
  }
  x_df
}

run_london_mcmc_scaling <- function(bundle) {
  if (!requireNamespace("CARBayes", quietly = TRUE)) {
    cli::cli_warn("CARBayes not installed; skipping London MCMC scaling audit.")
    return(invisible(NULL))
  }
  suppressPackageStartupMessages(library(CARBayes))
  cli::cli_h2("London MSOA (N = 983) R-INLA vs. CARBayes MCMC Scaling Audit")

  lon_idx <- which(bundle$sf$region == "London")
  sf_lon <- bundle$sf[lon_idx, ] |> dplyr::mutate(area_idx = dplyr::row_number())
  coords_lon <- bundle$coords[lon_idx, , drop = FALSE]
  nb_lon <- build_connected_queen_nb(sf_lon, coords_lon)
  w_bin <- as.matrix(nb_to_sparse_adj(nb_lon))
  g_path <- file.path(tempdir(), "london_queen.graph")
  spdep::nb2INLA(g_path, nb_lon)

  x_df <- build_full_x(sf_lon, bundle$cont_covs, bundle$cat_covs)
  cov_terms <- paste(names(x_df), collapse = " + ")

  # 1. R-INLA BYM2 (compact)
  dat_inla <- x_df
  dat_inla$y <- sf_lon$y
  dat_inla$E <- sf_lon$E
  dat_inla$area_idx <- sf_lon$area_idx
  fml_inla <- stats::as.formula(paste0(
    "y ~ ", cov_terms,
    " + f(area_idx, model = 'bym2', graph = '", g_path,
    "', scale.model = TRUE, constr = TRUE, ",
    "hyper = list(prec = list(prior = 'pc.prec', param = c(1, 0.01)), ",
    "phi = list(prior = 'pc', param = c(0.5, 0.5))))"
  ))
  t0 <- proc.time()[["elapsed"]]
  fit_inla <- INLA::inla(
    fml_inla, family = "poisson", E = E, data = dat_inla,
    inla.mode = "compact", num.threads = "2:1",
    control.fixed = list(prec = 0.001, prec.intercept = 0.001),
    control.compute = list(dic = TRUE, waic = TRUE),
    control.predictor = list(compute = TRUE, link = 1)
  )
  inla_sec <- proc.time()[["elapsed"]] - t0
  inla_ram <- get_rss_mb()
  rr_inla <- as.numeric(fit_inla$summary.fitted.values$mean)

  # 2. CARBayes Leroux MCMC (2 chains)
  cb_df <- x_df
  cb_df$y <- sf_lon$y
  cb_df$log_e <- log(sf_lon$E)
  fml_cb <- stats::as.formula(paste0("y ~ ", cov_terms, " + offset(log_e)"))

  t0 <- proc.time()[["elapsed"]]
  set.seed(BENCHMARK_SEED)
  c1 <- CARBayes::S.CARleroux(fml_cb, data = cb_df, family = "poisson", W = w_bin,
                              burnin = 20000L, n.sample = 120000L, thin = 10L, verbose = FALSE)
  cb_1_sec <- proc.time()[["elapsed"]] - t0
  set.seed(BENCHMARK_SEED + 100L)
  c2 <- CARBayes::S.CARleroux(fml_cb, data = cb_df, family = "poisson", W = w_bin,
                              burnin = 20000L, n.sample = 120000L, thin = 10L, verbose = FALSE)
  cb_2_sec <- proc.time()[["elapsed"]] - t0
  cb_ram <- get_rss_mb()

  rr_cb <- colMeans(c1$samples$fitted) / sf_lon$E
  rhat <- coda::gelman.diag(coda::mcmc.list(c1$samples$beta, c2$samples$beta), multivariate = FALSE)$psrf[, 1L]

  out <- list(
    n_london = nrow(sf_lon),
    inla_sec = inla_sec,
    inla_ram_mb = inla_ram,
    inla_dic = fit_inla$dic$dic,
    inla_waic = fit_inla$waic$waic,
    carbayes_1chain_sec = cb_1_sec,
    carbayes_2chain_sec = cb_2_sec,
    carbayes_ram_mb = cb_ram,
    carbayes_dic = unname(c1$modelfit[["DIC"]]),
    carbayes_waic = unname(c1$modelfit[["WAIC"]]),
    speedup_1chain = cb_1_sec / inla_sec,
    rr_pearson_r = stats::cor(rr_inla, rr_cb),
    max_rhat_beta = max(rhat)
  )
  out_path <- file.path(PROJECT_ROOT, "outputs", "metrics", "london_leroux_scaling.rds")
  saveRDS(out, out_path)
  cli::cli_alert_success("Saved {out_path} (speedup={round(out$speedup_1chain,1)}x, r={round(out$rr_pearson_r,4)})")
}

run_bigdm_regions <- function(bundle) {
  cli::cli_h2("Partitioned Regional BYM2 (bigDM, k = 1 Queen border overlap)")
  sf_en <- bundle$sf
  regions <- levels(sf_en$region)
  n_all <- nrow(sf_en)
  reg_rows <- list()
  rr_out <- numeric(n_all)
  t_tot0 <- proc.time()[["elapsed"]]

  for (r_nm in regions) {
    core_idx <- which(sf_en$region == r_nm)
    nbr_idx <- unique(unlist(bundle$nb_queen[core_idx]))
    sub_idx <- sort(unique(c(core_idx, nbr_idx[nbr_idx > 0L])))
    sf_sub <- sf_en[sub_idx, ]
    coords_sub <- bundle$coords[sub_idx, , drop = FALSE]
    nb_sub <- build_connected_queen_nb(sf_sub, coords_sub)
    g_sub <- file.path(tempdir(), sprintf("bigdm_%s.graph", gsub("[^A-Za-z0-9]", "_", r_nm)))
    spdep::nb2INLA(g_sub, nb_sub)

    x_sub <- build_full_x(sf_sub, bundle$cont_covs, bundle$cat_covs)
    dat <- x_sub
    dat$y <- sf_sub$y
    dat$E <- sf_sub$E
    dat$area_idx <- seq_len(nrow(sf_sub))
    fml <- stats::as.formula(paste0(
      "y ~ ", paste(names(x_sub), collapse = " + "),
      " + f(area_idx, model = 'bym2', graph = '", g_sub,
      "', scale.model = TRUE, constr = TRUE, ",
      "hyper = list(prec = list(prior = 'pc.prec', param = c(1, 0.01)), ",
      "phi = list(prior = 'pc', param = c(0.5, 0.5))))"
    ))
    t0 <- proc.time()[["elapsed"]]
    fit <- INLA::inla(
      fml, family = "poisson", E = E, data = dat,
      inla.mode = "compact", num.threads = "2:1",
      control.fixed = list(prec = 0.001, prec.intercept = 0.001),
      control.compute = list(dic = TRUE, waic = TRUE, return.marginals = FALSE),
      control.predictor = list(compute = TRUE, link = 1)
    )
    dt <- proc.time()[["elapsed"]] - t0

    core_pos <- match(core_idx, sub_idx)
    rr_out[core_idx] <- fit$summary.fitted.values$mean[core_pos]
    prec_m <- fit$summary.hyperpar$mean[1L]
    phi_m <- fit$summary.hyperpar$mean[2L]
    reg_rows[[length(reg_rows) + 1L]] <- tibble::tibble(
      region = r_nm,
      n_core = length(core_idx),
      n_with_overlap = length(sub_idx),
      spatial_sd = 1 / sqrt(prec_m),
      phi_mixing = phi_m,
      dic = fit$dic$dic,
      waic = fit$waic$waic,
      runtime_sec = dt
    )
    cli::cli_inform("  Region {r_nm} (n={length(core_idx)}+{length(sub_idx)-length(core_idx)}): SD={round(1/sqrt(prec_m),3)}, phi={round(phi_m,3)} ({round(dt,1)}s)")
    rm(fit)
    gc(verbose = FALSE)
  }

  out <- list(
    region_summary = dplyr::bind_rows(reg_rows),
    rr_mean = rr_out,
    total_runtime_sec = proc.time()[["elapsed"]] - t_tot0,
    peak_ram_mb = get_rss_mb()
  )
  out_path <- file.path(PROJECT_ROOT, "outputs", "metrics", "england_bigdm_regions.rds")
  saveRDS(out, out_path)
  cli::cli_alert_success("Saved {out_path} ({round(out$total_runtime_sec, 1)}s total)")
}

run_shared_lgocv_audit <- function(bundle) {
  cli::cli_h2("Shared-Reference LGOCV Audit on England (Adin et al., 2024)")
  ref_bym2 <- readRDS(file.path(PROJECT_ROOT, "outputs", "metrics", "england_bym2_full.rds"))
  sf_en <- bundle$sf
  x_df <- build_full_x(sf_en, bundle$cont_covs, bundle$cat_covs)
  cov_terms <- paste(names(x_df), collapse = " + ")

  dat <- x_df
  dat$y <- sf_en$y
  dat$E <- sf_en$E
  dat$id_geo <- sf_en$area_idx
  dat$id_cov <- sf_en$area_idx
  dat$east_bin <- as.integer(cut(sf_en$easting, breaks = 30L))
  dat$north_bin <- as.integer(cut(sf_en$northing, breaks = 30L))

  c_star <- build_cov_cstar(x_df[, bundle$cont_covs, drop = FALSE], k_feat = 5L)$c_star

  eval_model <- function(m_name, fml, non_planar = FALSE) {
    fit <- INLA::inla(
      fml, family = "poisson", E = E, data = dat,
      inla.mode = "compact", num.threads = "2:1",
      control.inla = list(reordering = if (non_planar) "metis" else "auto"),
      control.fixed = list(prec = 0.001, prec.intercept = 0.001),
      control.compute = list(dic = TRUE, waic = TRUE, cpo = TRUE, config = TRUE,
                             return.marginals = FALSE, return.marginals.predictor = FALSE),
      control.predictor = list(compute = TRUE, link = 1)
    )
    g3 <- INLA::inla.group.cv(fit, groups = ref_bym2$groups_m3)
    g5 <- INLA::inla.group.cv(fit, groups = ref_bym2$groups_m5)
    g10 <- INLA::inla.group.cv(fit, groups = ref_bym2$groups_m10)
    res <- tibble::tibble(
      model = m_name,
      dic = fit$dic$dic,
      waic = fit$waic$waic,
      cpo_ls = -mean(log(pmax(fit$cpo$cpo, 1e-12)), na.rm = TRUE),
      lgocv_m3 = -mean(log(pmax(g3$cv, 1e-12)), na.rm = TRUE),
      lgocv_m5 = -mean(log(pmax(g5$cv, 1e-12)), na.rm = TRUE),
      lgocv_m10 = -mean(log(pmax(g10$cv, 1e-12)), na.rm = TRUE)
    )
    rm(fit, g3, g5, g10)
    gc(verbose = FALSE)
    res
  }

  fml_dg <- stats::as.formula(paste0(
    "y ~ ", cov_terms,
    " + f(id_geo, model = 'bym2', graph = '", bundle$inla_graph_path,
    "', scale.model = TRUE, constr = TRUE, hyper = list(prec = list(prior = 'pc.prec', param = c(1, 0.01)), phi = list(prior = 'pc', param = c(0.5, 0.5))))",
    " + f(id_cov, model = 'generic1', Cmatrix = c_star, constr = TRUE, hyper = list(prec = list(prior = 'loggamma', param = c(1, 1)), beta = list(prior = 'gaussian', param = c(0, 10))))"
  ))
  fml_rw2 <- stats::as.formula(paste0(
    "y ~ ", cov_terms,
    " + f(east_bin, model = 'rw2', scale.model = TRUE) + f(north_bin, model = 'rw2', scale.model = TRUE)",
    " + f(id_geo, model = 'iid', hyper = list(prec = list(prior = 'pc.prec', param = c(1, 0.01))))"
  ))

  bym2_row <- tibble::tibble(
    model = "t2_bym2", dic = ref_bym2$dic, waic = ref_bym2$waic,
    cpo_ls = ref_bym2$cpo_ls, lgocv_m3 = ref_bym2$lgocv_ls_m3,
    lgocv_m5 = ref_bym2$lgocv_ls_m5, lgocv_m10 = ref_bym2$lgocv_ls_m10
  )
  out_tbl <- dplyr::bind_rows(
    bym2_row,
    eval_model("t4a_dualgraph", fml_dg, non_planar = TRUE),
    eval_model("t2_rw2_smooth", fml_rw2, non_planar = FALSE)
  )
  out_path <- file.path(PROJECT_ROOT, "outputs", "metrics", "england_lgocv_audit.rds")
  saveRDS(out_tbl, out_path)
  cli::cli_alert_success("Saved {out_path}")
  print(out_tbl)
}

args <- commandArgs(trailingOnly = TRUE)
run_all <- length(args) == 0L
bundle_en <- readRDS(file.path(PROJECT_ROOT, "data", "processed", "england_bundle.rds"))

if (run_all || "--london" %in% args) run_london_mcmc_scaling(bundle_en)
if (run_all || "--bigdm" %in% args) run_bigdm_regions(bundle_en)
if (run_all || "--lgocv" %in% args) run_shared_lgocv_audit(bundle_en)
