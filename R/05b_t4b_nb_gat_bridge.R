# Script 05b: Tier 4B R-to-Python Bridge for Negative-Binomial GATv2 (t4b_nb_gat)
# Calls python/nb_gatv2.py --mode nb_gat with train-fold categorical anchoring
# and returns exact NB proper count scores (pred_loglik, pred_rps, pit_u, exceed_obs_125).

suppressPackageStartupMessages({
  library(sf)
  library(Matrix)
  library(dplyr)
  library(jsonlite)
  library(cli)
})

source("R/00_helpers.R")
init_benchmark_env()

run_t4b_nb_gat <- function(bundle, regime, mc_passes = 200L, max_epochs = 400L) {
  py_bin <- file.path(PROJECT_ROOT, ".venv-dl", "bin", "python")
  if (!file.exists(py_bin)) py_bin <- Sys.which("python3")
  if (!nzchar(py_bin)) cli::cli_abort("No Python interpreter found for nb_gatv2.py.")

  cli::cli_h2("Tier 4B NB-GATv2 ({regime}): {bundle$dataset}")
  sf_df <- bundle$sf
  tmp_dir <- file.path(
    PROJECT_ROOT, "outputs", "predictions",
    sprintf("nbgat_tmp_%s_%s", bundle$dataset, regime)
  )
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
    hidden_dim = 16L,
    heads = 4L,
    dropout = 0.2,
    lr = 0.008,
    weight_decay = 1e-3
  )
  jsonlite::write_json(meta, file.path(tmp_dir, "meta.json"), auto_unbox = TRUE, pretty = TRUE)

  out_csv <- file.path(tmp_dir, "nb_gat_preds.csv")
  t0 <- proc.time()[["elapsed"]]
  status <- system2(
    py_bin,
    args = c(
      file.path(PROJECT_ROOT, "python", "nb_gatv2.py"),
      "--mode", "nb_gat",
      "--input-dir", tmp_dir,
      "--output-csv", out_csv,
      "--regime", regime,
      "--mc-passes", as.character(mc_passes),
      "--max-epochs", as.character(max_epochs)
    )
  )
  dt_total <- proc.time()[["elapsed"]] - t0
  if (status != 0L || !file.exists(out_csv)) {
    cli::cli_abort("nb_gatv2.py failed with status {status}.")
  }

  gat_df <- utils::read.csv(out_csv) |> tibble::as_tibble()
  pred_tbl <- build_pred_tibble(
    id = gat_df$id,
    fold = gat_df$fold,
    y_obs = gat_df$y_obs,
    e_obs = gat_df$E_obs,
    mu_hat = gat_df$mu_hat,
    rr_hat = gat_df$rr_hat,
    lo95 = gat_df$lo95,
    hi95 = gat_df$hi95,
    exceed_125 = gat_df$exceed_125,
    runtime_sec = gat_df$runtime_sec,
    peak_ram_mb = gat_df$peak_ram_mb,
    pred_loglik = gat_df$pred_loglik,
    pred_rps = gat_df$pred_rps,
    pit_u = gat_df$pit_u,
    exceed_obs_125 = gat_df$exceed_obs_125
  )
  save_predictions(pred_tbl, bundle$dataset, regime, "t4b_nb_gat")
  unlink(tmp_dir, recursive = TRUE)
  cli::cli_inform("NB-GATv2 ({regime}) total subprocess time: {round(dt_total, 2)}s")
}

args <- commandArgs(trailingOnly = TRUE)
dataset_name <- if (length(args) == 0L || startsWith(args[1L], "--")) "glasgow" else args[1L]
bundle <- readRDS(file.path(PROJECT_ROOT, "data", "processed", sprintf("%s_bundle.rds", dataset_name)))

run_t4b_nb_gat(bundle, "random")
run_t4b_nb_gat(bundle, "spatial")
cli::cli_alert_success("NB-GATv2 bridge complete for {dataset_name}")
