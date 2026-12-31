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
  tmp_dir <- file.path(
    PROJECT_ROOT, "outputs", "predictions",
    sprintf("nbgat_tmp_%s_%s", bundle$dataset, regime)
  )
  meta <- list(
    cont_cols = as.list(bundle$cont_covs),
    cat_cols = as.list(bundle$cat_covs),
    hidden_dim = 16L,
    heads = 4L,
    dropout = 0.2,
    lr = 0.008,
    weight_decay = 1e-3
  )
  export_gnn_bundle(bundle, regime, tmp_dir, meta)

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

  save_predictions(read_gnn_predictions(out_csv), bundle$dataset, regime, "t4b_nb_gat")
  unlink(tmp_dir, recursive = TRUE)
  cli::cli_inform("NB-GATv2 ({regime}) total subprocess time: {round(dt_total, 2)}s")
}

args <- commandArgs(trailingOnly = TRUE)
dataset_name <- if (length(args) == 0L || startsWith(args[1L], "--")) "glasgow" else args[1L]
bundle <- readRDS(file.path(PROJECT_ROOT, "data", "processed", sprintf("%s_bundle.rds", dataset_name)))

run_t4b_nb_gat(bundle, "random")
run_t4b_nb_gat(bundle, "spatial")
cli::cli_alert_success("NB-GATv2 bridge complete for {dataset_name}")
