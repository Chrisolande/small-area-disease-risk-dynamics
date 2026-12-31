# Shared helpers for Quarto report chapters (dynamic artifact loading, formal tests, and tables).

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(purrr)
  library(jsonlite)
  library(gt)
  library(DT)
  library(scales)
})

PROJ_ROOT <- if (file.exists("data/processed/weights_audit.json")) {
  normalizePath(".", mustWork = TRUE)
} else if (file.exists("../data/processed/weights_audit.json")) {
  normalizePath("..", mustWork = TRUE)
} else {
  normalizePath("/home/olande/Documents/GitHub/spatial-disease-benchmark", mustWork = TRUE)
}

MODEL_LABELS <- c(
  "t1_glm"            = "Poisson GLM",
  "t1_sar"            = "Spatial Lag (SAR)",
  "t1_sem"            = "Spatial Error (SEM)",
  "t2_bym2"           = "BYM2 (R-INLA)",
  "t2_leroux"         = "Leroux CAR (MCMC)",
  "t2_pspline_gam"    = "2D P-Spline GAM",
  "t2_rw2_smooth"     = "RW2 Smooth Surface",
  "t3_xgb_raw"        = "XGBoost (covariates only)",
  "t3_xgb_spatial"    = "Spatial XGBoost",
  "t3_rf_spatial"     = "Spatial Random Forest",
  "t3_spar_forest_r1" = "SPAR-Forest (1-pass)",
  "t3_spar_forest"    = "SPAR-Forest",
  "t3_xgb_bym2"       = "XGB-BYM2",
  "t4a_dualgraph"     = "Dual-Graph BYM2",
  "t4a_gatv2_bym2"    = "GATv2-BYM2",
  "t4a_geoknn_ctrl"   = "Geo-kNN BYM2 Control",
  "t4b_gcn"           = "Poisson GCN",
  "t4b_nb_gat"        = "NB-GATv2",
  "t5_eq3_pool"       = "3-Model Log-Linear Pool"
)

FAMILY_LABELS <- c(
  "Tier 1" = "Econometrics",
  "Tier 2" = "Bayesian / GAM",
  "Tier 3" = "Spatial ML & Hybrid",
  "Tier 4A" = "Dual-Graph",
  "Tier 4B" = "Graph Neural Net",
  "Tier 5" = "Pooled Ensemble"
)

pretty_model <- function(m) {
  out <- MODEL_LABELS[m]
  ifelse(is.na(out), m, unname(out))
}

pretty_family <- function(f) {
  out <- FAMILY_LABELS[f]
  ifelse(is.na(out), f, unname(out))
}

load_audit <- function() {
  jsonlite::read_json(
    file.path(PROJ_ROOT, "data", "processed", "weights_audit.json"),
    simplifyVector = FALSE
  )
}

safe_read_rds <- function(rel_path) {
  full <- file.path(PROJ_ROOT, rel_path)
  if (file.exists(full)) readRDS(full) else NULL
}

fig_rel <- function(filename, in_chapter = TRUE) {
  prefix <- if (in_chapter) "../outputs/figures/" else "outputs/figures/"
  paste0(prefix, filename)
}

has_fig <- function(filename) {
  file.exists(file.path(PROJ_ROOT, "outputs", "figures", filename))
}

style_gt_pub <- function(gt_tbl, title = NULL, subtitle = NULL) {
  out <- gt_tbl
  if (!is.null(title)) {
    out <- out |> gt::tab_header(title = title, subtitle = subtitle)
  }
  out |>
    gt::opt_row_striping() |>
    gt::tab_options(
      table.font.size = gt::px(13),
      heading.title.font.size = gt::px(15),
      heading.title.font.weight = "bold",
      heading.subtitle.font.size = gt::px(12),
      column_labels.font.weight = "bold",
      column_labels.border.bottom.color = "#1B365D",
      column_labels.border.bottom.width = gt::px(2),
      table.width = gt::pct(100),
      data_row.padding = gt::px(5)
    )
}

render_scorecard_gt <- function(scores, regime_filter = "spatial", title = NULL, subtitle = NULL) {
  df <- scores |>
    dplyr::filter(regime == regime_filter) |>
    dplyr::arrange(pois_deviance)

  has_wis <- "wis95" %in% names(df)
  has_conf <- "miw95_conf" %in% names(df)

  tbl <- df |>
    dplyr::transmute(
      Model = pretty_model(model),
      Family = pretty_family(tier),
      Deviance = pois_deviance,
      RMSE = count_rmse,
      `RR wRMSE` = rr_w_rmse,
      `P@10% (EB)` = hs_eb_p10,
      `Moran I (Q)` = resid_moran_q,
      `Cov95` = cov95,
      WIS95 = if (has_wis) wis95 else NA_real_,
      `MIW95 (Conf)` = if (has_conf) miw95_conf else miw95,
      `Time (s)` = total_runtime_sec
    )

  tbl |>
    gt::gt() |>
    gt::fmt_number(columns = c(Deviance, `Moran I (Q)`, WIS95), decimals = 3) |>
    gt::fmt_number(columns = c(RMSE, `RR wRMSE`, `MIW95 (Conf)`), decimals = 2) |>
    gt::fmt_number(columns = `Time (s)`, decimals = 1) |>
    gt::fmt_percent(columns = c(`P@10% (EB)`, Cov95), decimals = 1) |>
    gt::sub_missing(missing_text = "-") |>
    gt::data_color(
      columns = Deviance,
      palette = c("#008080", "#F8FAFC", "#D95F02")
    ) |>
    style_gt_pub(title = title, subtitle = subtitle)
}

render_paired_tests_gt <- function(paired_tbl, dataset_filter, regime_filter = NULL, title = NULL, subtitle = NULL) {
  df <- paired_tbl |>
    dplyr::filter(dataset == dataset_filter)
  if (!is.null(regime_filter)) {
    df <- df |> dplyr::filter(regime == regime_filter)
  }
  df |>
    dplyr::transmute(
      Comparison = comparison,
      Regime = tools::toTitleCase(regime),
      `From Dev.` = dev_from,
      `To Dev.` = dev_to,
      `Delta Dev.` = delta_dev,
      `95% Boot CI` = sprintf("[%.3f, %.3f]", boot_lo, boot_hi),
      `p-value` = ifelse(p_value < 0.001, "< 0.001", sprintf("%.3f", p_value))
    ) |>
    gt::gt() |>
    gt::fmt_number(columns = c(`From Dev.`, `To Dev.`, `Delta Dev.`), decimals = 3) |>
    style_gt_pub(title = title, subtitle = subtitle)
}
