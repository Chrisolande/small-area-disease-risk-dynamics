# Shared helpers for Quarto report chapters: dynamic artifact loading,
# inline prose stat formatters (prevents prose/table drift), and gt tables.

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(purrr)
  library(jsonlite)
  library(gt)
  library(scales)
})

PROJ_ROOT <- if (file.exists("data/processed/weights_audit.json")) {
  normalizePath(".", mustWork = TRUE)
} else if (file.exists("../data/processed/weights_audit.json")) {
  normalizePath("..", mustWork = TRUE)
} else {
  stop("Cannot locate project root (data/processed/weights_audit.json not found). Run from repo root or chapters/.")
}

source(file.path(PROJ_ROOT, "R", "plot_theme.R"))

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

# Dynamic inline prose helpers (guarantees zero drift between text and scorecards)
sc_val <- function(scores, reg, mod, col, digits = 3, pct = FALSE) {
  v <- scores[[col]][scores$regime == reg & scores$model == mod]
  if (length(v) == 0L || !is.finite(v[1L])) return("-")
  if (pct) sprintf(paste0("%.", digits, "f%%"), 100 * v[1L]) else sprintf(paste0("%.", digits, "f"), v[1L])
}

fmt_p <- function(p) {
  ifelse(!is.finite(p), "-", ifelse(p < 0.001, "< 0.001", sprintf("%.3f", p)))
}

test_row <- function(paired_tbl, ds, reg, mod_from, mod_to) {
  paired_tbl |>
    dplyr::filter(dataset == ds, regime == reg, model_from == mod_from, model_to == mod_to) |>
    dplyr::slice(1L)
}

style_gt_pub <- function(gt_tbl, title = NULL, subtitle = NULL) {
  out <- gt_tbl
  if (!is.null(title)) {
    out <- out |> gt::tab_header(title = title, subtitle = subtitle)
  }
  out |>
    gt::opt_row_striping() |>
    gt::tab_options(
      table.font.size = gt::px(12.5),
      heading.title.font.size = gt::px(15),
      heading.title.font.weight = "bold",
      heading.subtitle.font.size = gt::px(11.5),
      column_labels.font.weight = "bold",
      column_labels.border.bottom.color = "#1B365D",
      column_labels.border.bottom.width = gt::px(2),
      table.width = gt::pct(100),
      data_row.padding = gt::px(4.5)
    )
}

render_scorecard_gt <- function(scores, regime_filter = "spatial", title = NULL, subtitle = NULL) {
  df <- scores |>
    dplyr::filter(regime == regime_filter) |>
    dplyr::arrange(pois_deviance)

  has_ll  <- "pred_logscore" %in% names(df)
  has_rps <- "mean_rps" %in% names(df)
  has_wis <- "wis95" %in% names(df)
  has_conf <- "miw95_conf" %in% names(df)

  tbl <- df |>
    dplyr::transmute(
      Model = pretty_model(model),
      Family = pretty_family(tier),
      Deviance = pois_deviance,
      `Log-Score` = if (has_ll) pred_logscore else NA_real_,
      RPS = if (has_rps) mean_rps else NA_real_,
      RMSE = count_rmse,
      `Moran I` = resid_moran_q,
      `Cov95 (Raw)` = cov95,
      WIS95 = if (has_wis) wis95 else NA_real_,
      `MIW95 (NB-Conf)` = if (has_conf) miw95_conf else miw95,
      `Time (s)` = total_runtime_sec
    )

  tbl |>
    gt::gt() |>
    gt::fmt_number(columns = c(Deviance, `Log-Score`, `Moran I`, WIS95), decimals = 3) |>
    gt::fmt_number(columns = c(RPS, RMSE, `MIW95 (NB-Conf)`), decimals = 2) |>
    gt::fmt_number(columns = `Time (s)`, decimals = 1) |>
    gt::fmt_percent(columns = `Cov95 (Raw)`, decimals = 1) |>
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
      `From` = dev_from,
      `To` = dev_to,
      `Delta` = delta_dev,
      `95% Block-Boot CI` = sprintf("[%.3f, %.3f]", boot_lo, boot_hi),
      `p (Block)` = fmt_p(p_value),
      `p (HAC 50km)` = if ("p_hac_mid" %in% names(df)) fmt_p(p_hac_mid) else "-",
      `p (FDR)` = if ("p_fdr" %in% names(df)) fmt_p(p_fdr) else "-",
      `Folds Won` = if ("folds_won" %in% names(df)) sprintf("%d / %d", folds_won, folds_total) else "-"
    ) |>
    gt::gt() |>
    gt::fmt_number(columns = c(`From`, `To`, `Delta`), decimals = 3) |>
    style_gt_pub(title = title, subtitle = subtitle)
}
