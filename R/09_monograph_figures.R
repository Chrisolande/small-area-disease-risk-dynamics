# Script 09: Monograph-Grade Supplementary Figures (300 DPI PNG + Vector SVG)
# Complements R/07_publication_figures.R with deep diagnostic plates modeled on
# the Australian Rainfall Dynamics monograph standard:
#   - fig7_qq_ppc        : RQR Q-Q uniformity (Poisson vs NegBin vs BYM2) + PPC
#   - fig8_roc_exceedance: Exceedance P(RR > 1.25) ROC curves (with AUC & Brier)
#   - fig9_fold_heatmap  : Spatial Block / Leave-Region-Out deviance failure map
#   - fig10_coef_forest  : Fixed-effects forest plot (OLS vs SAR vs GLM vs NB vs BYM2)
#   - cross_dataset_summary (when called with "cross")

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(ggplot2)
  library(patchwork)
  library(RColorBrewer)
  library(scales)
  library(ragg)
  library(svglite)
  library(cli)
})

source("R/00_helpers.R")
source("R/plot_theme.R")

make_dataset_monograph_figs <- function(dataset_name) {
  cli::cli_h2("Generating monograph diagnostic figures: {dataset_name}")
  dd <- readRDS(file.path(PROJECT_ROOT, "outputs", "metrics", sprintf("%s_deep_diagnostics.rds", dataset_name)))
  fig_dir <- file.path(PROJECT_ROOT, "outputs", "figures")
  dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)
  ds_title <- if (dataset_name == "glasgow") {
    "Greater Glasgow Respiratory Hospitalizations (2010, N = 271)"
  } else {
    "England MSOA COVID-19 Wave 1 Mortality (2020, N = 6,791)"
  }

  # 1. FIG 7: Out-of-Fold Spatial CV PIT Q-Q (apples-to-apples across all 3 models)
  use_oof <- !is.null(dd$oof_pit_tbl) && all(c("t1_glm", "t1_nb_glm", "t2_bym2") %in% dd$oof_pit_tbl$model)
  if (use_oof) {
    qq_df <- dd$oof_pit_tbl |>
      dplyr::filter(model %in% c("t1_glm", "t1_nb_glm", "t2_bym2")) |>
      dplyr::mutate(
        model = factor(model,
          levels = c("t1_glm", "t1_nb_glm", "t2_bym2"),
          labels = c("Poisson GLM (OOF)", "NegBin GLM (OOF)", "BYM2 (OOF)")
        )
      ) |>
      dplyr::group_by(model) |>
      dplyr::arrange(pit_u, .by_group = TRUE) |>
      dplyr::mutate(theo = (dplyr::row_number() - 0.5) / dplyr::n()) |>
      dplyr::slice(unique(round(seq(1, dplyr::n(), length.out = min(400L, dplyr::n()))))) |>
      dplyr::ungroup() |>
      dplyr::rename(rqr = pit_u)

    disp_note <- dd$oof_pit_summary |>
      dplyr::filter(model %in% c("t1_glm", "t1_nb_glm", "t2_bym2")) |>
      dplyr::mutate(
        model = factor(model,
          levels = c("t1_glm", "t1_nb_glm", "t2_bym2"),
          labels = c("Poisson GLM (OOF)", "NegBin GLM (OOF)", "BYM2 (OOF)")
        ),
        lab = sprintf("PIT SD = %.3f\n(Ideal = 0.289)\nKS D = %.3f", pit_sd, pit_ks_d)
      )
  } else {
    qq_df <- dd$rqr_tbl |>
      tidyr::pivot_longer(everything(), names_to = "model", values_to = "rqr") |>
      dplyr::mutate(
        model = factor(model,
          levels = c("poisson_glm", "negbin_glm", "bym2_full"),
          labels = c("Poisson GLM", "Negative Binomial GLM", "R-INLA BYM2 (Full)")
        )
      ) |>
      dplyr::group_by(model) |>
      dplyr::arrange(rqr, .by_group = TRUE) |>
      dplyr::mutate(theo = (dplyr::row_number() - 0.5) / dplyr::n()) |>
      dplyr::slice(unique(round(seq(1, dplyr::n(), length.out = min(400L, dplyr::n()))))) |>
      dplyr::ungroup()

    disp_note <- dd$dist_audit |>
      dplyr::mutate(
        model = factor(model, levels = c("Poisson GLM", "Negative Binomial GLM", "R-INLA BYM2 (Full)")),
        lab = sprintf("Disp = %.2f\nKS D = %.3f\nMoran I = %.3f", pearson_disp, rqr_ks_d, resid_moran_i)
      )
  }

  p7 <- ggplot(qq_df, aes(x = theo, y = rqr)) +
    geom_abline(intercept = 0, slope = 1, linetype = "dashed", colour = "#B2182B", linewidth = 0.7) +
    geom_line(colour = "#1B365D", linewidth = 0.95) +
    geom_text(
      data = disp_note,
      aes(x = 0.04, y = 0.94, label = lab),
      hjust = 0, vjust = 1, size = 2.8, family = FONT_FAMILY, colour = "#374151"
    ) +
    facet_wrap(~model, ncol = 3L) +
    coord_fixed() +
    labs(
      title = if (use_oof) "Out-of-Fold Spatial CV PIT Uniformity Q–Q (Czado et al., 2009)"
              else "Distributional & Residual Uniformity Audit (Dunn–Smyth RQR Q–Q)",
      subtitle = sprintf("%s: Diagnosing overdispersion, spatial leakage & calibration", ds_title),
      x = "Expected Uniform(0, 1) Quantiles",
      y = if (use_oof) "Observed Out-of-Fold Randomized PIT" else "Observed Randomized Quantile Residuals",
      caption = sprintf("Observed zeros: %d | NB theta = %.2f | Note: at large N, KS p-values detect tiny deviations; evaluate visual alignment and dispersion ratio.",
                        dd$obs_zeros, dd$nb_theta)
    ) +
    theme_pub(base_size = 10.2) +
    theme(panel.spacing = unit(1.2, "lines"))

  save_pub_plot(p7, sprintf("%s_fig7_qq_ppc", dataset_name), 10.6, 4.3, emit_svg = TRUE, fig_dir = fig_dir)

  # 2. FIG 8: Observable Exceedance Probability P(Y > floor(1.25*E)) ROC Curves
  if (nrow(dd$roc_curves) > 0L) {
    obs_ref <- "Observable Y > floor(1.25*E)"
    ref_use <- if (obs_ref %in% dd$roc_summary$reference) obs_ref else unique(dd$roc_summary$reference)[1L]
    auc_labs <- dd$roc_summary |>
      dplyr::filter(reference == ref_use) |>
      dplyr::arrange(dplyr::desc(auc)) |>
      dplyr::mutate(leg = sprintf("%s  (AUC=%.3f, BSS=%.3f)", pretty_model(model), auc, bss))
    curve_df <- dd$roc_curves |>
      dplyr::filter(reference == ref_use) |>
      dplyr::left_join(dplyr::select(auc_labs, model, leg), by = join_by(model)) |>
      dplyr::mutate(leg = factor(leg, levels = auc_labs$leg))

    roc_cols <- c(
      "#1B365D", "#008080", "#D95F02", "#7570B3", "#2A9D8F",
      "#B2182B", "#E6AB02", "#4B5563", "#1F78B4", "#33A02C",
      "#E7298A", "#A65628", "#66A61E", "#6A3D9A", "#FF7F00",
      "#00A6D6", "#B15928", "#999999", "#C51B7D", "#35978F",
      "#8C510A", "#542788", "#01665E", "#DE77AE"
    )
    n_roc <- length(levels(curve_df$leg))
    pal_use <- if (n_roc <= length(roc_cols)) roc_cols[seq_len(n_roc)] else viridisLite::turbo(n_roc)
    p8 <- ggplot(curve_df, aes(x = fpr, y = tpr, colour = leg)) +
      geom_abline(intercept = 0, slope = 1, linetype = "dashed", colour = "#9CA3AF", linewidth = 0.6) +
      geom_line(linewidth = 0.95, alpha = 0.92) +
      coord_fixed() +
      scale_colour_manual(values = pal_use, name = "Model (Spatial CV)") +
      scale_x_continuous(labels = scales::percent_format(accuracy = 1)) +
      scale_y_continuous(labels = scales::percent_format(accuracy = 1)) +
      labs(
        title = "Observable Exceedance ROC: P(Y > floor(1.25·E))",
        subtitle = sprintf("%s: Out-of-fold vs. %s (prevalence = %.1f%%)",
                           ds_title, ref_use, 100 * auc_labs$prevalence[1L]),
        x = "False Positive Rate (1 − Specificity)",
        y = "True Positive Rate (Sensitivity)",
        caption = "BSS = Brier Skill Score relative to climatological base-rate prevalence (> 0 beats naive baseline)."
      ) +
      theme_pub(base_size = 10.2) +
      theme(
        legend.position = "right",
        legend.justification = "top",
        legend.key.height = unit(0.42, "cm"),
        legend.text = element_text(size = 8.0),
        legend.title = element_text(size = 8.8, face = "bold", margin = margin(b = 4)),
        plot.subtitle = element_text(margin = margin(b = 14))
      )

    save_pub_plot(p8, sprintf("%s_fig8_roc_exceedance", dataset_name), 10.8, 6.2, emit_svg = TRUE, fig_dir = fig_dir)
  }

  # 3. FIG 9: Fold-by-Fold Spatial CV Deviance Failure Heatmap
  fb_df <- dd$fold_breakdown |>
    dplyr::mutate(m_lab = pretty_model(model))
  m_ord <- fb_df |>
    dplyr::summarise(mean_d = mean(pois_deviance), .by = m_lab) |>
    dplyr::arrange(dplyr::desc(mean_d)) |>
    dplyr::pull(m_lab)
  f_ord <- fb_df |>
    dplyr::summarise(mean_d = mean(pois_deviance), .by = fold_label) |>
    dplyr::arrange(dplyr::desc(mean_d)) |>
    dplyr::pull(fold_label)

  fb_df <- fb_df |>
    dplyr::mutate(
      m_lab = factor(m_lab, levels = m_ord),
      fold_label = factor(fold_label, levels = f_ord)
    )
  med_d <- stats::median(fb_df$pois_deviance, na.rm = TRUE)
  q72_d <- stats::quantile(fb_df$pois_deviance, 0.72, na.rm = TRUE)

  p9 <- ggplot(fb_df, aes(x = fold_label, y = m_lab, fill = pois_deviance)) +
    geom_tile(colour = "#FFFFFF", linewidth = 0.65) +
    geom_text(aes(label = sprintf("%.2f", pois_deviance), colour = pois_deviance > q72_d),
              size = 2.65, family = FONT_FAMILY, fontface = "bold") +
    scale_fill_viridis_c(option = "rocket", direction = -1, name = "Mean\nDeviance") +
    scale_colour_manual(values = c("FALSE" = "#111827", "TRUE" = "#FFFFFF"), guide = "none") +
    labs(
      title = if (dataset_name == "england") "Leave-Region-Out Failure Profile Across All 9 English Regions" else "Spatial Block Failure Profile Across All 5 Glasgow Blocks",
      subtitle = sprintf("%s: Out-of-fold mean Poisson deviance (lower is better; median = %.2f)", ds_title, med_d),
      x = NULL, y = NULL,
      caption = "Exposes geographic regimes where extrapolation collapses (e.g., dense urban hubs vs. sparse rural peripheries)."
    ) +
    theme_pub(base_size = 10.2) +
    theme(
      axis.text.x = element_text(angle = if (dataset_name == "england") 28 else 0, hjust = if (dataset_name == "england") 1 else 0.5),
      panel.grid = element_blank(),
      legend.position = "right"
    )

  save_pub_plot(p9, sprintf("%s_fig9_fold_heatmap", dataset_name), if (dataset_name == "england") 11.2 else 9.0, 5.8, emit_svg = TRUE, fig_dir = fig_dir)

  # 4. FIG 10: Fixed-Effects Forest Plot (Continuous Covariates across Paradigms)
  fe_df <- dd$fixed_effects |>
    dplyr::filter(term != "(Intercept)", !startsWith(term, "urban_rural")) |>
    dplyr::mutate(
      term = toupper(term),
      model = factor(model, levels = c(
        "OLS (log-rate)", "SAR (log-rate)", "Poisson GLM",
        "NegBin GLM", "R-INLA BYM2", "Spatial+ (NB-GAM)"
      ))
    )

  fe_cols <- c(
    "OLS (log-rate)"     = "#6B7280",
    "SAR (log-rate)"     = "#1B365D",
    "Poisson GLM"        = "#9CA3AF",
    "NegBin GLM"         = "#D95F02",
    "R-INLA BYM2"        = "#008080",
    "Spatial+ (NB-GAM)"  = "#7570B3"
  )

  p10 <- ggplot(fe_df, aes(x = estimate, y = model, xmin = lo95, xmax = hi95, colour = model)) +
    geom_vline(xintercept = 0, linetype = "dashed", colour = "#374151", linewidth = 0.55) +
    geom_errorbar(aes(xmin = lo95, xmax = hi95), orientation = "y", width = 0.22, linewidth = 0.85) +
    geom_point(size = 2.8) +
    facet_wrap(~term, scales = "free_x", ncol = 2L) +
    scale_colour_manual(values = fe_cols, guide = "none") +
    labs(
      title = "Covariate Effect Estimates Across Non-Spatial & Spatial Paradigms",
      subtitle = sprintf("%s: Standardized 1-SD log-rate / log-RR slopes with 95%% CI / CrI", ds_title),
      x = "Effect Estimate (log scale; 0 = null effect)",
      y = NULL,
      caption = "Spatial confounding attenuates or shifts slopes once residual spatial autocorrelation is modeled explicitly (SAR / BYM2)."
    ) +
    theme_pub(base_size = 10.2) +
    theme(panel.spacing = unit(1.2, "lines"))

  save_pub_plot(p10, sprintf("%s_fig10_coef_forest", dataset_name), 9.6, if (length(unique(fe_df$term)) > 3L) 5.8 else 4.6, emit_svg = TRUE, fig_dir = fig_dir)
}

make_cross_dataset_fig <- function() {
  sc_gl <- readRDS(file.path(PROJECT_ROOT, "outputs", "metrics", "glasgow_scorecard.rds"))
  sc_en <- readRDS(file.path(PROJECT_ROOT, "outputs", "metrics", "england_scorecard.rds"))
  fig_dir <- file.path(PROJECT_ROOT, "outputs", "figures")

  gl_only <- c("t2_leroux", "t3_spar_forest_r1", "t3_spar_nobk", "t4a_geoknn_ctrl")
  both <- dplyr::bind_rows(sc_gl, sc_en) |>
    dplyr::filter(regime == "spatial", !model %in% gl_only) |>
    dplyr::mutate(
      dataset_lab = dplyr::if_else(dataset == "glasgow", "Greater Glasgow (N=271)", "England MSOA (N=6,791)")
    ) |>
    dplyr::group_by(dataset_lab) |>
    dplyr::mutate(
      delta_vs_bym2 = 100 * (pois_deviance - pois_deviance[model == "t2_bym2"]) / pois_deviance[model == "t2_bym2"],
      m_lab = pretty_model(model)
    ) |>
    dplyr::ungroup()

  ord_m <- both |>
    dplyr::summarise(avg = mean(delta_vs_bym2), .by = m_lab) |>
    dplyr::arrange(dplyr::desc(avg)) |>
    dplyr::pull(m_lab)

  both <- both |> dplyr::mutate(m_lab = factor(m_lab, levels = ord_m))

  p_cross <- ggplot(both, aes(x = delta_vs_bym2, y = m_lab, fill = dataset_lab)) +
    geom_vline(xintercept = 0, linetype = "solid", colour = "#1B365D", linewidth = 0.65) +
    geom_col(position = position_dodge(width = 0.72), width = 0.66) +
    scale_fill_manual(values = c("Greater Glasgow (N=271)" = "#1B365D", "England MSOA (N=6,791)" = "#008080"), name = NULL) +
    scale_x_continuous(labels = \(x) sprintf("%+.1f%%", x)) +
    labs(
      title = "Cross-Dataset Regime Shift: Spatial CV Deviance Relative to R-INLA BYM2",
      subtitle = "Left of 0% beats BYM2; right trails BYM2 across the same shared 4-tier pipeline at two scales",
      x = "% Change in Out-of-Fold Mean Poisson Deviance vs. BYM2",
      y = NULL,
      caption = "Excludes Glasgow-only models (Leroux, SPAR-Forest R=1/no-Berkson ablations, Geo-kNN control) so both datasets compare identical model sets."
    ) +
    theme_pub(base_size = 10.2) +
    theme(legend.position = "top", legend.justification = "left")

  save_pub_plot(p_cross, "cross_dataset_delta_bym2", 10.2, 5.8, emit_svg = TRUE, fig_dir = fig_dir)
}

args <- commandArgs(trailingOnly = TRUE)
target <- if (length(args) == 0L) "glasgow" else args[1L]
if (target == "cross") {
  make_cross_dataset_fig()
} else {
  make_dataset_monograph_figs(target)
}
cli::cli_alert_success("Monograph figures complete for {target}")
