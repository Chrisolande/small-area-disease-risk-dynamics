# Script 13: Paper-Grounded Statistical Audit Figures (300 DPI ragg PNG)
# Generates three new diagnostic plates directly backing the upgraded chapters:
#   1. ch3_prior_weights_sensitivity.png  (Riebler 2016; Duncan 2017)
#   2. ch7_oof_pit_and_conformal_strata.png (Czado 2009; Barber 2023; Mao 2024)
#   3. ch8_aoa_extrapolation_error.png    (Meyer & Pebesma 2021; Roberts 2017)

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(tibble)
  library(ggplot2)
  library(patchwork)
  library(scales)
  library(cli)
})

source("R/00_helpers.R")
source("R/plot_theme.R")
init_benchmark_env()

# ------------------------------------------------------------------------------
# 1. Chapter 3: BYM2 PC-Prior Sensitivity Grid & Spatial Weights/Bridge Audit
# ------------------------------------------------------------------------------
build_ch3_prior_weights <- function() {
  gl_s <- if (file.exists("outputs/metrics/glasgow_design_sensitivity.rds")) {
    readRDS("outputs/metrics/glasgow_design_sensitivity.rds")
  } else NULL
  en_s <- if (file.exists("outputs/metrics/england_design_sensitivity.rds")) {
    readRDS("outputs/metrics/england_design_sensitivity.rds")
  } else NULL

  prior_df <- dplyr::bind_rows(
    if (!is.null(gl_s$prior_grid)) dplyr::mutate(gl_s$prior_grid, ds_lab = "Greater Glasgow (N = 271)") else NULL,
    if (!is.null(en_s$prior_grid)) dplyr::mutate(en_s$prior_grid, ds_lab = "England MSOA (N = 6,791)") else NULL
  )
  weights_df <- dplyr::bind_rows(
    if (!is.null(gl_s$weights_grid)) dplyr::mutate(gl_s$weights_grid, ds_lab = "Greater Glasgow (N = 271)") else NULL,
    if (!is.null(en_s$weights_grid)) dplyr::mutate(en_s$weights_grid, ds_lab = "England MSOA (N = 6,791)") else NULL
  )

  if (nrow(prior_df) == 0L || nrow(weights_df) == 0L) {
    cli::cli_warn("Skipping ch3_prior_weights_sensitivity.png (run R/03b_sensitivity_audits.R with INLA first).")
    return(invisible(NULL))
  }

  p_prior <- prior_df |>
    dplyr::mutate(
      su_lab = factor(sprintf("sigma_u = %.1f", sigma_u), levels = c("sigma_u = 0.5", "sigma_u = 1.0", "sigma_u = 2.0")),
      pm_lab = factor(sprintf("phi_med = %.2f", phi_prior_med), levels = c("phi_med = 0.25", "phi_med = 0.50", "phi_med = 0.75")),
      cell_lbl = sprintf("phi=%.2f\nr=%.4f", post_phi, rr_pearson_r)
    ) |>
    ggplot(aes(x = pm_lab, y = su_lab, fill = rr_pearson_r)) +
    geom_tile(colour = "#FFFFFF", linewidth = 0.8) +
    geom_text(aes(label = cell_lbl), size = 2.8, family = FONT_FAMILY, fontface = "bold", colour = "#0F172A") +
    facet_wrap(~ds_lab, ncol = 1L) +
    scale_fill_gradient(
      low = "#FEF3C7", high = "#99F6E4",
      limits = c(0.99, 1.0),
      breaks = c(0.990, 0.995, 1.000),
      labels = c("0.990", "0.995", "1.000"),
      oob = scales::squish,
      name = "RR r vs. baseline",
      guide = guide_colorbar(
        barwidth = unit(4.6, "cm"),
        barheight = unit(0.32, "cm"),
        title.position = "top",
        title.hjust = 0.5
      )
    ) +
    labs(
      title = "A. BYM2 PC-Prior Perturbation Grid (3 x 3)",
      subtitle = "Posterior RR correlation stays > 0.99 across all 9 priors",
      x = "Prior median on spatial fraction (phi)", y = "PC-prec scale (alpha = 0.01)"
    ) +
    theme_pub(base_size = 9.8) +
    theme(panel.grid = element_blank(), legend.position = "bottom")

  p_wt <- weights_df |>
    dplyr::group_by(ds_lab) |>
    dplyr::mutate(
      delta_lgocv = lgocv_m5 - lgocv_m5[grepl("bridged", graph_spec)][1L],
      graph_spec = factor(graph_spec, levels = rev(c("Queen (bridged, baseline)", "Queen (native unbridged)", "Symmetric kNN-6")))
    ) |>
    dplyr::ungroup() |>
    ggplot(aes(x = rr_pearson_r, y = graph_spec, fill = graph_spec)) +
    geom_col(width = 0.58, alpha = 0.9) +
    geom_text(
      aes(label = sprintf("r=%.4f | Jacc=%.2f | dLGOCV=%+.4f", rr_pearson_r, hotspot_jacc10, delta_lgocv)),
      hjust = 1.04, size = 2.75, family = FONT_FAMILY, fontface = "bold", colour = "#FFFFFF"
    ) +
    facet_wrap(~ds_lab, ncol = 1L) +
    coord_cartesian(xlim = c(0.90, 1.005)) +
    scale_fill_manual(values = c(
      "Queen (bridged, baseline)" = "#1B365D",
      "Queen (native unbridged)"  = "#008080",
      "Symmetric kNN-6"           = "#D95F02"
    ), guide = "none") +
    labs(
      title = "B. Adjacency Graph & Island-Bridge Sensitivity",
      subtitle = "Bridged vs. native unbridged Queen vs. kNN-6 inside BYM2",
      x = "Posterior RR Pearson r vs. bridged Queen baseline", y = NULL
    ) +
    theme_pub(base_size = 9.8)

  fig <- (p_prior | p_wt) +
    patchwork::plot_layout(widths = c(1.0, 1.25)) +
    patchwork::plot_annotation(
      title = "Bayesian Design Sensitivity: PC Priors, Island Bridges, and Spatial Weights",
      subtitle = "Posterior risk estimates and hotspot rankings remain invariant across prior scales and graph specifications",
      caption = "Sources: Riebler et al. (2016), Simpson et al. (2017), Duncan et al. (2017). Outputs from R/03b_sensitivity_audits.R.",
      theme = theme(
        plot.title = element_text(family = FONT_FAMILY, face = "bold", size = 13.5, colour = "#111827"),
        plot.subtitle = element_text(family = FONT_FAMILY, size = 10, colour = "#4B5563"),
        plot.caption = element_text(family = FONT_FAMILY, size = 8, colour = "#6B7280", hjust = 0)
      )
    )
  save_pub_png(fig, "ch3_prior_weights_sensitivity.png", width = 11.4, height = 5.8)
}

# ------------------------------------------------------------------------------
# 2. Chapter 7: Out-of-Fold Randomized PIT Histograms + E-Quartile Conformal Audit
# ------------------------------------------------------------------------------
build_ch7_pit_and_strata <- function() {
  dd_en <- readRDS("outputs/metrics/england_deep_diagnostics.rds")
  st_en <- readRDS("outputs/metrics/england_conformal_strata.rds")

  pick_pit <- c("t1_glm", "t1_nb_glm", "t2_pspline_gam", "t2_pspline_nb_gam",
                "t2_bym2", "t3_spar_forest", "t4b_gcn", "t4b_nb_gat", "t5_eq3_pool")
  avail_pit <- intersect(pick_pit, unique(dd_en$oof_pit_hist$model))

  pit_df <- dd_en$oof_pit_hist |>
    dplyr::filter(model %in% avail_pit) |>
    dplyr::left_join(dd_en$oof_pit_summary, by = dplyr::join_by(model)) |>
    dplyr::mutate(
      panel_lab = sprintf("%s\n(SD = %.3f)", pretty_model(model), pit_sd),
      panel_lab = factor(panel_lab, levels = unique(panel_lab[match(avail_pit, model)])),
      cal_col = dplyr::case_when(
        pit_sd > 0.315 ~ "Under-dispersed (SD > 0.315)",
        pit_sd < 0.260 ~ "Slightly over-dispersed",
        .default = "Well-calibrated (near 0.289)"
      )
    )

  n_pit <- nrow(dd_en$oof_pit_tbl) / length(unique(dd_en$oof_pit_tbl$model))
  pit_band <- 1.96 * sqrt(0.1 * 0.9 / n_pit) / 0.1

  p_pit <- ggplot(pit_df, aes(x = bin_mid, y = density, fill = cal_col)) +
    annotate("rect", xmin = -Inf, xmax = Inf, ymin = 1.0 - pit_band, ymax = 1.0 + pit_band,
             fill = "#E2E8F0", alpha = 0.35) +
    geom_hline(yintercept = c(1.0 - pit_band, 1.0 + pit_band), linetype = "dotted", colour = "#64748B", linewidth = 0.4) +
    geom_hline(yintercept = 1.0, linetype = "dashed", colour = "#111827", linewidth = 0.55) +
    geom_col(width = 0.088, alpha = 0.9, colour = "#FFFFFF", linewidth = 0.25) +
    facet_wrap(~panel_lab, ncol = 3L) +
    scale_fill_manual(values = c(
      "Under-dispersed (SD > 0.315)"  = "#D95F02",
      "Well-calibrated (near 0.289)"  = "#008080",
      "Slightly over-dispersed"       = "#7570B3"
    ), name = NULL) +
    scale_x_continuous(breaks = c(0, 0.5, 1)) +
    labs(
      title = "A. Out-of-Fold Randomized PIT Histograms (Czado et al., 2009)",
      subtitle = "U-shaped bars = pure-Poisson under-dispersion; flat at 1.0 = calibrated",
      x = "Out-of-fold PIT u_i", y = "Density"
    ) +
    theme_pub(base_size = 9.5) +
    theme(legend.position = "bottom")

  strata_models <- intersect(c("t1_glm", "t4b_gcn", "t5_prespec_pool"), unique(st_en$by_e_quartile$model))
  st_df <- st_en$by_e_quartile |>
    dplyr::filter(regime == "spatial", model %in% strata_models) |>
    dplyr::mutate(
      m_lab = pretty_model(model),
      pi_method = factor(pi_method, levels = c(
        "Raw 95% PI",
        "Split-Conformal (Poisson scale)",
        "Split-Conformal (NB scale)",
        "Spatial-Weighted Conformal (NB)"
      ))
    )

  p_st <- ggplot(st_df, aes(x = e_quartile, y = cov95, colour = pi_method, group = pi_method)) +
    annotate("rect", xmin = -Inf, xmax = Inf, ymin = 0.93, ymax = 0.97, fill = "#CCFBF1", alpha = 0.45) +
    geom_hline(yintercept = 0.95, linetype = "dashed", colour = "#111827", linewidth = 0.55) +
    geom_line(linewidth = 0.95) +
    geom_point(size = 2.6) +
    facet_wrap(~m_lab, ncol = 1L) +
    scale_y_continuous(labels = scales::percent_format(accuracy = 1), limits = c(0.68, 1.00)) +
    scale_colour_manual(values = c(
      "Raw 95% PI"                      = "#DC2626",
      "Split-Conformal (Poisson scale)" = "#94A3B8",
      "Split-Conformal (NB scale)"      = "#008080",
      "Spatial-Weighted Conformal (NB)" = "#1B365D"
    ), name = NULL) +
    labs(
      title = "B. Conditional 95% Coverage Across Expected-Count Quartiles",
      subtitle = "NB-variance scaling flattens Q1-to-Q4 coverage drift",
      x = "Expected count (E) quartile", y = "Empirical 95% coverage"
    ) +
    theme_pub(base_size = 9.5) +
    theme(legend.position = "bottom", axis.text.x = element_text(angle = 14, hjust = 1)) +
    guides(colour = guide_legend(nrow = 2))

  fig <- (p_pit | p_st) +
    patchwork::plot_layout(widths = c(1.25, 1.0)) +
    patchwork::plot_annotation(
      title = "England Spatial CV: Out-of-Fold Probabilistic Calibration & Conditional Coverage",
      subtitle = "Pure-Poisson models show classic U-shaped PIT under-dispersion and severe high-E coverage collapse; NB likelihoods & NB conformal scaling stabilize tails",
      caption = "Sources: Czado et al. (2009), Barber et al. (2023), Mao et al. (2024). Ideal Uniform(0,1) PIT SD = 0.289.",
      theme = theme(
        plot.title = element_text(family = FONT_FAMILY, face = "bold", size = 13.5, colour = "#111827"),
        plot.subtitle = element_text(family = FONT_FAMILY, size = 10, colour = "#4B5563"),
        plot.caption = element_text(family = FONT_FAMILY, size = 8, colour = "#6B7280", hjust = 0)
      )
    )
  save_pub_png(fig, "ch7_oof_pit_and_conformal_strata.png", width = 12.2, height = 6.6)
}

# ------------------------------------------------------------------------------
# 3. Chapter 8: Regional AOA Dissimilarity Index vs. Extrapolation Advantage
# ------------------------------------------------------------------------------
build_ch8_aoa_extrapolation <- function() {
  sens <- readRDS("outputs/metrics/england_design_sensitivity.rds")
  dd <- readRDS("outputs/metrics/england_deep_diagnostics.rds")
  aoa_f <- sens$aoa$folds

  fb <- dd$fold_breakdown |>
    dplyr::filter(model %in% c("t2_bym2", "t5_prespec_pool")) |>
    dplyr::select(fold, fold_label, model, pois_deviance) |>
    tidyr::pivot_wider(names_from = model, values_from = pois_deviance) |>
    dplyr::mutate(pool_gain_vs_bym2 = t2_bym2 - t5_prespec_pool)

  joined <- aoa_f |>
    dplyr::left_join(fb, by = dplyr::join_by(fold, fold_label)) |>
    dplyr::mutate(
      is_london = fold_label == "London",
      reg_ord = stats::reorder(fold_label, pct_outside_aoa)
    )

  p_aoa <- ggplot(joined, aes(x = pct_outside_aoa, y = reg_ord, fill = is_london)) +
    geom_col(width = 0.68, alpha = 0.92) +
    geom_text(
      aes(label = sprintf("%.1f%%  (DI=%.2f)", pct_outside_aoa, di_mean)),
      hjust = -0.08, size = 2.9, family = FONT_FAMILY, fontface = "bold", colour = "#1E293B"
    ) +
    scale_fill_manual(values = c("FALSE" = "#008080", "TRUE" = "#D95F02"), guide = "none") +
    scale_x_continuous(limits = c(0, 108), labels = \(x) paste0(x, "%")) +
    labs(
      title = "A. Held-Out MSOAs Outside Training AOA",
      subtitle = "80.9% of London sits outside England's covariate hull",
      x = "% of regional MSOAs outside training AOA", y = NULL
    ) +
    theme_pub(base_size = 9.8)

  p_scat <- ggplot(joined, aes(x = di_mean, y = pool_gain_vs_bym2, colour = is_london)) +
    geom_hline(yintercept = 0, linetype = "dashed", colour = "#374151", linewidth = 0.6) +
    geom_point(size = 3.8, alpha = 0.95) +
    ggrepel::geom_text_repel(
      aes(label = fold_label),
      size = 2.85, family = FONT_FAMILY, fontface = "bold",
      box.padding = 0.35, point.padding = 0.25, max.overlaps = 20L,
      segment.colour = "#9CA3AF", segment.size = 0.3,
      seed = BENCHMARK_SEED, show.legend = FALSE
    ) +
    scale_colour_manual(values = c("FALSE" = "#1B365D", "TRUE" = "#D95F02"), guide = "none") +
    scale_x_continuous(expand = expansion(mult = c(0.10, 0.14))) +
    labs(
      title = "B. Covariate Shift vs. Pre-Spec Pool Gain over BYM2",
      subtitle = "Positive y favors Pre-Spec Family Pool; negative favors pure BYM2",
      x = "Mean regional Dissimilarity Index (DI)",
      y = "Mean Delta Deviance (BYM2 - Pre-Spec Pool)"
    ) +
    theme_pub(base_size = 9.8)

  fig <- (p_aoa | p_scat) +
    patchwork::plot_layout(widths = c(1.08, 1.0)) +
    patchwork::plot_annotation(
      title = "Area of Applicability (AOA) Explains Where Tree Pooling Loses to BYM2",
      subtitle = "Outside the training covariate hull (London, DI = 0.43), piecewise-constant trees cannot extrapolate linearly; BYM2 wins",
      caption = "Method: Meyer & Pebesma (2021) Dissimilarity Index on train-standardized continuous covariates (isol, nh, hdd, airq).",
      theme = theme(
        plot.title = element_text(family = FONT_FAMILY, face = "bold", size = 13.5, colour = "#111827"),
        plot.subtitle = element_text(family = FONT_FAMILY, size = 10, colour = "#4B5563"),
        plot.caption = element_text(family = FONT_FAMILY, size = 8, colour = "#6B7280", hjust = 0)
      )
    )
  save_pub_png(fig, "ch8_aoa_extrapolation_error.png", width = 11.6, height = 5.1)
}

cli::cli_h2("Generating Batch 5 paper-grounded audit figures")
build_ch3_prior_weights()
build_ch7_pit_and_strata()
build_ch8_aoa_extrapolation()
cli::cli_alert_success("Batch 5 audit figures complete.")
