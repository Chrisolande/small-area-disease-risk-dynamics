# Script 07: Industry-Grade Publication Figures (300 DPI ragg PNG + Vector SVG)
# Designed for Quarto / journal / portfolio presentation:
#   - Typography: Lato (via ragg::agg_png + svglite)
#   - Palettes: ColorBrewer RdBu (diverging centered at RR=1.0), Okabe-Ito-inspired
#               tier colors, CVD-safe significance markers
#   - Cartography: Manual epidemiological breaks, projected metric scale bar,
#                  minimal north arrow, CRS & source attribution

suppressPackageStartupMessages({
  library(sf)
  library(dplyr)
  library(tidyr)
  library(purrr)
  library(ggplot2)
  library(ggrepel)
  library(patchwork)
  library(RColorBrewer)
  library(scales)
  library(ragg)
  library(svglite)
  library(cli)
})

source("R/00_helpers.R")

FONT_FAMILY <- "Lato"

TIER_COLORS <- c(
  "Tier 1: Classical"          = "#1B365D",
  "Tier 2: Bayesian / GAM"     = "#008080",
  "Tier 3: Spatial ML / Hybrid" = "#D95F02",
  "Tier 4: Deep / Dual-Graph"  = "#7570B3",
  "Tier 5: Ensemble"           = "#1F78B4"
)

MODEL_LABELS <- c(
  "t1_glm"            = "Poisson GLM (non-spatial)",
  "t1_sar"            = "Sparse SAR (log-rate)",
  "t1_sem"            = "Sparse SEM (log-rate)",
  "t2_bym2"           = "BYM2 (R-INLA)",
  "t2_leroux"         = "Leroux CAR (CARBayes MCMC)",
  "t2_pspline_gam"    = "2D P-Spline GAM (mgcv)",
  "t3_xgb_raw"        = "XGBoost (covariates only)",
  "t3_xgb_spatial"    = "XGBoost (W·X + MESF)",
  "t3_rf_spatial"     = "Spatial RF (W·X + MESF)",
  "t3_spar_forest_r1" = "SPAR-Forest (R=1 ablation)",
  "t3_spar_forest"    = "SPAR-Forest (RF + BYM2)",
  "t3_xgb_bym2"       = "XGB-BYM2 (iterative fusion)",
  "t4a_dualgraph"     = "Dual-Graph (BYM2 + cov-kNN)",
  "t4a_gatv2_bym2"    = "GATv2-BYM2 (T4 attention)",
  "t4b_gcn"           = "Poisson-GCN (PyTorch)",
  "t4b_nb_gat"        = "NB-GATv2 (PyTorch T4)",
  "t5_eq3_pool"       = "Log-Linear Pool (BYM2+SPAR+XGB)"
)

RR_BREAKS <- c(-Inf, 0.60, 0.80, 1.00, 1.25, 1.50, Inf)
RR_LABELS <- c("< 0.60", "0.60–0.80", "0.80–1.00", "1.00–1.25", "1.25–1.50", "> 1.50")
RR_PALETTE <- rev(RColorBrewer::brewer.pal(6L, "RdBu"))
names(RR_PALETTE) <- RR_LABELS

label_model <- function(m) {
  out <- MODEL_LABELS[m]
  ifelse(is.na(out), m, unname(out))
}

theme_pub <- function(base_size = 10.5) {
  theme_minimal(base_size = base_size, base_family = FONT_FAMILY) +
    theme(
      plot.background = element_rect(fill = "#FFFFFF", colour = NA),
      panel.background = element_rect(fill = "#FFFFFF", colour = NA),
      plot.title = element_text(face = "bold", size = base_size + 3, colour = "#111827", margin = margin(b = 4)),
      plot.subtitle = element_text(size = base_size - 0.5, colour = "#4B5563", margin = margin(b = 10)),
      plot.caption = element_text(size = base_size - 2.5, colour = "#6B7280", hjust = 0, margin = margin(t = 10)),
      plot.title.position = "plot",
      plot.caption.position = "plot",
      axis.title = element_text(face = "bold", size = base_size - 0.5, colour = "#374151"),
      axis.text = element_text(size = base_size - 1, colour = "#374151"),
      panel.grid.major = element_line(colour = "#E5E7EB", linewidth = 0.4),
      panel.grid.minor = element_blank(),
      legend.title = element_text(face = "bold", size = base_size - 1, colour = "#374151"),
      legend.text = element_text(size = base_size - 1.2, colour = "#374151"),
      strip.text = element_text(face = "bold", size = base_size, colour = "#111827", margin = margin(b = 6)),
      plot.margin = margin(14, 18, 12, 14)
    )
}

save_pub_plot <- function(plot_obj, fig_dir, stem, width, height, emit_svg = TRUE) {
  png_path <- file.path(fig_dir, paste0(stem, ".png"))
  ggplot2::ggsave(png_path, plot_obj, device = ragg::agg_png, width = width, height = height, dpi = 300)
  if (emit_svg) {
    svg_path <- file.path(fig_dir, paste0(stem, ".svg"))
    ggplot2::ggsave(svg_path, plot_obj, device = svglite::svglite, width = width, height = height)
    cli::cli_inform("Exported {basename(png_path)} (300 DPI) + {basename(svg_path)}")
  } else {
    cli::cli_inform("Exported {basename(png_path)} (300 DPI; SVG skipped for dense polygons)")
  }
}

# Pure ggplot2 cartographic scale bar + subtle north arrow for projected CRS (meters).
add_scale_bar_north <- function(p, sf_obj, km_len = 10) {
  bb <- sf::st_bbox(sf_obj)
  xr <- bb[["xmax"]] - bb[["xmin"]]
  yr <- bb[["ymax"]] - bb[["ymin"]]
  bar_m <- km_len * 1000
  x0 <- bb[["xmin"]] + 0.03 * xr
  x1 <- x0 + bar_m
  y0 <- bb[["ymin"]] + 0.04 * yr
  tick_h <- 0.022 * yr

  # North arrow positioned neatly top-right.
  nx <- bb[["xmax"]] - 0.06 * xr
  ny0 <- bb[["ymax"]] - 0.16 * yr
  ny1 <- bb[["ymax"]] - 0.05 * yr

  p +
    annotate("segment", x = x0, xend = x1, y = y0, yend = y0, linewidth = 0.75, colour = "#1F2937") +
    annotate("segment", x = x0, xend = x0, y = y0, yend = y0 + tick_h, linewidth = 0.75, colour = "#1F2937") +
    annotate("segment", x = x1, xend = x1, y = y0, yend = y0 + tick_h, linewidth = 0.75, colour = "#1F2937") +
    annotate("text", x = (x0 + x1) / 2, y = y0 + tick_h * 1.45,
             label = sprintf("%d km", km_len), size = 2.1, family = FONT_FAMILY, fontface = "bold", colour = "#1F2937") +
    annotate("segment", x = nx, xend = nx, y = ny0, yend = ny1, linewidth = 0.6, colour = "#1F2937",
             arrow = arrow(length = unit(0.11, "cm"), type = "closed")) +
    annotate("text", x = nx, y = ny1 + 0.032 * yr, label = "N",
             size = 2.3, family = FONT_FAMILY, fontface = "bold", colour = "#1F2937")
}

build_all_pub_figures <- function(dataset_name) {
  cli::cli_h2("Generating industry-grade publication figures: {dataset_name}")
  bundle <- readRDS(file.path(PROJECT_ROOT, "data", "processed", sprintf("%s_bundle.rds", dataset_name)))
  eda <- readRDS(file.path(PROJECT_ROOT, "outputs", "metrics", sprintf("%s_eda_diagnostics.rds", dataset_name)))
  scorecard <- readRDS(file.path(PROJECT_ROOT, "outputs", "metrics", sprintf("%s_scorecard.rds", dataset_name)))
  fig_dir <- file.path(PROJECT_ROOT, "outputs", "figures")
  dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)

  ds_title <- if (dataset_name == "glasgow") {
    "Greater Glasgow Respiratory Hospitalizations (2010, N = 271)"
  } else {
    "England MSOA COVID-19 Wave 1 Mortality (2020, N = 6,791)"
  }
  crs_caption <- sprintf("CRS: %s | Source: %s",
                         sf::st_crs(bundle$sf)$input,
                         if (dataset_name == "glasgow") "CARBayesdata (GGHB.IZ, pollutionhealthdata)" else "ONS / Adin et al. (2022) DBSC_RR_article")
  poly_lw <- if (nrow(bundle$sf) <= 500L) 0.10 else 0
  poly_col <- if (nrow(bundle$sf) <= 500L) "#FFFFFF" else NA
  km_bar <- if (dataset_name == "glasgow") 10L else 100L
  emit_map_svg <- nrow(bundle$sf) <= 1000L
  sp_cv_label <- if (dataset_name == "glasgow") "Spatial Block CV" else "Leave-Region-Out CV"
  n_sp_folds <- length(unique(bundle$folds$spatial))
  sp_fold_unit <- if (dataset_name == "glasgow") "Folds" else "Regions"

  # -------------------------------------------------------------------------
  # FIG 1: Spatial Optimism Gap Dumbbell Chart (Random vs. Spatial CV)
  # -------------------------------------------------------------------------
  dumb_df <- scorecard |>
    dplyr::select(model, tier, regime, pois_deviance) |>
    tidyr::pivot_wider(names_from = regime, values_from = pois_deviance) |>
    dplyr::mutate(
      label = label_model(model),
      gap = spatial - random,
      gap_pct = 100 * (spatial - random) / random
    ) |>
    dplyr::arrange(dplyr::desc(spatial)) |>
    dplyr::mutate(label = factor(label, levels = label))

  max_gap <- dumb_df |> dplyr::slice_max(gap, n = 1L)
  p1 <- ggplot(dumb_df, aes(y = label)) +
    geom_segment(aes(x = random, xend = spatial, yend = label, colour = tier), linewidth = 1.4, alpha = 0.65) +
    geom_point(aes(x = random, shape = "Random CV (Interpolation)"), size = 3.2, colour = "#FFFFFF", fill = "#1F2937", stroke = 0.8) +
    geom_point(aes(x = spatial, shape = "Spatial CV (Extrapolation)", fill = tier), size = 3.6, colour = "#FFFFFF", stroke = 0.6) +
    geom_text(
      aes(x = spatial + 0.012, label = sprintf("+%.3f  (+%.1f%%)", gap, gap_pct)),
      hjust = 0, size = 2.85, family = FONT_FAMILY, colour = "#374151", fontface = "plain"
    ) +
    scale_colour_manual(values = TIER_COLORS, name = "Model Tier") +
    scale_fill_manual(values = TIER_COLORS, guide = "none") +
    scale_shape_manual(
      values = c("Random CV (Interpolation)" = 21, "Spatial CV (Extrapolation)" = 23),
      name = "Validation Regime"
    ) +
    scale_x_continuous(
      limits = c(min(dumb_df$random) - 0.04, max(dumb_df$spatial) + 0.14),
      breaks = scales::pretty_breaks(n = 6)
    ) +
    labs(
      title = "Spatial Optimism Gap Across All Four Modeling Tiers",
      subtitle = sprintf("%s — Mean Poisson deviance (lower is better); largest optimism gap: %s (+%.3f)",
                         ds_title, max_gap$model, max_gap$gap),
      x = "Out-of-Fold Mean Poisson Deviance",
      y = NULL,
      caption = sprintf("Connecting segment shows deviance penalty moving from random 5-fold CV (interpolation) to %s (extrapolation).", tolower(sp_cv_label))
    ) +
    theme_pub(base_size = 10.5) +
    theme(
      legend.position = "top",
      legend.box = "vertical",
      legend.justification = "left",
      legend.spacing.y = unit(2, "pt"),
      panel.grid.major.y = element_line(colour = "#F3F4F6", linewidth = 0.45)
    ) +
    guides(
      colour = guide_legend(nrow = 1, override.aes = list(linewidth = 2.4)),
      shape = guide_legend(nrow = 1, override.aes = list(fill = c("#1F2937", "#6B7280"), size = 3.2))
    )

  save_pub_plot(p1, fig_dir, sprintf("%s_fig1_deviance_dumbbell", dataset_name), width = 10.2, height = 6.0)

  # -------------------------------------------------------------------------
  # FIG 2: Residual Spatial Autocorrelation Lollipop (ALL 4 tiers)
  # -------------------------------------------------------------------------
  sp_ord <- scorecard |>
    dplyr::filter(regime == "spatial") |>
    dplyr::arrange(abs(resid_moran_q)) |>
    dplyr::pull(model)

  moran_df <- scorecard |>
    dplyr::mutate(
      label = factor(label_model(model), levels = label_model(sp_ord)),
      regime_lab = factor(
        dplyr::if_else(regime == "random", "A. Random CV (Interpolation)", "B. Spatial CV (Extrapolation)"),
        levels = c("A. Random CV (Interpolation)", "B. Spatial CV (Extrapolation)")
      ),
      sig_lab = dplyr::if_else(resid_moran_q_p < 0.05, "p < 0.05 (spatial leakage)", "p >= 0.05 (clean residuals)")
    )

  p2 <- ggplot(moran_df, aes(x = resid_moran_q, y = label)) +
    geom_vline(xintercept = 0, colour = "#374151", linewidth = 0.5) +
    geom_segment(aes(x = 0, xend = resid_moran_q, yend = label, colour = sig_lab), linewidth = 1.05) +
    geom_point(aes(fill = sig_lab, colour = sig_lab), size = 3.2, shape = 21, stroke = 0.9) +
    geom_text(
      aes(x = resid_moran_q + 0.006, label = sprintf("%.3f", resid_moran_q)),
      hjust = 0, size = 2.75, family = FONT_FAMILY, colour = "#374151"
    ) +
    facet_wrap(~regime_lab, ncol = 2L) +
    scale_colour_manual(values = c("p < 0.05 (spatial leakage)" = "#C0392B", "p >= 0.05 (clean residuals)" = "#008080"), name = NULL) +
    scale_fill_manual(values = c("p < 0.05 (spatial leakage)" = "#C0392B", "p >= 0.05 (clean residuals)" = "#FFFFFF"), name = NULL) +
    scale_x_continuous(limits = c(-0.01, max(moran_df$resid_moran_q) + 0.036), breaks = scales::pretty_breaks(n = 5)) +
    labs(
      title = "Residual Spatial Autocorrelation Reveals Hidden Leakage",
      subtitle = sprintf("%s — Out-of-fold Pearson residual Global Moran's I (W_queen, 999 permutations)", ds_title),
      x = "Residual Global Moran's I  (0 = spatially uncorrelated residuals)",
      y = NULL,
      caption = "Filled red markers reject spatial randomness (p < 0.05); hollow teal markers show spatially clean residuals. Models sorted by Spatial CV |I|."
    ) +
    theme_pub(base_size = 10.5) +
    theme(
      legend.position = "top",
      legend.justification = "left",
      panel.spacing = unit(1.4, "lines")
    )

  save_pub_plot(p2, fig_dir, sprintf("%s_fig2_residual_moran", dataset_name), width = 10.6, height = 5.9)

  # -------------------------------------------------------------------------
  # FIG 3: Spatial CV Accuracy vs. Compute Pareto Frontier
  # -------------------------------------------------------------------------
  par_df <- scorecard |>
    dplyr::filter(regime == "spatial") |>
    dplyr::arrange(total_runtime_sec) |>
    dplyr::mutate(
      short_lab = label_model(model),
      cal_status = dplyr::case_when(
        cov95 < 0.90 ~ "Under-covered (< 90%)",
        cov95 > 0.97 ~ "Conservative (> 97%)",
        .default = "Well-calibrated (90–97%)"
      )
    )

  # Compute true lower-left Pareto frontier (minimizing both runtime & deviance).
  best_so_far <- Inf
  is_pareto <- logical(nrow(par_df))
  for (i in seq_len(nrow(par_df))) {
    if (par_df$pois_deviance[i] < best_so_far) {
      is_pareto[i] <- TRUE
      best_so_far <- par_df$pois_deviance[i]
    }
  }
  pareto_line <- par_df[is_pareto, , drop = FALSE]

  p3 <- ggplot(par_df, aes(x = total_runtime_sec, y = pois_deviance)) +
    geom_step(data = pareto_line, direction = "hv", colour = "#9CA3AF", linetype = "dashed", linewidth = 0.7) +
    geom_point(aes(colour = tier, shape = cal_status), size = 3.8, stroke = 0.9, alpha = 0.95) +
    ggrepel::geom_label_repel(
      aes(label = short_lab, colour = tier),
      size = 2.75, family = FONT_FAMILY,
      fill = alpha("#FFFFFF", 0.92),
      label.size = 0.15,
      box.padding = 0.55,
      point.padding = 0.4,
      segment.colour = "#9CA3AF",
      segment.size = 0.35,
      max.overlaps = 30L,
      seed = BENCHMARK_SEED,
      show.legend = FALSE
    ) +
    scale_x_log10(
      breaks = c(0.5, 1, 5, 10, 50, 100, 500, 1000),
      labels = c("0.5s", "1s", "5s", "10s", "50s", "100s", "500s", "1000s")
    ) +
    scale_colour_manual(values = TIER_COLORS, name = "Model Tier") +
    scale_shape_manual(
      values = c("Well-calibrated (90–97%)" = 16, "Under-covered (< 90%)" = 4, "Conservative (> 97%)" = 17),
      name = "95% PI Calibration"
    ) +
    labs(
      title = sprintf("Accuracy vs. Compute Pareto Frontier (%s)", sp_cv_label),
      subtitle = sprintf("%s — Dashed line traces non-dominated models (bottom-left is optimal)", ds_title),
      x = sprintf("Total CPU Wall-Clock Time Across All %d %s (log10 scale)", n_sp_folds, sp_fold_unit),
      y = "Spatial CV Mean Poisson Deviance (lower is better)",
      caption = "Hardware: 4-thread Intel Core i5-3427U @ 1.80 GHz, 7.1 GiB RAM, CPU-only."
    ) +
    theme_pub(base_size = 10.5) +
    theme(legend.position = "bottom", legend.box = "vertical") +
    guides(
      colour = guide_legend(nrow = 1),
      shape = guide_legend(nrow = 1)
    )

  save_pub_plot(p3, fig_dir, sprintf("%s_fig3_pareto_frontier", dataset_name), width = 10.0, height = 6.3)

  # -------------------------------------------------------------------------
  # FIG 4: Balanced 4 x 2 Relative Risk Epidemiological Atlas (Manual Breaks)
  # -------------------------------------------------------------------------
  pick_models <- if (file.exists(file.path(PROJECT_ROOT, "outputs", "predictions", sprintf("%s_spatial_t2_leroux.rds", dataset_name)))) {
    c("t1_glm", "t1_sar", "t2_bym2", "t2_leroux", "t3_xgb_spatial", "t3_spar_forest", "t4b_gcn")
  } else {
    c("t1_glm", "t1_sar", "t2_bym2", "t3_xgb_spatial", "t3_spar_forest", "t4a_dualgraph", "t4b_gcn")
  }
  pred_dir <- file.path(PROJECT_ROOT, "outputs", "predictions")
  base_sf <- bundle$sf |> dplyr::select(id, geometry)

  bin_rr <- function(x) {
    cut(x, breaks = RR_BREAKS, labels = RR_LABELS, include.lowest = TRUE, right = TRUE)
  }

  panel_titles <- c(
    "eb_smr"         = "Observed EB-SMR (Ref.)",
    "t1_glm"         = "T1: Poisson GLM",
    "t1_sar"         = "T1: Sparse SAR (TS)",
    "t2_bym2"        = "T2: BYM2 (R-INLA)",
    "t2_leroux"      = "T2: Leroux (CARBayes)",
    "t3_xgb_spatial" = "T3: XGBoost (W·X+MESF)",
    "t3_spar_forest" = "T3: SPAR-Forest",
    "t4a_dualgraph"  = "T4: Dual-Graph (INLA)",
    "t4b_gcn"        = "T4: Poisson-GCN (CPU)"
  )

  map_list <- list()
  p_eb <- base_sf |>
    dplyr::left_join(dplyr::select(eda$eda_tbl, id, val = eb_smr), by = join_by(id)) |>
    dplyr::mutate(rr_bin = bin_rr(val)) |>
    ggplot() +
    geom_sf(aes(fill = rr_bin), colour = poly_col, linewidth = poly_lw, show.legend = TRUE) +
    scale_fill_manual(values = RR_PALETTE, breaks = RR_LABELS, limits = RR_LABELS, drop = FALSE, name = "Relative Risk (RR)") +
    labs(title = panel_titles[["eb_smr"]]) +
    theme_void(base_family = FONT_FAMILY, base_size = 9.5) +
    theme(plot.title = element_text(hjust = 0.5, face = "bold", size = 9.5, colour = "#111827", margin = margin(b = 3)))
  p_eb <- add_scale_bar_north(p_eb, bundle$sf, km_len = km_bar)
  map_list[[1L]] <- p_eb

  for (m in pick_models) {
    fp <- file.path(pred_dir, sprintf("%s_spatial_%s.rds", dataset_name, m))
    if (!file.exists(fp)) {
      next
    }
    mdf <- readRDS(fp)
    p_m <- base_sf |>
      dplyr::left_join(dplyr::select(mdf, id, val = rr_hat), by = join_by(id)) |>
      dplyr::mutate(rr_bin = bin_rr(val)) |>
      ggplot() +
      geom_sf(aes(fill = rr_bin), colour = poly_col, linewidth = poly_lw) +
      scale_fill_manual(values = RR_PALETTE, drop = FALSE, name = "Relative Risk (RR)") +
      labs(title = panel_titles[[m]]) +
      theme_void(base_family = FONT_FAMILY, base_size = 9.5) +
      theme(plot.title = element_text(hjust = 0.5, face = "bold", size = 9.5, colour = "#111827", margin = margin(b = 3)))
    map_list[[length(map_list) + 1L]] <- p_m
  }

  # Only panel 1 carries the collected legend to prevent patchwork duplication.
  for (idx_p in seq_along(map_list)) {
    if (idx_p > 1L) {
      map_list[[idx_p]] <- map_list[[idx_p]] + theme(legend.position = "none")
    }
  }
  # Keep 4x2 symmetry (drop none if 8, adjust ncol gracefully).
  n_col <- if (length(map_list) == 8L) 4L else 3L
  p4 <- patchwork::wrap_plots(map_list, ncol = n_col, guides = "collect") +
    patchwork::plot_annotation(
      title = sprintf("Out-of-Fold Relative Risk Atlas Across All Four Tiers (%s)", sp_cv_label),
      subtitle = sprintf("%s — Diverging ColorBrewer RdBu scale centered at RR = 1.0 (manual epidemiological breaks)", ds_title),
      caption = paste0("Same manual breaks across all panels enable honest visual comparison. Blue < 1.0 (below expected); Red > 1.0 (elevated risk).\n", crs_caption),
      theme = theme(
        plot.background = element_rect(fill = "#FFFFFF", colour = NA),
        plot.title = element_text(family = FONT_FAMILY, face = "bold", size = 14, colour = "#111827", margin = margin(b = 4)),
        plot.subtitle = element_text(family = FONT_FAMILY, size = 10, colour = "#4B5563", margin = margin(b = 10)),
        plot.caption = element_text(family = FONT_FAMILY, size = 8, colour = "#6B7280", hjust = 0, margin = margin(t = 8)),
        legend.position = "bottom",
        legend.direction = "horizontal",
        legend.title = element_text(family = FONT_FAMILY, face = "bold", size = 9.5),
        legend.text = element_text(family = FONT_FAMILY, size = 9),
        plot.margin = margin(14, 14, 10, 14)
      )
    ) &
    guides(fill = guide_legend(nrow = 1, byrow = TRUE, title.position = "top", title.hjust = 0.5))

  save_pub_plot(p4, fig_dir, sprintf("%s_fig4_rr_atlas", dataset_name), width = 12.6, height = 6.9, emit_svg = emit_map_svg)

  # -------------------------------------------------------------------------
  # FIG 5: Dual-Panel Uncertainty Calibration & Top-10% Hotspot Heatmap
  # -------------------------------------------------------------------------
  cal_df <- scorecard |>
    dplyr::filter(regime == "spatial") |>
    dplyr::mutate(label = factor(label_model(model), levels = label_model(rev(sp_ord))))

  p5a <- ggplot(cal_df, aes(x = cov95 * 100, y = miw95, colour = tier)) +
    annotate("rect", xmin = 92.5, xmax = 97.5, ymin = -Inf, ymax = Inf, fill = "#008080", alpha = 0.08) +
    geom_vline(xintercept = 95, linetype = "dashed", colour = "#008080", linewidth = 0.7) +
    geom_point(size = 3.2, alpha = 0.95) +
    ggrepel::geom_text_repel(
      aes(label = model), size = 2.45, family = FONT_FAMILY,
      box.padding = 0.35, max.overlaps = 20L, show.legend = FALSE, seed = BENCHMARK_SEED
    ) +
    scale_colour_manual(values = TIER_COLORS, name = "Model Tier") +
    scale_x_continuous(
      limits = c(min(68, floor(min(cal_df$cov95, na.rm = TRUE) * 100 - 2)), 101),
      breaks = seq(50, 100, by = 5),
      labels = \(x) paste0(x, "%")
    ) +
    labs(
      title = "A. 95% Interval Calibration",
      subtitle = "Ideal: tight MIW inside shaded 92.5–97.5% band",
      x = "Empirical 95% Count Coverage",
      y = "Mean Interval Width (counts)"
    ) +
    theme_pub(base_size = 9.8) +
    theme(legend.position = "bottom", legend.justification = "center", legend.title.position = "top") +
    guides(colour = guide_legend(nrow = 2, byrow = TRUE, title.hjust = 0.5))

  hs_df <- scorecard |>
    dplyr::filter(regime == "spatial") |>
    dplyr::select(model, hs_eb_p10, hs_bym2_p10, hs_highe_p10) |>
    dplyr::mutate(label = label_model(model)) |>
    dplyr::arrange(hs_eb_p10) |>
    dplyr::mutate(label = factor(label, levels = label)) |>
    tidyr::pivot_longer(cols = c(hs_eb_p10, hs_bym2_p10, hs_highe_p10), names_to = "ref", values_to = "p10") |>
    dplyr::mutate(
      ref_lab = dplyr::recode(ref,
        "hs_eb_p10" = "EB-SMR",
        "hs_bym2_p10" = "BYM2 Full\n(Agreement)",
        "hs_highe_p10" = "High-E\nObserved"
      ),
      ref_lab = factor(ref_lab, levels = c("EB-SMR", "High-E\nObserved", "BYM2 Full\n(Agreement)"))
    )

  p5b <- ggplot(hs_df, aes(x = ref_lab, y = label, fill = p10)) +
    geom_tile(colour = "#FFFFFF", linewidth = 0.7) +
    geom_text(
      aes(label = sprintf("%.0f%%", 100 * p10), colour = p10 > 0.62),
      size = 2.8, family = FONT_FAMILY, fontface = "bold"
    ) +
    scale_fill_viridis_c(option = "mako", direction = -1, limits = c(0.35, 0.80), oob = scales::squish,
                         labels = scales::percent_format(accuracy = 1), name = "P@10%") +
    scale_colour_manual(values = c("FALSE" = "#111827", "TRUE" = "#FFFFFF"), guide = "none") +
    labs(
      title = "B. Top-10% Hotspot Precision",
      subtitle = "Scored against 3 independent references",
      x = NULL, y = NULL
    ) +
    theme_pub(base_size = 9.8) +
    theme(panel.grid = element_blank(), legend.position = "bottom")

  p5 <- (p5a | p5b) +
    patchwork::plot_layout(widths = c(1.15, 1.0)) +
    patchwork::plot_annotation(
      title = sprintf("Uncertainty Calibration & Hotspot Detection Utility (%s)", sp_cv_label),
      subtitle = sprintf("%s — Pure Poisson models under-cover due to overdispersion; Bayesian/conformal methods hold nominal 95%%", ds_title),
      caption = "BYM2 Full measures agreement with the full-data Bayesian reference (not independent ground truth); compare alongside EB-SMR and High-E observed rates.",
      theme = theme(
        plot.background = element_rect(fill = "#FFFFFF", colour = NA),
        plot.title = element_text(family = FONT_FAMILY, face = "bold", size = 13.5, colour = "#111827"),
        plot.subtitle = element_text(family = FONT_FAMILY, size = 10, colour = "#4B5563"),
        plot.caption = element_text(family = FONT_FAMILY, size = 8, colour = "#6B7280", hjust = 0)
      )
    )

  save_pub_plot(p5, fig_dir, sprintf("%s_fig5_calibration_hotspots", dataset_name), width = 12.0, height = 6.2)

  # -------------------------------------------------------------------------
  # FIG 6: Exploratory Spatial Cluster Atlas (EB-SMR | FDR-LISA | FDR-Gi*)
  # -------------------------------------------------------------------------
  eda_sf <- bundle$sf |>
    dplyr::left_join(eda$eda_tbl, by = join_by(id)) |>
    dplyr::mutate(
      eb_bin = bin_rr(eb_smr),
      lisa_cat = dplyr::case_when(
        !lisa_sig ~ "Not significant",
        lisa_quad == "High-High" ~ "High-High",
        lisa_quad == "Low-Low" ~ "Low-Low",
        lisa_quad == "High-Low" ~ "High-Low",
        lisa_quad == "Low-High" ~ "Low-High",
        .default = "Not significant"
      ),
      lisa_cat = factor(lisa_cat, levels = c("High-High", "High-Low", "Low-High", "Low-Low", "Not significant")),
      gi_cat = dplyr::case_when(
        gi_hotspot ~ "Hotspot (FDR < 0.05)",
        gi_coldspot ~ "Coldspot (FDR < 0.05)",
        .default = "Not significant"
      ),
      gi_cat = factor(gi_cat, levels = c("Hotspot (FDR < 0.05)", "Coldspot (FDR < 0.05)", "Not significant"))
    )

  p6a <- ggplot(eda_sf) +
    geom_sf(aes(fill = eb_bin), colour = poly_col, linewidth = poly_lw, show.legend = TRUE) +
    scale_fill_manual(values = RR_PALETTE, breaks = RR_LABELS, limits = RR_LABELS, drop = FALSE, name = "EB-SMR") +
    labs(title = "A. Empirical Bayes SMR") +
    theme_void(base_family = FONT_FAMILY, base_size = 9.5) +
    theme(plot.title = element_text(hjust = 0.5, face = "bold"), legend.position = "bottom") +
    guides(fill = guide_legend(nrow = 2, byrow = TRUE, title.position = "top", title.hjust = 0.5))
  p6a <- add_scale_bar_north(p6a, bundle$sf, km_len = km_bar)

  lisa_pal <- c(
    "High-High" = "#B2182B",
    "High-Low" = "#EF8A62",
    "Low-High" = "#67A9CF",
    "Low-Low" = "#2166AC",
    "Not significant" = "#E5E7EB"
  )
  p6b <- ggplot(eda_sf) +
    geom_sf(aes(fill = lisa_cat), colour = poly_col, linewidth = poly_lw, show.legend = TRUE) +
    scale_fill_manual(values = lisa_pal, breaks = levels(eda_sf$lisa_cat), limits = levels(eda_sf$lisa_cat), drop = FALSE, name = "LISA Cluster") +
    labs(title = sprintf("B. Local Moran's I (FDR<0.05, n=%d)", eda$lisa_sig_n)) +
    theme_void(base_family = FONT_FAMILY, base_size = 9.5) +
    theme(plot.title = element_text(hjust = 0.5, face = "bold"), legend.position = "bottom") +
    guides(fill = guide_legend(nrow = 2, byrow = TRUE, title.position = "top", title.hjust = 0.5))

  gi_pal <- c(
    "Hotspot (FDR < 0.05)" = "#C0392B",
    "Coldspot (FDR < 0.05)" = "#2166AC",
    "Not significant" = "#E5E7EB"
  )
  p6c <- ggplot(eda_sf) +
    geom_sf(aes(fill = gi_cat), colour = poly_col, linewidth = poly_lw, show.legend = TRUE) +
    scale_fill_manual(values = gi_pal, breaks = levels(eda_sf$gi_cat), limits = levels(eda_sf$gi_cat), drop = FALSE, name = "Getis-Ord Gi*") +
    labs(title = sprintf("C. Gi* Intensity (Hot=%d, Cold=%d)", eda$gi_hot_n, eda$gi_cold_n)) +
    theme_void(base_family = FONT_FAMILY, base_size = 9.5) +
    theme(plot.title = element_text(hjust = 0.5, face = "bold"), legend.position = "bottom") +
    guides(fill = guide_legend(nrow = 2, byrow = TRUE, title.position = "top", title.hjust = 0.5))

  p6 <- (p6a | p6b | p6c) +
    patchwork::plot_annotation(
      title = "Baseline Spatial Structure & FDR-Corrected Cluster Detection",
      subtitle = sprintf("%s — Global Moran's I = %.3f (p = %s) justifies explicit spatial modeling across all tiers",
                         ds_title, eda$moran_eb$statistic, eda$moran_eb$p_value),
      caption = paste0("Multiple-testing correction: Benjamini–Hochberg FDR < 0.05 on 999 conditional permutations (connected Queen contiguity).\n", crs_caption),
      theme = theme(
        plot.background = element_rect(fill = "#FFFFFF", colour = NA),
        plot.title = element_text(family = FONT_FAMILY, face = "bold", size = 14, colour = "#111827"),
        plot.subtitle = element_text(family = FONT_FAMILY, size = 10, colour = "#4B5563", margin = margin(b = 8)),
        plot.caption = element_text(family = FONT_FAMILY, size = 8, colour = "#6B7280", hjust = 0)
      )
    )

  save_pub_plot(p6, fig_dir, sprintf("%s_fig6_eda_clusters", dataset_name), width = 12.6, height = 5.4, emit_svg = emit_map_svg)
  cli::cli_alert_success("All 6 publication figures (300 DPI PNG + vector SVG) complete for {dataset_name}")
}

args <- commandArgs(trailingOnly = TRUE)
dataset_name <- if (length(args) == 0L) "glasgow" else args[1L]
build_all_pub_figures(dataset_name)
