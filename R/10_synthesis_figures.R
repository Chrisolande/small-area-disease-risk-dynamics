# Script 10: Cross-Model & Cross-Scale Synthesis Figures (fig11–fig14)
# Generates 4 publication-grade 300 DPI ragg PNG (+ SVG for vector plates):
#   fig11: Ensemble vs. BYM2 spatial disagreement map (with London inset)
#   fig12: Raw vs. split-conformal 95% calibration & Weighted Interval Score
#   fig13: bigDM regional heterogeneity (spatial SD & BYM2 mixing phi)
#   fig14: Cross-scale log-log runtime scaling (N = 271 -> 983 -> 6,791)

suppressPackageStartupMessages({
  library(sf)
  library(dplyr)
  library(tidyr)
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
source("R/plot_theme.R")
init_benchmark_env()

FIG_DIR <- file.path(PROJECT_ROOT, "outputs", "figures")
dir.create(FIG_DIR, recursive = TRUE, showWarnings = FALSE)

label_model <- pretty_model

theme_pub <- function(base_size = 10.5) {
  theme_minimal(base_size = base_size, base_family = FONT_FAMILY) +
    theme(
      plot.background = element_rect(fill = "#FFFFFF", colour = NA),
      panel.background = element_rect(fill = "#FFFFFF", colour = NA),
      plot.title = element_text(
        face = "bold", size = base_size + 3, colour = "#111827",
        margin = margin(b = 4)
      ),
      plot.subtitle = element_text(
        size = base_size - 0.5, colour = "#4B5563", margin = margin(b = 10)
      ),
      plot.caption = element_text(
        size = base_size - 2.5, colour = "#6B7280", hjust = 0,
        margin = margin(t = 10)
      ),
      plot.title.position = "plot",
      plot.caption.position = "plot",
      axis.title = element_text(
        face = "bold", size = base_size - 0.5, colour = "#374151"
      ),
      axis.text = element_text(size = base_size - 1, colour = "#374151"),
      panel.grid.major = element_line(colour = "#E5E7EB", linewidth = 0.4),
      panel.grid.minor = element_blank(),
      legend.title = element_text(
        face = "bold", size = base_size - 1, colour = "#374151"
      ),
      legend.text = element_text(size = base_size - 1.2, colour = "#374151"),
      strip.text = element_text(
        face = "bold", size = base_size, colour = "#111827",
        margin = margin(b = 6)
      ),
      plot.margin = margin(14, 18, 12, 14)
    )
}

save_fig_pair <- function(plot_obj, stem, width = 10, height = 6.2,
                          save_svg = TRUE) {
  png_path <- file.path(FIG_DIR, paste0(stem, ".png"))
  ragg::agg_png(png_path, width = width, height = height, units = "in", res = 300)
  print(plot_obj)
  grDevices::dev.off()
  if (save_svg) {
    svg_path <- file.path(FIG_DIR, paste0(stem, ".svg"))
    svglite::svglite(svg_path, width = width, height = height)
    print(plot_obj)
    grDevices::dev.off()
    cli::cli_inform("Exported {stem}.png (300 DPI) + .svg")
  } else {
    cli::cli_inform("Exported {stem}.png (300 DPI)")
  }
}

# -----------------------------------------------------------------------------
# Figure 11: Spatial disagreement & gain (t5_eq3_pool vs t2_bym2) + London inset
# -----------------------------------------------------------------------------
build_fig11_ensemble_gain <- function(bundle) {
  sf_df <- bundle$sf
  p_bym2 <- readRDS(file.path(PROJECT_ROOT, "outputs", "predictions", "england_spatial_t2_bym2.rds")) |>
    dplyr::arrange(match(id, sf_df$id))
  p_pool <- readRDS(file.path(PROJECT_ROOT, "outputs", "predictions", "england_spatial_t5_eq3_pool.rds")) |>
    dplyr::arrange(match(id, sf_df$id))

  pois_dev_i <- function(y, mu) {
    ms <- pmax(mu, 1e-8)
    2 * ifelse(y > 0, y * log(y / ms) - (y - ms), -(y - ms))
  }

  map_df <- sf_df |>
    dplyr::mutate(
      log_rr_ratio = pmax(pmin(log(pmax(p_pool$rr_hat, 1e-4) / pmax(p_bym2$rr_hat, 1e-4)), 0.35), -0.35),
      dev_gain = pois_dev_i(p_bym2$y_obs, p_bym2$mu_hat) - pois_dev_i(p_pool$y_obs, p_pool$mu_hat)
    )

  reg_gain <- map_df |>
    sf::st_drop_geometry() |>
    dplyr::summarise(
      mean_gain = mean(dev_gain),
      se_gain = stats::sd(dev_gain) / sqrt(dplyr::n()),
      n_msoa = dplyr::n(),
      .by = region
    ) |>
    dplyr::mutate(region = stats::reorder(region, mean_gain))

  lon_sf <- dplyr::filter(map_df, region == "London")

  p_eng <- ggplot(map_df) +
    geom_sf(aes(fill = log_rr_ratio), linewidth = 0, colour = NA) +
    scale_fill_gradient2(
      low = "#2166AC", mid = "#F7F7F7", high = "#B2182B",
      midpoint = 0, limits = c(-0.35, 0.35),
      name = expression(log(RR[Pool] / RR[BYM2]))
    ) +
    labs(
      title = "A. England MSOA Relative Risk Shift",
      subtitle = "Clamped to [-0.35, 0.35] (CRS: EPSG:27700)"
    ) +
    theme_void(base_size = 9.5, base_family = FONT_FAMILY) +
    theme(
      plot.title = element_text(face = "bold", size = 10.5, colour = "#111827"),
      plot.subtitle = element_text(size = 8.5, colour = "#4B5563"),
      legend.position = "bottom",
      legend.key.width = unit(1.2, "cm")
    )

  p_lon <- ggplot(lon_sf) +
    geom_sf(aes(fill = log_rr_ratio), linewidth = 0.04, colour = "#FFFFFF") +
    scale_fill_gradient2(
      low = "#2166AC", mid = "#F7F7F7", high = "#B2182B",
      midpoint = 0, limits = c(-0.35, 0.35), guide = "none"
    ) +
    labs(title = "B. Greater London Inset (N = 983)") +
    theme_void(base_size = 9.5, base_family = FONT_FAMILY) +
    theme(
      plot.title = element_text(face = "bold", size = 10.5, colour = "#111827"),
      panel.border = element_rect(colour = "#9CA3AF", fill = NA, linewidth = 0.6)
    )

  p_reg <- ggplot(reg_gain, aes(x = mean_gain, y = region)) +
    geom_vline(xintercept = 0, linetype = "dashed", colour = "#6B7280", linewidth = 0.5) +
    geom_errorbar(
      aes(xmin = mean_gain - 1.96 * se_gain, xmax = mean_gain + 1.96 * se_gain),
      width = 0.25, linewidth = 0.7, colour = "#1F78B4", orientation = "y"
    ) +
    geom_point(size = 2.8, colour = "#1F78B4") +
    labs(
      title = "C. Regional Deviance Gain (>0 favors Pool)",
      x = "Mean Δ Poisson Deviance (BYM2 − Pool)",
      y = NULL
    ) +
    theme_pub(base_size = 9.5) +
    theme(panel.grid.major.y = element_blank())

  d_dev_pool <- mean(p_pool$y_obs * log(pmax(p_pool$y_obs, 1e-8) / pmax(p_pool$mu_hat, 1e-8)) - (p_pool$y_obs - p_pool$mu_hat)) * 2 -
    mean(p_bym2$y_obs * log(pmax(p_bym2$y_obs, 1e-8) / pmax(p_bym2$mu_hat, 1e-8)) - (p_bym2$y_obs - p_bym2$mu_hat)) * 2
  d_rmse_pool <- sqrt(mean((p_pool$y_obs - p_pool$mu_hat)^2)) - sqrt(mean((p_bym2$y_obs - p_bym2$mu_hat)^2))

  fig <- (p_eng | (p_lon / p_reg)) +
    plot_layout(widths = c(1.15, 1.0)) +
    plot_annotation(
      title = "Spatial Disagreement & Gain: 3-Tier Log-Linear Pool vs. BYM2 (Spatial CV)",
      subtitle = sprintf("Equal 1/3 pool (BYM2 + SPAR-Forest + XGB-BYM2) vs. BYM2 across English regions (%+.3f mean deviance, %+.3f RMSE)",
                         d_dev_pool, d_rmse_pool),
      caption = "Source: England MSOA benchmark (N = 6,791; Leave-Region-Out CV). Positive values in Panel C indicate lower deviance for t5_eq3_pool.",
      theme = theme(
        plot.title = element_text(face = "bold", size = 13.5, family = FONT_FAMILY, colour = "#111827"),
        plot.subtitle = element_text(size = 10, family = FONT_FAMILY, colour = "#4B5563"),
        plot.caption = element_text(size = 8, family = FONT_FAMILY, colour = "#6B7280", hjust = 0)
      )
    )
  save_fig_pair(fig, "england_fig11_ensemble_gain_map", width = 11.5, height = 6.8, save_svg = FALSE)
}

# -----------------------------------------------------------------------------
# Figure 12: Raw vs. Split-Conformal 95% Calibration & WIS
# -----------------------------------------------------------------------------
build_fig12_conformal_wis <- function(score_df) {
  sp <- score_df |>
    dplyr::filter(regime == "spatial") |>
    dplyr::mutate(
      m_lbl = label_model(model),
      m_lbl = stats::reorder(m_lbl, -wis95)
    )

  cov_long <- sp |>
    dplyr::select(m_lbl, tier, raw = cov95, conformal = cov95_conf) |>
    tidyr::pivot_longer(c(raw, conformal), names_to = "type", values_to = "cov") |>
    dplyr::mutate(type = dplyr::recode(type, raw = "Raw 95% PI", conformal = "Split-Conformal 95% PI"))

  p_cov <- ggplot(sp, aes(y = m_lbl)) +
    geom_vline(xintercept = 0.95, linetype = "dashed", colour = "#111827", linewidth = 0.5) +
    geom_segment(aes(x = cov95, xend = cov95_conf, yend = m_lbl), colour = "#9CA3AF", linewidth = 0.7) +
    geom_point(data = cov_long, aes(x = cov, shape = type, colour = tier), size = 2.8) +
    scale_colour_manual(values = TIER_COLORS, name = "Model Tier") +
    scale_shape_manual(values = c("Raw 95% PI" = 1, "Split-Conformal 95% PI" = 16), name = "Interval Type") +
    scale_x_continuous(labels = scales::percent_format(accuracy = 1), limits = c(0.77, 1.0)) +
    labs(
      title = "A. Empirical 95% Coverage",
      x = "Coverage (target = 95%)",
      y = NULL
    ) +
    theme_pub(base_size = 9.5) +
    theme(panel.grid.major.y = element_blank(), legend.position = "bottom")

  p_wis <- ggplot(sp, aes(x = wis95, y = m_lbl, fill = tier)) +
    geom_col(width = 0.72, alpha = 0.92) +
    geom_text(aes(label = sprintf("%.3f", wis95)), hjust = -0.12, size = 2.9, colour = "#111827", family = FONT_FAMILY) +
    scale_fill_manual(values = TIER_COLORS, guide = "none") +
    scale_x_continuous(expand = expansion(mult = c(0, 0.16))) +
    labs(
      title = "B. Weighted Interval Score (WIS, lower = better)",
      x = "Mean WIS (Bracher et al. 2021)",
      y = NULL
    ) +
    theme_pub(base_size = 9.5) +
    theme(axis.text.y = element_blank(), panel.grid.major.y = element_blank())

  gcn_c <- sp$cov95[sp$model == "t4b_gcn"][1L]
  gat_c <- sp$cov95[sp$model == "t4b_nb_gat"][1L]
  pool_w <- sp$wis95[sp$model == "t5_eq3_pool"][1L]
  pool_cw <- sp$miw95_conf[sp$model == "t5_eq3_pool"][1L]
  sub_12 <- sprintf(
    "NB-GATv2 lifts GNN coverage (%.1f%% → %.1f%%); t5_eq3_pool raw WIS = %.3f, NB-conformal width = %.2f",
    100 * gcn_c, 100 * gat_c, pool_w, pool_cw
  )

  fig <- (p_cov | p_wis) +
    plot_layout(widths = c(1.25, 1.0), guides = "collect") +
    plot_annotation(
      title = "Uncertainty Calibration & Proper Scoring: England Spatial CV (N = 6,791)",
      subtitle = sub_12,
      caption = "Source: England MSOA benchmark scorecard (outputs/metrics/england_scorecard.csv).",
      theme = theme(
        plot.title = element_text(face = "bold", size = 13.5, family = FONT_FAMILY, colour = "#111827"),
        plot.subtitle = element_text(size = 10, family = FONT_FAMILY, colour = "#4B5563"),
        plot.caption = element_text(size = 8, family = FONT_FAMILY, colour = "#6B7280", hjust = 0),
        legend.position = "bottom",
        legend.box = "vertical",
        legend.margin = margin(t = 2, b = 2)
      )
    )
  save_fig_pair(fig, "england_fig12_conformal_wis", width = 11.2, height = 6.2, save_svg = TRUE)
}

# -----------------------------------------------------------------------------
# Figure 13: bigDM Adaptive Regional Heterogeneity (Urdangarin et al. 2024)
# -----------------------------------------------------------------------------
build_fig13_bigdm_regions <- function(bundle) {
  bigdm <- readRDS(file.path(PROJECT_ROOT, "outputs", "metrics", "england_bigdm_regions.rds"))
  rs <- bigdm$region_summary |>
    dplyr::mutate(region = stats::reorder(region, spatial_sd))

  reg_sf <- bundle$sf |>
    dplyr::mutate(region_chr = as.character(region)) |>
    dplyr::left_join(bigdm$region_summary, by = dplyr::join_by(region_chr == region))

  p_map <- ggplot(reg_sf) +
    geom_sf(aes(fill = spatial_sd), colour = NA, linewidth = 0) +
    scale_fill_viridis_c(option = "mako", direction = -1, name = "Posterior\nSpatial SD") +
    labs(
      title = "A. Regional Posterior Spatial SD",
      subtitle = sprintf("9 partitioned models (k=1 overlap) in %.1fs", bigdm$total_runtime_sec)
    ) +
    theme_void(base_size = 9.5, base_family = FONT_FAMILY) +
    theme(
      plot.title = element_text(face = "bold", size = 10.5, colour = "#111827"),
      plot.subtitle = element_text(size = 8.5, colour = "#4B5563"),
      legend.position = "right"
    )

  p_bar <- ggplot(rs, aes(x = spatial_sd, y = region, fill = phi_mixing)) +
    geom_col(width = 0.7) +
    geom_text(aes(label = sprintf("SD=%.3f  (φ=%.2f)", spatial_sd, phi_mixing)),
              hjust = -0.06, size = 2.9, colour = "#111827", family = FONT_FAMILY) +
    scale_fill_viridis_c(option = "plasma", limits = c(0, 0.7), name = "BYM2 φ\n(structured)") +
    scale_x_continuous(limits = c(0, 0.95)) +
    labs(
      title = "B. Regional Variance & Mixing Parameter (φ)",
      x = "Posterior Spatial SD",
      y = NULL
    ) +
    theme_pub(base_size = 9.5) +
    theme(panel.grid.major.y = element_blank())

  fig <- (p_map | p_bar) +
    plot_layout(widths = c(1.0, 1.25)) +
    plot_annotation(
      title = "Divide-and-Conquer Regional Heterogeneity (bigDM, Urdangarin et al. 2024)",
      subtitle = "Spatial SD nearly doubles from London (0.356) to South West (0.666); structured mixing φ spans 0.114 (NE) to 0.558 (SE)",
      caption = "Source: outputs/metrics/england_bigdm_regions.rds (total runtime 90.9s, peak RSS 515 MB).",
      theme = theme(
        plot.title = element_text(face = "bold", size = 13.5, family = FONT_FAMILY, colour = "#111827"),
        plot.subtitle = element_text(size = 10, family = FONT_FAMILY, colour = "#4B5563"),
        plot.caption = element_text(size = 8, family = FONT_FAMILY, colour = "#6B7280", hjust = 0)
      )
    )
  save_fig_pair(fig, "england_fig13_bigdm_regions", width = 11.2, height = 6.0, save_svg = FALSE)
}

# -----------------------------------------------------------------------------
# Figure 14: Cross-Scale Log-Log Runtime Scaling (N = 271 -> 983 -> 6,791)
# -----------------------------------------------------------------------------
build_fig14_scaling <- function() {
  gl <- utils::read.csv(file.path(PROJECT_ROOT, "outputs", "metrics", "glasgow_scorecard.csv")) |>
    dplyr::filter(regime == "random")
  en <- utils::read.csv(file.path(PROJECT_ROOT, "outputs", "metrics", "england_scorecard.csv")) |>
    dplyr::filter(regime == "random")
  lon <- readRDS(file.path(PROJECT_ROOT, "outputs", "metrics", "london_leroux_scaling.rds"))
  bigdm <- readRDS(file.path(PROJECT_ROOT, "outputs", "metrics", "england_bigdm_regions.rds"))

  pick_rt <- function(df, m) {
    v <- df$total_runtime_sec[df$model == m]
    if (length(v) == 0L) NA_real_ else v[1L]
  }

  scale_df <- tibble::tribble(
    ~n_areas, ~engine,                     ~seconds,    ~run_type,
    271,      "R-INLA BYM2 (5-fold CV)",   pick_rt(gl, "t2_bym2"),             "5-fold Random CV",
    6791,     "R-INLA BYM2 (5-fold CV)",   pick_rt(en, "t2_bym2"),             "5-fold Random CV",
    271,      "CARBayes 1-ch (5-fold CV)", pick_rt(gl, "t2_leroux"),           "5-fold Random CV",
    271,      "PyTorch NB-GATv2 (T4)",     pick_rt(gl, "t4b_nb_gat"),          "5-fold Random CV",
    6791,     "PyTorch NB-GATv2 (T4)",     pick_rt(en, "t4b_nb_gat"),          "5-fold Random CV",
    271,      "Dual-Graph BYM2 (INLA)",    pick_rt(gl, "t4a_dualgraph"),       "5-fold Random CV",
    6791,     "Dual-Graph BYM2 (INLA)",    pick_rt(en, "t4a_dualgraph"),       "5-fold Random CV",
    271,      "XGB-BYM2 (fusion)",         pick_rt(gl, "t3_xgb_bym2"),         "5-fold Random CV",
    6791,     "XGB-BYM2 (fusion)",         pick_rt(en, "t3_xgb_bym2"),         "5-fold Random CV",
    983,      "R-INLA BYM2 (1-fit)",       lon$inla_sec,                       "Single full-data fit",
    983,      "CARBayes 1-ch (1-fit)",     lon$carbayes_1chain_sec,            "Single full-data fit",
    983,      "CARBayes 2-ch (1-fit)",     lon$carbayes_2chain_sec,            "Single full-data fit",
    6791,     "bigDM 9-region (1-fit)",    bigdm$total_runtime_sec,            "Single full-data fit"
  ) |>
    dplyr::filter(is.finite(seconds))

  eng_pal <- c(
    "R-INLA BYM2 (5-fold CV)"   = "#008080",
    "R-INLA BYM2 (1-fit)"       = "#0F766E",
    "CARBayes 1-ch (5-fold CV)" = "#DC2626",
    "CARBayes 1-ch (1-fit)"     = "#EF4444",
    "CARBayes 2-ch (1-fit)"     = "#991B1B",
    "bigDM 9-region (1-fit)"    = "#1F78B4",
    "PyTorch NB-GATv2 (T4)"     = "#7570B3",
    "Dual-Graph BYM2 (INLA)"    = "#4C1D95",
    "XGB-BYM2 (fusion)"         = "#D95F02"
  )

  p <- ggplot(scale_df, aes(x = n_areas, y = seconds, colour = engine, group = engine)) +
    geom_line(linewidth = 0.85, alpha = 0.85) +
    geom_point(aes(shape = run_type), size = 3.2) +
    ggrepel::geom_text_repel(
      data = dplyr::slice_max(scale_df, n_areas, by = engine),
      aes(label = sprintf("%s (%.0fs)", engine, seconds)),
      size = 2.8, family = FONT_FAMILY, nudge_x = 0.06, direction = "y",
      hjust = 0, segment.size = 0.3, segment.colour = "#9CA3AF", max.overlaps = 20
    ) +
    scale_colour_manual(values = eng_pal, guide = "none") +
    scale_shape_manual(values = c("5-fold Random CV" = 16, "Single full-data fit" = 17), name = "Timing Scope") +
    scale_x_log10(
      breaks = c(271, 983, 6791),
      labels = c("Glasgow\n(N = 271)", "London\n(N = 983)", "England\n(N = 6,791)"),
      expand = expansion(mult = c(0.08, 0.58))
    ) +
    scale_y_log10(
      breaks = c(1, 10, 60, 300, 1800, 3600),
      labels = c("1s", "10s", "1m", "5m", "30m", "1h")
    ) +
    labs(
      title = "Cross-Scale Compute Wall: Log-Log Runtime (N = 271 → 983 → 6,791)",
      subtitle = "Separate series for 5-fold Random CV totals (circles) vs. single full-data fits (triangles)",
      x = "Number of Areal Units (log scale)",
      y = "Wall-Clock Runtime (log scale)",
      caption = "Source: Glasgow & England random CV scorecards, london_leroux_scaling.rds, and england_bigdm_regions.rds. Hardware mixes local CPU, Kaggle 4-vCPU, and Tesla T4 GPU."
    ) +
    theme_pub(base_size = 10) +
    theme(legend.position = "bottom")

  save_fig_pair(p, "cross_fig14_scaling_frontier", width = 10.6, height = 6.2, save_svg = TRUE)
}

cli::cli_h2("Generating synthesis figures (fig11–fig14)")
bundle_en <- readRDS(file.path(PROJECT_ROOT, "data", "processed", "england_bundle.rds"))
score_en <- utils::read.csv(file.path(PROJECT_ROOT, "outputs", "metrics", "england_scorecard.csv"))

build_fig11_ensemble_gain(bundle_en)
build_fig12_conformal_wis(score_en)
build_fig13_bigdm_regions(bundle_en)
build_fig14_scaling()
cli::cli_alert_success("All 4 synthesis figures (fig11–fig14) complete.")
