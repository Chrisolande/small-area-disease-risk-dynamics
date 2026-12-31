# Canonical visual grammar, model/family labels, and 300 DPI ragg export helper.
# Sourced by R/report_helpers.R and all figure scripts (07, 09, 10, 11b, 12, 13).

FONT_FAMILY <- "Lato"

TIER_COLORS <- c(
  "Tier 1: Classical"           = "#1B365D",
  "Tier 2: Bayesian / GAM"      = "#008080",
  "Tier 3: Spatial ML / Hybrid" = "#D95F02",
  "Tier 4: Deep / Dual-Graph"   = "#7570B3",
  "Tier 5: Ensemble"            = "#1F78B4"
)

MODEL_LABELS <- c(
  "t1_glm"            = "Poisson GLM",
  "t1_nb_glm"         = "Negative Binomial GLM",
  "t1_sar"            = "Spatial Lag (SAR)",
  "t1_sem"            = "Spatial Error (SEM)",
  "t2_bym2"           = "BYM2 (R-INLA)",
  "t2_leroux"         = "Leroux CAR (MCMC)",
  "t2_pspline_gam"    = "2D P-Spline GAM (Pois)",
  "t2_pspline_nb_gam" = "2D P-Spline GAM (NB)",
  "t2_rw2_smooth"     = "RW2 Smooth Surface",
  "t3_xgb_raw"        = "XGBoost (covariates only)",
  "t3_xgb_spatial"    = "Spatial XGBoost",
  "t3_rf_spatial"     = "Spatial Random Forest",
  "t3_spar_forest_r1" = "SPAR-Forest (R=1 ablation)",
  "t3_spar_nobk"      = "SPAR-Forest (no Berkson)",
  "t3_spar_forest"    = "SPAR-Forest",
  "t3_xgb_bym2"       = "XGB-BYM2",
  "t4a_dualgraph"     = "Dual-Graph BYM2",
  "t4a_gatv2_bym2"    = "GATv2-BYM2",
  "t4a_geoknn_ctrl"   = "Geo-kNN BYM2 Control",
  "t4b_gcn"           = "Poisson GCN",
  "t4b_nb_gat"        = "NB-GATv2",
  "t5_eq3_pool"       = "3-Model Log-Linear Pool",
  "t5_prespec_pool"   = "Pre-Spec Family Pool",
  "t5_stack_loo"      = "Nested Bayesian Stack"
)

FAMILY_LABELS <- c(
  "Tier 1: Classical"           = "Econometrics",
  "Tier 2: Bayesian / GAM"      = "Bayesian / GAM",
  "Tier 3: Spatial ML / Hybrid" = "Spatial ML & Hybrid",
  "Tier 4: Deep / Dual-Graph"   = "Deep / Dual-Graph",
  "Tier 5: Ensemble"            = "Ensemble / Stacking"
)

pretty_model <- function(m) {
  out <- MODEL_LABELS[as.character(m)]
  ifelse(is.na(out), as.character(m), unname(out))
}

pretty_family <- function(f) {
  out <- FAMILY_LABELS[as.character(f)]
  ifelse(is.na(out), as.character(f), unname(out))
}

theme_pub <- function(base_size = 10.5) {
  ggplot2::theme_minimal(base_size = base_size, base_family = FONT_FAMILY) +
    ggplot2::theme(
      plot.background = ggplot2::element_rect(fill = "#FFFFFF", colour = NA),
      panel.background = ggplot2::element_rect(fill = "#FFFFFF", colour = NA),
      plot.title = ggplot2::element_text(
        face = "bold", size = base_size + 2.8, colour = "#111827",
        margin = ggplot2::margin(b = 4)
      ),
      plot.subtitle = ggplot2::element_text(
        size = base_size - 0.5, colour = "#4B5563", margin = ggplot2::margin(b = 10)
      ),
      plot.caption = ggplot2::element_text(
        size = base_size - 2.4, colour = "#6B7280", hjust = 0,
        margin = ggplot2::margin(t = 9)
      ),
      plot.title.position = "plot",
      plot.caption.position = "plot",
      axis.title = ggplot2::element_text(
        face = "bold", size = base_size - 0.5, colour = "#374151"
      ),
      axis.text = ggplot2::element_text(size = base_size - 1, colour = "#374151"),
      panel.grid.major = ggplot2::element_line(colour = "#E5E7EB", linewidth = 0.4),
      panel.grid.minor = ggplot2::element_blank(),
      legend.title = ggplot2::element_text(
        face = "bold", size = base_size - 1, colour = "#374151"
      ),
      legend.text = ggplot2::element_text(size = base_size - 1.2, colour = "#374151"),
      strip.text = ggplot2::element_text(
        face = "bold", size = base_size - 0.2, colour = "#111827",
        margin = ggplot2::margin(b = 6)
      ),
      plot.margin = ggplot2::margin(12, 16, 10, 12)
    )
}

save_pub_png <- function(plot_obj, filename, width = 10.8, height = 5.4, dpi = 300, fig_dir = "outputs/figures") {
  dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)
  out_path <- file.path(fig_dir, filename)
  if (requireNamespace("ragg", quietly = TRUE)) {
    ggplot2::ggsave(out_path, plot_obj, device = ragg::agg_png, width = width, height = height, dpi = dpi, bg = "white")
  } else {
    ggplot2::ggsave(out_path, plot_obj, width = width, height = height, dpi = dpi, bg = "white")
  }
  cli::cli_inform("Exported {out_path} ({dpi} DPI)")
  invisible(out_path)
}

save_pub_plot <- function(plot_obj, stem, width = 10.8, height = 5.4, emit_svg = FALSE, fig_dir = "outputs/figures") {
  save_pub_png(plot_obj, paste0(stem, ".png"), width = width, height = height, dpi = 300, fig_dir = fig_dir)
  if (isTRUE(emit_svg)) {
    svg_path <- file.path(fig_dir, paste0(stem, ".svg"))
    ggplot2::ggsave(svg_path, plot_obj, width = width, height = height, bg = "white")
  }
  invisible(file.path(fig_dir, paste0(stem, ".png")))
}
