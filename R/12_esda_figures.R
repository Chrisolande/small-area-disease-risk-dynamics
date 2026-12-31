# Upgraded publication-grade ESDA visuals for Chapter 4 using ggridges, ggdist,
# theoretical Poisson funnel limits, density-contoured Moran scatterplots, and lollipops.

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(tibble)
  library(ggplot2)
  library(ggridges)
  library(ggdist)
  library(patchwork)
  library(scales)
  library(spdep)
  library(sf)
})

set.seed(20261229L)

col_navy   <- "#1B365D"
col_teal   <- "#0D9488"
col_orange <- "#D95F02"
col_red    <- "#B91C1C"
col_blue   <- "#1D4ED8"
col_amber  <- "#D97706"
col_slate  <- "#64748B"
col_muted  <- "#CBD5E1"

base_theme <- function(base_size = 11) {
  theme_minimal(base_size = base_size) +
    theme(
      plot.title = element_text(face = "bold", size = base_size + 2, color = "#0F172A"),
      plot.subtitle = element_text(size = base_size - 1, color = "#475569", margin = margin(b = 8)),
      strip.text = element_text(face = "bold", size = base_size - 0.5, color = "#0F172A"),
      panel.grid.minor = element_blank(),
      panel.grid.major = element_line(color = "#E2E8F0", linewidth = 0.35),
      plot.caption = element_text(size = base_size - 2.5, color = "#64748B", hjust = 0)
    )
}

glasgow_bundle <- readRDS("data/processed/glasgow_bundle.rds")
england_bundle <- readRDS("data/processed/england_bundle.rds")
glasgow_eda    <- readRDS("outputs/metrics/glasgow_eda_diagnostics.rds")
england_eda    <- readRDS("outputs/metrics/england_eda_diagnostics.rds")

# ------------------------------------------------------------------------------
# 1. Funnel Plot with Theoretical Poisson 95%/99.8% Limits + Shrinkage Vectors
# ------------------------------------------------------------------------------
cat("Building ch4_target_smr_vs_eb.png...\n")
make_funnel_panel <- function(eda_tbl, title_text, subtitle_text, e_min, e_max, n_vec = 60L) {
  e_seq <- 10^seq(log10(e_min), log10(e_max), length.out = 250)
  bounds <- tibble::tibble(
    E = e_seq,
    lo95 = pmax(0, 1 - 1.96 / sqrt(e_seq)),
    hi95 = 1 + 1.96 / sqrt(e_seq),
    lo998 = pmax(0, 1 - 3.09 / sqrt(e_seq)),
    hi998 = 1 + 3.09 / sqrt(e_seq)
  )
  # Highlight the largest shrinkage shifts for visual clarity
  shifts <- eda_tbl |>
    dplyr::mutate(shift_mag = abs(smr - eb_smr)) |>
    dplyr::slice_max(order_by = shift_mag, n = n_vec, with_ties = FALSE)

  ggplot() +
    geom_ribbon(data = bounds, aes(x = E, ymin = lo998, ymax = hi998),
                fill = "#E2E8F0", alpha = 0.55) +
    geom_ribbon(data = bounds, aes(x = E, ymin = lo95, ymax = hi95),
                fill = "#CBD5E1", alpha = 0.55) +
    geom_line(data = bounds, aes(x = E, y = hi95), linetype = "dashed", color = col_slate, linewidth = 0.5) +
    geom_line(data = bounds, aes(x = E, y = lo95), linetype = "dashed", color = col_slate, linewidth = 0.5) +
    geom_hline(yintercept = 1.0, color = "#0F172A", linewidth = 0.55) +
    geom_point(data = eda_tbl, aes(x = E_obs, y = eb_smr),
               color = col_teal, alpha = 0.25, size = 0.85) +
    geom_segment(data = shifts,
                 aes(x = E_obs, xend = E_obs, y = smr, yend = eb_smr),
                 color = col_orange, alpha = 0.6, linewidth = 0.45,
                 arrow = arrow(length = unit(1.4, "mm"), type = "closed")) +
    geom_point(data = shifts, aes(x = E_obs, y = smr),
               color = col_orange, size = 1.35, alpha = 0.85) +
    scale_x_log10(labels = scales::label_number(accuracy = 1)) +
    labs(title = title_text, subtitle = subtitle_text,
         x = "Expected count E (log10 scale)", y = "Relative risk ratio (SMR / EB-SMR)") +
    base_theme(10.5)
}

p_fun_gl <- make_funnel_panel(
  glasgow_eda$eda_tbl,
  "Greater Glasgow (N = 271)",
  "Dense expected counts (min E = 47.6) keep shrinkage minimal",
  min(glasgow_eda$eda_tbl$E_obs) * 0.9, max(glasgow_eda$eda_tbl$E_obs) * 1.1, n_vec = 30L
)
p_fun_en <- make_funnel_panel(
  england_eda$eda_tbl,
  "England MSOA (N = 6,791)",
  "Low-E tail swings violently; arrows show top 80 EB shrinkage shifts",
  min(england_eda$eda_tbl$E_obs) * 0.9, max(england_eda$eda_tbl$E_obs) * 1.1, n_vec = 80L
)

p_funnel <- (p_fun_gl + p_fun_en) +
  plot_annotation(
    title = "Poisson Control-Limit Funnel and Empirical Bayes Shrinkage",
    subtitle = "Shaded bands show theoretical 95% and 99.8% Poisson limits around RR = 1.0 | Teal: EB-SMR | Orange arrows: raw SMR pulled inward",
    theme = theme(
      plot.title = element_text(face = "bold", size = 13.5, color = "#0F172A"),
      plot.subtitle = element_text(size = 10, color = "#475569")
    )
  )

ggplot2::ggsave("outputs/figures/ch4_target_smr_vs_eb.png", p_funnel,
                width = 11.2, height = 5.1, dpi = 240, bg = "white")

# ------------------------------------------------------------------------------
# 2. Split-Triangle Spearman Correlation Matrix (Bubbles + Significance Stars)
# ------------------------------------------------------------------------------
cat("Building ch4_covariate_correlations.png...\n")
plot_split_cor <- function(df, vars, nice_names, title_text) {
  sub <- df[, vars, drop = FALSE]
  colnames(sub) <- nice_names
  k <- length(nice_names)
  rows <- list()
  for (i in seq_len(k)) {
    for (j in seq_len(k)) {
      ct <- stats::cor.test(sub[[i]], sub[[j]], method = "spearman", exact = FALSE)
      r <- unname(ct$estimate)
      p <- ct$p.value
      stars <- dplyr::case_when(
        i == j ~ "",
        p < 0.001 ~ "***",
        p < 0.01 ~ "**",
        p < 0.05 ~ "*",
        TRUE ~ ""
      )
      rows[[length(rows) + 1]] <- tibble::tibble(
        i = i, j = j,
        v1 = nice_names[i], v2 = nice_names[j],
        rho = r, stars = stars,
        part = dplyr::case_when(i > j ~ "lower", i < j ~ "upper", TRUE ~ "diag")
      )
    }
  }
  cdf <- dplyr::bind_rows(rows) |>
    dplyr::mutate(
      v1 = factor(v1, levels = nice_names),
      v2 = factor(v2, levels = rev(nice_names))
    )

  ggplot(cdf, aes(x = v1, y = v2)) +
    geom_tile(fill = "white", color = "#E2E8F0", linewidth = 0.45) +
    geom_point(data = dplyr::filter(cdf, part == "lower"),
               aes(size = abs(rho), color = rho), alpha = 0.92) +
    geom_text(data = dplyr::filter(cdf, part == "upper"),
              aes(label = sprintf("%.2f%s", rho, stars), color = rho),
              size = 3.25, fontface = "bold") +
    geom_text(data = dplyr::filter(cdf, part == "diag"),
              aes(label = v1), size = 2.9, fontface = "bold", color = "#334155") +
    scale_size_continuous(range = c(2.5, 11.5), guide = "none") +
    scale_color_gradient2(low = col_orange, mid = "#94A3B8", high = col_teal,
                          midpoint = 0, limits = c(-1, 1), name = "Spearman\nrho") +
    coord_fixed() +
    labs(title = title_text, x = NULL, y = NULL) +
    base_theme(10.5) +
    theme(
      axis.text = element_blank(),
      panel.grid = element_blank(),
      plot.title = element_text(face = "bold", size = 11.5, hjust = 0.5)
    )
}

gl_cor_df <- sf::st_drop_geometry(glasgow_bundle$sf) |>
  dplyr::mutate(eb_smr = glasgow_eda$eda_tbl$eb_smr)
en_cor_df <- sf::st_drop_geometry(england_bundle$sf) |>
  dplyr::mutate(eb_smr = england_eda$eda_tbl$eb_smr)

p_cor_gl <- plot_split_cor(
  gl_cor_df,
  c("y", "eb_smr", "pm10", "jsa", "price"),
  c("Count Y", "EB-SMR", "PM10", "JSA", "Price"),
  "Greater Glasgow (N = 271)"
)
p_cor_en <- plot_split_cor(
  en_cor_df,
  c("y", "eb_smr", "isol", "nh", "hdd", "airq"),
  c("Count Y", "EB-SMR", "Isolation", "Care Homes", "Housing\nDens.", "Air\nQuality"),
  "England MSOA (N = 6,791)"
)

p_cor <- (p_cor_gl + p_cor_en) +
  plot_layout(guides = "collect") +
  plot_annotation(
    title = "Split-Triangle Spearman Correlation Structure",
    subtitle = "Lower triangle: effect size and direction | Upper triangle: Spearman rho (* p<0.05, ** p<0.01, *** p<0.001)",
    theme = theme(
      plot.title = element_text(face = "bold", size = 13.5, color = "#0F172A"),
      plot.subtitle = element_text(size = 10, color = "#475569")
    )
  )

ggplot2::ggsave("outputs/figures/ch4_covariate_correlations.png", p_cor,
                width = 11.0, height = 5.4, dpi = 240, bg = "white")

# ------------------------------------------------------------------------------
# 3. Gradient Ridgeline + Quantile Interval Plots (Regions & Urban-Rural)
# ------------------------------------------------------------------------------
cat("Building ch4_england_urban_rural_regions.png...\n")
en_strat <- sf::st_drop_geometry(england_bundle$sf) |>
  dplyr::mutate(eb_smr = england_eda$eda_tbl$eb_smr) |>
  dplyr::filter(eb_smr <= 2.75)

reg_counts <- en_strat |> dplyr::count(region)
p_reg <- en_strat |>
  dplyr::left_join(reg_counts, by = dplyr::join_by(region)) |>
  dplyr::mutate(label = sprintf("%s (n=%s)", region, scales::comma(n))) |>
  dplyr::mutate(label = stats::reorder(label, eb_smr, FUN = stats::median)) |>
  ggplot(aes(x = eb_smr, y = label, fill = after_stat(x))) +
  ggridges::geom_density_ridges_gradient(
    scale = 1.35, rel_min_height = 0.01, color = "white", linewidth = 0.45, alpha = 0.92
  ) +
  ggdist::stat_pointinterval(
    aes(fill = NULL), point_size = 1.9, .width = c(0.5, 0.9), color = "#0F172A", linewidth = 0.7
  ) +
  geom_vline(xintercept = 1.0, linetype = "dashed", color = "#0F172A", linewidth = 0.6) +
  scale_fill_viridis_c(option = "mako", direction = -1, name = "EB-SMR") +
  scale_x_continuous(limits = c(0.15, 2.55), expand = c(0, 0)) +
  labs(title = "By Official ONS Region",
       subtitle = "Dots mark median; thick/thin bars show 50% and 90% intervals",
       x = "Empirical Bayes SMR", y = NULL) +
  base_theme(10) +
  theme(legend.position = "none")

ur_counts <- en_strat |> dplyr::count(urban_rural)
p_ur <- en_strat |>
  dplyr::left_join(ur_counts, by = dplyr::join_by(urban_rural)) |>
  dplyr::mutate(label = sprintf("%s (n=%s)", urban_rural, scales::comma(n))) |>
  dplyr::mutate(label = stats::reorder(label, eb_smr, FUN = stats::median)) |>
  ggplot(aes(x = eb_smr, y = label, fill = after_stat(x))) +
  ggridges::geom_density_ridges_gradient(
    scale = 1.35, rel_min_height = 0.01, color = "white", linewidth = 0.45, alpha = 0.92
  ) +
  ggdist::stat_pointinterval(
    aes(fill = NULL), point_size = 1.9, .width = c(0.5, 0.9), color = "#0F172A", linewidth = 0.7
  ) +
  geom_vline(xintercept = 1.0, linetype = "dashed", color = "#0F172A", linewidth = 0.6) +
  scale_fill_viridis_c(option = "viridis", direction = -1, name = "EB-SMR") +
  scale_x_continuous(limits = c(0.15, 2.55), expand = c(0, 0)) +
  labs(title = "By ONS Urban-Rural Class",
       subtitle = "Monotonic drop from major conurbations to sparse rural villages",
       x = "Empirical Bayes SMR", y = NULL) +
  base_theme(10) +
  theme(legend.position = "none")

p_strat <- (p_reg + p_ur) +
  plot_annotation(
    title = "Regional and Urban-Rural Risk Distributions (England COVID-19 Wave 1)",
    subtitle = "Full ridgeline densities expose tail skew and regime shifts masked by summary means | Dashed line marks RR = 1.0",
    theme = theme(
      plot.title = element_text(face = "bold", size = 13.5, color = "#0F172A"),
      plot.subtitle = element_text(size = 10, color = "#475569")
    )
  )

ggplot2::ggsave("outputs/figures/ch4_england_urban_rural_regions.png", p_strat,
                width = 12.2, height = 5.6, dpi = 240, bg = "white")

# ------------------------------------------------------------------------------
# 4. Density-Contoured Moran Scatterplots with Quadrant Badges & Marginal Rugs
# ------------------------------------------------------------------------------
cat("Building ch4_moran_scatterplots.png...\n")
make_moran_panel <- function(bundle, eda_obj, title_text) {
  z <- as.numeric(scale(eda_obj$eda_tbl$eb_smr))
  wz <- spdep::lag.listw(bundle$lw_queen_w, z)
  quad <- dplyr::if_else(eda_obj$eda_tbl$lisa_sig, as.character(eda_obj$eda_tbl$lisa_quad), "Not sig. (FDR>=0.05)")
  df <- tibble::tibble(
    z = z, wz = wz,
    quad = factor(quad, levels = c("High-High", "Low-Low", "High-Low", "Low-High", "Not sig. (FDR>=0.05)"))
  )
  qc <- df |> dplyr::count(quad) |> tibble::deframe()
  get_n <- function(k) if (is.na(qc[k])) 0L else as.integer(qc[k])

  xlim <- stats::quantile(z, c(0.002, 0.998))
  ylim <- stats::quantile(wz, c(0.002, 0.998))
  pad_x <- diff(xlim) * 0.08
  pad_y <- diff(ylim) * 0.08

  badges <- tibble::tibble(
    x = c(xlim[2] - pad_x * 0.2, xlim[1] + pad_x * 0.2, xlim[2] - pad_x * 0.2, xlim[1] + pad_x * 0.2),
    y = c(ylim[2] - pad_y * 0.2, ylim[1] + pad_y * 0.2, ylim[1] + pad_y * 0.2, ylim[2] - pad_y * 0.2),
    hjust = c(1, 0, 1, 0),
    vjust = c(1, 0, 0, 1),
    label = c(
      sprintf("HH: %d", get_n("High-High")),
      sprintf("LL: %d", get_n("Low-Low")),
      sprintf("HL: %d", get_n("High-Low")),
      sprintf("LH: %d", get_n("Low-High"))
    ),
    col = c(col_red, col_blue, col_amber, col_teal)
  )

  quad_cols <- c(
    "High-High" = col_red, "Low-Low" = col_blue,
    "High-Low" = col_amber, "Low-High" = col_teal,
    "Not sig. (FDR>=0.05)" = "#94A3B8"
  )

  ggplot(df, aes(x = z, y = wz)) +
    stat_density_2d(color = "#CBD5E1", linewidth = 0.35, bins = 8) +
    geom_hline(yintercept = 0, linetype = "dashed", color = "#475569", linewidth = 0.45) +
    geom_vline(xintercept = 0, linetype = "dashed", color = "#475569", linewidth = 0.45) +
    geom_point(aes(color = quad), alpha = 0.55, size = 1.15) +
    geom_rug(alpha = 0.12, sides = "bl", length = unit(0.025, "npc"), color = col_navy) +
    geom_smooth(method = "lm", se = TRUE, color = "#0F172A", fill = "#94A3B8", alpha = 0.2, linewidth = 0.85) +
    geom_label(data = badges, aes(x = x, y = y, label = label, hjust = hjust, vjust = vjust, color = col),
               fill = "white", alpha = 0.9, size = 3.0, fontface = "bold", linewidth = 0.25,
               show.legend = FALSE) +
    scale_color_manual(values = c(quad_cols, setNames(c(col_red, col_blue, col_amber, col_teal),
                                                       c(col_red, col_blue, col_amber, col_teal))),
                       breaks = names(quad_cols), drop = FALSE, name = "LISA cluster") +
    coord_cartesian(xlim = c(xlim[1] - pad_x, xlim[2] + pad_x),
                    ylim = c(ylim[1] - pad_y, ylim[2] + pad_y)) +
    labs(title = title_text,
         x = "Standardized EB-SMR (z)",
         y = "Spatial lag of EB-SMR (W · z)") +
    base_theme(10.5)
}

p_mor_gl <- make_moran_panel(
  glasgow_bundle, glasgow_eda,
  sprintf("Greater Glasgow (Moran's I = %.3f, p = 0.001)", glasgow_eda$moran_eb$statistic)
) + guides(color = "none")
p_mor_en <- make_moran_panel(
  england_bundle, england_eda,
  sprintf("England MSOA (Moran's I = %.3f, p = 0.001)", england_eda$moran_eb$statistic)
)

p_moran <- (p_mor_gl + p_mor_en) +
  plot_layout(guides = "collect") +
  plot_annotation(
    title = "Density-Contoured Moran Scatterplots with FDR-Corrected LISA Quadrants",
    subtitle = "Regression slope equals Global Moran's I (with 95% CI ribbon); corner badges report significant quadrant counts",
    theme = theme(
      plot.title = element_text(face = "bold", size = 13.5, color = "#0F172A"),
      plot.subtitle = element_text(size = 10, color = "#475569"),
      legend.position = "bottom"
    )
  ) & theme(legend.position = "bottom")

ggplot2::ggsave("outputs/figures/ch4_moran_scatterplots.png", p_moran,
                width = 11.2, height = 5.4, dpi = 240, bg = "white")

# ------------------------------------------------------------------------------
# 5. Log-Scale Lollipop Chart for Anselin LM Tests (SAR vs SEM verdict)
# ------------------------------------------------------------------------------
cat("Building ch4_anselin_lm_comparison.png...\n")
extract_lm <- function(eda_obj, label) {
  res <- eda_obj$lm_tests$results
  tibble::tibble(
    dataset = label,
    test = factor(rownames(res), levels = c("adjRSlag", "adjRSerr", "RSlag", "RSerr")),
    stat = as.numeric(res[, "statistic"]),
    p_val = as.numeric(res[, "p.value"]),
    type = dplyr::if_else(grepl("^adj", rownames(res)), "Robust LM (controls for alternative)", "Standard LM")
  )
}

lm_df <- dplyr::bind_rows(
  extract_lm(glasgow_eda, "Greater Glasgow: Robust test favors SAR"),
  extract_lm(england_eda, "England MSOA: Robust test favors SEM")
)

p_lm <- ggplot(lm_df, aes(x = stat, y = test, color = type)) +
  geom_vline(xintercept = stats::qchisq(0.95, df = 1), linetype = "dashed", color = "#0F172A", linewidth = 0.65) +
  geom_segment(aes(x = 0.05, xend = stat, yend = test), linewidth = 1.6, alpha = 0.78) +
  geom_point(size = 4.5) +
  geom_label(aes(label = ifelse(p_val < 0.001, sprintf("%.1f (p < 0.001)", stat),
                                sprintf("%.2f (p = %.3f)", stat, p_val))),
             hjust = -0.1, size = 3.1, fontface = "bold", color = "#1E293B",
             fill = "white", label.padding = unit(0.15, "lines"), linewidth = 0,
             show.legend = FALSE) +
  scale_x_log10(limits = c(0.05, 95000),
                breaks = c(0.1, 1, 3.84, 10, 100, 1000),
                labels = c("0.1", "1", "3.84*", "10", "100", "1,000")) +
  scale_color_manual(values = c("Standard LM" = col_slate,
                                "Robust LM (controls for alternative)" = col_orange)) +
  facet_wrap(~dataset, ncol = 2) +
  labs(
    title = "Anselin Lagrange Multiplier Lollipop Comparison (Log10 Scale)",
    subtitle = "Dashed line marks 5% critical value (chi-square = 3.84); robust tests flip cleanly from SAR (Glasgow) to SEM (England)",
    x = "LM test statistic (df = 1, log10 scale)", y = NULL, color = NULL
  ) +
  base_theme(10.5) +
  theme(legend.position = "bottom")

ggplot2::ggsave("outputs/figures/ch4_anselin_lm_comparison.png", p_lm,
                width = 11.2, height = 4.6, dpi = 240, bg = "white")

cat("ALL 5 upgraded Chapter 4 ESDA visuals generated cleanly.\n")
