# Modern, publication-grade visuals for Chapters 2, 3, 5, and 6
# Matching the Chapter 4 visual system (ggridges, ggdist, dumbbells, lollipops, slopegraphs).

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(tibble)
  library(ggplot2)
  library(ggridges)
  library(ggdist)
  library(patchwork)
  library(scales)
  library(Matrix)
  library(RSpectra)
  library(spdep)
  library(sf)
})

source("R/report_helpers.R")

set.seed(20261229L)

col_navy   <- "#1B365D"
col_teal   <- "#0D9488"
col_orange <- "#D95F02"
col_purple <- "#7570B3"
col_slate  <- "#64748B"

base_theme <- function(base_size = 10.5) {
  theme_minimal(base_size = base_size) +
    theme(
      plot.title = element_text(face = "bold", size = base_size + 2, color = "#0F172A"),
      plot.subtitle = element_text(size = base_size - 1, color = "#475569", margin = margin(b = 7)),
      strip.text = element_text(face = "bold", size = base_size - 0.5, color = "#0F172A"),
      panel.grid.minor = element_blank(),
      panel.grid.major = element_line(color = "#E2E8F0", linewidth = 0.35)
    )
}

glasgow_bundle <- readRDS("data/processed/glasgow_bundle.rds")
england_bundle <- readRDS("data/processed/england_bundle.rds")
glasgow_scores <- readRDS("outputs/metrics/glasgow_scorecard.rds")
england_scores <- readRDS("outputs/metrics/england_scorecard.rds")
glasgow_diag   <- readRDS("outputs/metrics/glasgow_deep_diagnostics.rds")
england_diag   <- readRDS("outputs/metrics/england_deep_diagnostics.rds")
england_lgocv  <- readRDS("outputs/metrics/england_lgocv_audit.rds")
london_scaling <- readRDS("outputs/metrics/london_leroux_scaling.rds")
audit          <- load_audit()

# ------------------------------------------------------------------------------
# 1. Chapter 2: ggdist Half-Eye Sparsity + Modern Regional Fold Lollipop
# ------------------------------------------------------------------------------
cat("Building ch2_dataset_sparsity_and_folds.png...\n")
e_df <- dplyr::bind_rows(
  tibble::tibble(dataset = "Greater Glasgow\n(N = 271)", expected = glasgow_bundle$sf$E),
  tibble::tibble(dataset = "England MSOA\n(N = 6,791)", expected = england_bundle$sf$E)
)

p_ch2_e <- ggplot(e_df, aes(x = expected, y = dataset, fill = dataset)) +
  annotate("rect", xmin = 0.5, xmax = 5, ymin = -Inf, ymax = Inf,
           fill = "#FEE2E2", alpha = 0.45) +
  geom_vline(xintercept = 5, linetype = "dashed", color = col_orange, linewidth = 0.7) +
  ggdist::stat_halfeye(
    adjust = 0.9, width = 0.72, .width = c(0.5, 0.95),
    point_size = 2.4, slab_alpha = 0.85, color = "#0F172A"
  ) +
  annotate("label", x = 1.6, y = 2.42, label = "High-variance zone\n(E < 5)",
           size = 2.8, fontface = "bold", color = "#9A3412", fill = "white", linewidth = 0.25) +
  scale_x_log10(breaks = c(1, 3, 5, 10, 30, 100, 300),
                labels = c("1", "3", "5", "10", "30", "100", "300")) +
  scale_fill_manual(values = c("Greater Glasgow\n(N = 271)" = col_teal,
                               "England MSOA\n(N = 6,791)" = col_navy)) +
  labs(title = "Expected Count Sparsity (Half-Eye Density)",
       subtitle = "Dots mark median; thick/thin bars show 50% and 95% intervals",
       x = "Expected count E (log10 scale)", y = NULL) +
  base_theme(10.5) +
  theme(legend.position = "none")

en_folds <- tibble::tibble(
  region = names(audit$england$spatial_fold_sizes),
  count = unlist(audit$england$spatial_fold_sizes)
) |>
  dplyr::mutate(
    pct = 100 * count / sum(count),
    region = stats::reorder(region, count)
  )

p_ch2_folds <- ggplot(en_folds, aes(x = count, y = region)) +
  geom_segment(aes(x = 0, xend = count, yend = region),
               color = "#94A3B8", linewidth = 1.15, alpha = 0.8) +
  geom_point(color = col_navy, size = 3.8) +
  geom_text(aes(label = sprintf("%s  (%.1f%%)", scales::comma(count), pct)),
            hjust = -0.15, size = 3.0, fontface = "bold", color = "#1E293B") +
  scale_x_continuous(limits = c(0, 1480), labels = scales::comma) +
  labs(title = "England Leave-Region-Out Fold Sizes",
       subtitle = "Each region is withheld completely during extrapolation CV",
       x = "MSOA polygons in held-out region", y = NULL) +
  base_theme(10.5)

p_ch2 <- (p_ch2_e + p_ch2_folds) +
  plot_layout(widths = c(1.05, 1.05)) +
  plot_annotation(
    title = "Small-Area Resolution and Regional Hold-Out Geometry",
    subtitle = "A 25x jump in spatial resolution shifts expected counts squarely into the unstable sparse regime",
    theme = theme(
      plot.title = element_text(face = "bold", size = 13.5, color = "#0F172A"),
      plot.subtitle = element_text(size = 10, color = "#475569")
    )
  )

ggplot2::ggsave("outputs/figures/ch2_dataset_sparsity_and_folds.png", p_ch2,
                width = 11.4, height = 4.9, dpi = 240, bg = "white")

# ------------------------------------------------------------------------------
# 2. Chapter 3: Dispersion Lollipop + VIF Dumbbell Explosion Chart
# ------------------------------------------------------------------------------
cat("Building ch3_overdispersion_and_vif.png...\n")
disp_df <- dplyr::bind_rows(
  dplyr::mutate(glasgow_diag$dist_audit, dataset = "Greater Glasgow (N = 271)"),
  dplyr::mutate(england_diag$dist_audit, dataset = "England MSOA (N = 6,791)")
) |>
  dplyr::mutate(
    model_short = dplyr::case_when(
      grepl("Poisson", model, ignore.case = TRUE) ~ "Poisson GLM",
      grepl("Neg", model, ignore.case = TRUE) ~ "Neg. Bin. GLM",
      TRUE ~ "BYM2 (R-INLA)"
    ),
    model_short = factor(model_short, levels = c("BYM2 (R-INLA)", "Neg. Bin. GLM", "Poisson GLM"))
  )

p_ch3_disp <- ggplot(disp_df, aes(x = pearson_disp, y = model_short, color = model_short)) +
  annotate("rect", xmin = 0.85, xmax = 1.15, ymin = -Inf, ymax = Inf,
           fill = "#CCFBF1", alpha = 0.55) +
  geom_vline(xintercept = 1.0, linetype = "dashed", color = "#0F172A", linewidth = 0.65) +
  geom_segment(aes(x = 1.0, xend = pearson_disp, yend = model_short), linewidth = 1.5, alpha = 0.8) +
  geom_point(size = 4.2) +
  geom_label(aes(label = sprintf("%.2fx", pearson_disp)),
             hjust = ifelse(disp_df$pearson_disp >= 1.0, -0.18, 1.18),
             size = 3.0, fontface = "bold", fill = "white", linewidth = 0,
             show.legend = FALSE) +
  facet_wrap(~dataset, ncol = 1) +
  scale_x_continuous(limits = c(0, 3.85), breaks = c(0, 1, 2, 3)) +
  scale_color_manual(values = c("Poisson GLM" = col_orange,
                                "Neg. Bin. GLM" = col_teal,
                                "BYM2 (R-INLA)" = col_navy)) +
  labs(title = "Pearson Dispersion vs. Nominal 1.0",
       subtitle = "Shaded band marks nominal variance (0.85 to 1.15)",
       x = "Pearson dispersion ratio", y = NULL) +
  base_theme(10.5) +
  theme(legend.position = "none")

vif_en <- england_diag$vif_raw |>
  dplyr::filter(term %in% c("isol", "nh", "hdd", "airq")) |>
  dplyr::select(term, vif_raw = vif) |>
  dplyr::left_join(
    england_diag$vif_with_lags |>
      dplyr::filter(term %in% c("isol", "nh", "hdd", "airq")) |>
      dplyr::select(term, vif_lag = vif),
    by = dplyr::join_by(term)
  ) |>
  dplyr::mutate(
    nice = dplyr::recode(term,
                         isol = "Isolation",
                         nh = "Care Homes",
                         hdd = "Housing Dens.",
                         airq = "Air Quality"),
    mult = vif_lag / vif_raw,
    nice = stats::reorder(nice, vif_lag)
  )

p_ch3_vif <- ggplot(vif_en, aes(y = nice)) +
  geom_vline(xintercept = 10, linetype = "dashed", color = col_orange, linewidth = 0.7) +
  geom_segment(aes(x = vif_raw, xend = vif_lag, yend = nice),
               color = "#64748B", linewidth = 1.4,
               arrow = arrow(length = unit(2.2, "mm"), type = "closed")) +
  geom_point(aes(x = vif_raw), color = col_teal, size = 3.9) +
  geom_point(aes(x = vif_lag), color = col_orange, size = 3.9) +
  geom_text(aes(x = vif_lag, label = sprintf("%.1f  (%.0fx)", vif_lag, mult)),
            hjust = -0.15, size = 3.0, fontface = "bold", color = "#1E293B") +
  annotate("label", x = 10, y = 0.65, label = "VIF = 10\nthreshold",
           size = 2.6, color = "#9A3412", fill = "white", linewidth = 0.25) +
  scale_x_log10(limits = c(0.85, 680), breaks = c(1, 3, 10, 30, 100)) +
  labs(title = "England Collinearity Jump (Dumbbell, Log10)",
       subtitle = "Teal: raw covariates | Orange: after adding W·X lags",
       x = "Variance Inflation Factor (log10 scale)", y = NULL) +
  base_theme(10.5)

p_ch3 <- (p_ch3_disp + p_ch3_vif) +
  plot_layout(widths = c(1.05, 1.15)) +
  plot_annotation(
    title = "Variance Misspecification and Spatial-Lag Collinearity",
    subtitle = "Pure Poisson ignores 3.11x overdispersion; naive lagged linear regression inflates air-quality VIF more than 50x",
    theme = theme(
      plot.title = element_text(face = "bold", size = 13.5, color = "#0F172A"),
      plot.subtitle = element_text(size = 10, color = "#475569")
    )
  )

ggplot2::ggsave("outputs/figures/ch3_overdispersion_and_vif.png", p_ch3,
                width = 11.4, height = 5.0, dpi = 240, bg = "white")

# ------------------------------------------------------------------------------
# 3. Chapter 5: Smooth Degree Densities + Area-Filled MESF Spectral Scree
# ------------------------------------------------------------------------------
cat("Building ch5_mesf_and_graph_structure.png...\n")
deg_df <- dplyr::bind_rows(
  tibble::tibble(dataset = "Greater Glasgow\n(N = 271)", degree = spdep::card(glasgow_bundle$nb_queen)),
  tibble::tibble(dataset = "England MSOA\n(N = 6,791)", degree = spdep::card(england_bundle$nb_queen))
)

p_ch5_deg <- ggplot(deg_df, aes(x = degree, y = dataset, fill = after_stat(x))) +
  ggridges::geom_density_ridges_gradient(
    scale = 1.15, bandwidth = 0.65, color = "white", linewidth = 0.5, alpha = 0.92
  ) +
  ggdist::stat_pointinterval(
    aes(fill = NULL), .width = c(0.5, 0.95), point_size = 2.0, color = "#0F172A"
  ) +
  scale_fill_viridis_c(option = "mako", direction = -1) +
  scale_x_continuous(limits = c(0, 14), breaks = seq(0, 14, by = 2)) +
  labs(title = "Connected Queen Degree Distributions",
       subtitle = "Zero isolated polygons after bridging; unimodal around 5 neighbors",
       x = "Contiguous Queen neighbors", y = NULL) +
  base_theme(10.5) +
  theme(legend.position = "none")

get_mesf_evals <- function(w_sym, k) {
  ax <- function(x, args) {
    xc <- x - mean(x)
    wx <- as.numeric(args$w %*% xc)
    wx - mean(wx)
  }
  ev <- RSpectra::eigs_sym(ax, k = k, n = nrow(w_sym), which = "LA", args = list(w = w_sym))
  tibble::tibble(rank = seq_along(ev$values), eigenvalue = ev$values)
}

ev_df <- dplyr::bind_rows(
  get_mesf_evals(glasgow_bundle$adj_queen, 15L) |> dplyr::mutate(dataset = "Greater Glasgow (k = 15)"),
  get_mesf_evals(england_bundle$adj_queen, 30L) |> dplyr::mutate(dataset = "England MSOA (k = 30)")
)

p_ch5_ev <- ggplot(ev_df, aes(x = rank, y = eigenvalue, color = dataset, fill = dataset)) +
  geom_area(alpha = 0.16, position = "identity", linewidth = 0) +
  geom_line(linewidth = 1.1) +
  geom_point(size = 2.1) +
  scale_color_manual(values = c("Greater Glasgow (k = 15)" = col_teal,
                                "England MSOA (k = 30)" = col_navy)) +
  scale_fill_manual(values = c("Greater Glasgow (k = 15)" = col_teal,
                               "England MSOA (k = 30)" = col_navy)) +
  labs(title = "Matrix-Free MESF Eigenvalue Scree",
       subtitle = "Smooth decay reflects multi-scale spatial structure (computed with RSpectra)",
       x = "Eigenvector rank", y = "Positive spatial eigenvalue", color = NULL, fill = NULL) +
  base_theme(10.5) +
  theme(legend.position = "bottom")

p_ch5 <- (p_ch5_deg + p_ch5_ev) +
  plot_layout(widths = c(1.0, 1.1)) +
  plot_annotation(
    title = "Sparse Graph Topology and Spectral Spatial Basis",
    subtitle = "Zero dense N x N matrices allocated at any stage of feature construction",
    theme = theme(
      plot.title = element_text(face = "bold", size = 13.5, color = "#0F172A"),
      plot.subtitle = element_text(size = 10, color = "#475569")
    )
  )

ggplot2::ggsave("outputs/figures/ch5_mesf_and_graph_structure.png", p_ch5,
                width = 11.2, height = 4.9, dpi = 240, bg = "white")

# ------------------------------------------------------------------------------
# 4. Chapter 6 Visual 1: BYM2-Anchored Diverging Deviance Lollipop
# ------------------------------------------------------------------------------
cat("Building ch6_progressive_deviance_steps.png...\n")
step_order <- c("t1_glm", "t1_sar", "t1_sem", "t2_pspline_gam", "t2_bym2",
                "t3_xgb_raw", "t3_xgb_spatial", "t3_rf_spatial",
                "t3_spar_forest", "t3_xgb_bym2",
                "t4a_dualgraph", "t4a_gatv2_bym2", "t4b_gcn", "t4b_nb_gat",
                "t5_eq3_pool")

make_div_df <- function(sc, label) {
  bym2_ref <- sc$pois_deviance[sc$regime == "spatial" & sc$model == "t2_bym2"][1]
  sc |>
    dplyr::filter(regime == "spatial", model %in% step_order) |>
    dplyr::mutate(
      model_label = pretty_model(model),
      dataset = label,
      bym2_ref = bym2_ref,
      delta = pois_deviance - bym2_ref,
      status = dplyr::case_when(
        model == "t5_eq3_pool" ~ "3-Model Pool",
        delta < -0.001 ~ "Beats BYM2",
        model == "t2_bym2" ~ "BYM2 baseline",
        TRUE ~ "Trails BYM2"
      ),
      status = factor(status, levels = c("3-Model Pool", "Beats BYM2", "BYM2 baseline", "Trails BYM2"))
    )
}

prog_df <- dplyr::bind_rows(
  make_div_df(glasgow_scores, "Greater Glasgow (Spatial Block CV)"),
  make_div_df(england_scores, "England MSOA (Leave-Region-Out CV)")
) |>
  dplyr::mutate(model_label = factor(model_label, levels = rev(pretty_model(step_order))))

p_ch6_prog <- ggplot(prog_df, aes(x = delta, y = model_label, color = status)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "#0F172A", linewidth = 0.7) +
  geom_segment(aes(x = 0, xend = delta, yend = model_label), linewidth = 1.25, alpha = 0.8) +
  geom_point(size = 3.5) +
  geom_text(aes(label = sprintf("%.3f", pois_deviance),
                hjust = ifelse(delta >= 0, -0.22, 1.22)),
            size = 2.8, fontface = "bold", color = "#334155", show.legend = FALSE) +
  facet_wrap(~dataset, scales = "free_x") +
  scale_x_continuous(expand = expansion(mult = c(0.24, 0.24))) +
  scale_color_manual(values = c(
    "3-Model Pool" = col_orange,
    "Beats BYM2" = col_teal,
    "BYM2 baseline" = col_navy,
    "Trails BYM2" = "#94A3B8"
  )) +
  labs(
    title = "Spatial Extrapolation Deviance Relative to BYM2 Baseline",
    subtitle = "Left of zero beats BYM2 (lower deviance); numbers report exact mean out-of-fold Poisson deviance",
    x = "Deviance difference vs. BYM2 (model - BYM2)", y = NULL, color = NULL
  ) +
  base_theme(10.5) +
  theme(legend.position = "bottom")

ggplot2::ggsave("outputs/figures/ch6_progressive_deviance_steps.png", p_ch6_prog,
                width = 11.4, height = 6.2, dpi = 240, bg = "white")

# ------------------------------------------------------------------------------
# 5. Chapter 6 Visual 2: Shared-Reference LGOCV Slopegraph + MCMC Lollipop
# ------------------------------------------------------------------------------
cat("Building ch6_lgocv_and_mcmc_parity.png...\n")
lg_long <- england_lgocv |>
  dplyr::transmute(
    model = pretty_model(model),
    `CPO` = cpo_ls,
    `m = 3` = lgocv_m3,
    `m = 5` = lgocv_m5,
    `m = 10` = lgocv_m10
  ) |>
  tidyr::pivot_longer(-model, names_to = "criterion", values_to = "score") |>
  dplyr::mutate(criterion = factor(criterion, levels = c("CPO", "m = 3", "m = 5", "m = 10")))

p_ch6_lg <- ggplot(lg_long, aes(x = criterion, y = score, color = model, group = model)) +
  geom_line(linewidth = 1.25) +
  geom_point(size = 3.5) +
  geom_text(
    aes(
      label = sprintf("%.2f", score),
      vjust = dplyr::case_when(
        model == "Dual-Graph BYM2" & criterion != "CPO" ~ 1.95,
        model == "RW2 Smooth Surface" ~ 1.9,
        TRUE ~ -0.95
      )
    ),
    size = 2.9, fontface = "bold", show.legend = FALSE
  ) +
  scale_color_manual(values = c(col_navy, col_teal, col_orange, col_purple)) +
  scale_y_continuous(expand = expansion(mult = c(0.15, 0.22))) +
  labs(title = "Shared-Reference LGOCV Log-Score Trajectory",
       subtitle = "Lower is better; Dual-Graph tracks consistently below BYM2",
       x = "Leave-Group-Out criterion", y = "Mean log-score", color = NULL) +
  base_theme(10.5) +
  theme(legend.position = "bottom")

mcmc_df <- tibble::tibble(
  engine = factor(c("CARBayes Leroux\n(2 chains)", "CARBayes Leroux\n(1 chain)", "R-INLA BYM2\n(compact)"),
                  levels = c("CARBayes Leroux\n(2 chains)", "CARBayes Leroux\n(1 chain)", "R-INLA BYM2\n(compact)")),
  runtime_sec = c(london_scaling$carbayes_2chain_sec, london_scaling$carbayes_1chain_sec, london_scaling$inla_sec),
  col = c(col_orange, col_navy, col_teal)
)

p_ch6_mc <- ggplot(mcmc_df, aes(x = runtime_sec, y = engine)) +
  geom_segment(aes(x = 0, xend = runtime_sec, yend = engine, color = col), linewidth = 2.0, alpha = 0.85) +
  geom_point(aes(color = col), size = 5.0) +
  geom_text(aes(label = sprintf("%.1fs", runtime_sec)), hjust = -0.25, size = 3.4, fontface = "bold",
            color = "#0F172A") +
  annotate("label", x = london_scaling$carbayes_2chain_sec * 0.62, y = 2.95,
           label = sprintf("R-INLA: %.1fx faster\nRR r = %.4f", london_scaling$speedup_1chain, london_scaling$rr_pearson_r),
           size = 2.9, fontface = "bold", color = "#0F766E", fill = "#F0FDFA", linewidth = 0.3) +
  scale_color_identity() +
  scale_x_continuous(limits = c(0, london_scaling$carbayes_2chain_sec * 1.28)) +
  labs(title = sprintf("London MSOA Runtime (N = %d)", london_scaling$n_london),
       subtitle = sprintf("Max Gelman-Rubin R-hat = %.3f across MCMC chains", london_scaling$max_rhat_beta),
       x = "Wall-clock seconds", y = NULL) +
  base_theme(10.5)

p_ch6_b <- (p_ch6_lg + p_ch6_mc) +
  plot_layout(widths = c(1.2, 1.0)) +
  plot_annotation(
    title = "Bayesian Model Selection and Exact MCMC Parity",
    subtitle = "Compact R-INLA matches full MCMC posteriors at a fraction of the wall-clock cost",
    theme = theme(
      plot.title = element_text(face = "bold", size = 13.5, color = "#0F172A"),
      plot.subtitle = element_text(size = 10, color = "#475569")
    )
  )

ggplot2::ggsave("outputs/figures/ch6_lgocv_and_mcmc_parity.png", p_ch6_b,
                width = 11.2, height = 4.9, dpi = 240, bg = "white")

cat("ALL 5 modern Chapter 2/3/5/6 figures generated cleanly.\n")
