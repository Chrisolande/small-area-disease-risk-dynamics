# Script 01: Prepare Greater Glasgow (N = 271) and England MSOA (N = 6,791)
# Builds connected Queen & kNN-6 weights, sparse MESF features, and locked
# Random 5-fold + Spatial Block / Leave-Region-Out CV splits.
# Outputs: data/processed/<dataset>_bundle.rds + weights_audit.json

suppressPackageStartupMessages({
  library(sf)
  library(spdep)
  library(Matrix)
  library(RSpectra)
  library(dplyr)
  library(purrr)
  library(spatialsample)
  library(jsonlite)
  library(CARBayesdata)
  library(cli)
})

source("R/00_helpers.R")
init_benchmark_env()

prepare_glasgow <- function() {
  cli::cli_h2("Preparing Greater Glasgow (year 2010, N = 271)")
  data(GGHB.IZ, package = "CARBayesdata", envir = environment())
  data(pollutionhealthdata, package = "CARBayesdata", envir = environment())

  ph_2010 <- pollutionhealthdata |>
    dplyr::as_tibble() |>
    dplyr::filter(year == 2010L) |>
    dplyr::mutate(IZ = as.character(IZ))

  sf_gl <- GGHB.IZ |>
    sf::st_make_valid() |>
    dplyr::mutate(IZ = as.character(IZ)) |>
    dplyr::left_join(ph_2010, by = join_by(IZ)) |>
    dplyr::arrange(IZ) |>
    dplyr::transmute(
      id = IZ,
      area_idx = dplyr::row_number(),
      name = name,
      y = as.numeric(observed),
      E = as.numeric(expected),
      smr = y / E,
      pm10 = as.numeric(pm10),
      jsa = as.numeric(jsa),
      price = as.numeric(price),
      easting = as.numeric(easting),
      northing = as.numeric(northing),
      geometry = geometry
    )

  if (anyNA(sf::st_drop_geometry(sf_gl))) {
    cli::cli_abort("Unexpected missing values found in Glasgow 2010 data.")
  }
  if (any(sf_gl$E <= 0)) {
    cli::cli_abort("Non-positive expected counts E found in Glasgow 2010.")
  }

  coords <- cbind(sf_gl$easting, sf_gl$northing)
  nb_queen <- build_connected_queen_nb(sf_gl, coords)
  lw_queen_w <- spdep::nb2listw(nb_queen, style = "W", zero.policy = FALSE)
  lw_queen_b <- spdep::nb2listw(nb_queen, style = "B", zero.policy = FALSE)
  adj_queen <- nb_to_sparse_adj(nb_queen)

  nb_knn6 <- build_sym_knn_nb(coords, k = 6L)
  lw_knn6_w <- spdep::nb2listw(nb_knn6, style = "W", zero.policy = FALSE)
  adj_knn6 <- nb_to_sparse_adj(nb_knn6)

  inla_graph_path <- file.path(PROJECT_ROOT, "data", "processed", "glasgow_queen.graph")
  spdep::nb2INLA(inla_graph_path, nb_queen)

  mesf <- compute_mesf_features(lw_queen_w, k = 15L)

  # Locked Random 5-fold CV
  set.seed(BENCHMARK_SEED)
  fold_random <- sample(rep(seq_len(5L), length.out = nrow(sf_gl)))

  # Locked Spatial 5-block CV via spatialsample::spatial_block_cv
  set.seed(BENCHMARK_SEED)
  sb <- spatialsample::spatial_block_cv(sf_gl, v = 5L)
  fold_spatial <- integer(nrow(sf_gl))
  for (k in seq_along(sb$splits)) {
    test_idx <- rsample::assessment(sb$splits[[k]])$area_idx
    fold_spatial[test_idx] <- k
  }
  if (any(fold_spatial == 0L)) {
    cli::cli_abort("Glasgow spatial block CV left unassigned areas.")
  }

  cont_covs <- c("pm10", "jsa", "price")
  cat_covs <- character(0)

  bundle <- list(
    dataset = "glasgow",
    sf = sf_gl,
    coords = coords,
    cont_covs = cont_covs,
    cat_covs = cat_covs,
    all_covs = c(cont_covs, cat_covs),
    nb_queen = nb_queen,
    lw_queen_w = lw_queen_w,
    lw_queen_b = lw_queen_b,
    adj_queen = adj_queen,
    nb_knn6 = nb_knn6,
    lw_knn6_w = lw_knn6_w,
    adj_knn6 = adj_knn6,
    inla_graph_path = inla_graph_path,
    mesf = mesf,
    folds = list(random = fold_random, spatial = fold_spatial)
  )

  out_path <- file.path(PROJECT_ROOT, "data", "processed", "glasgow_bundle.rds")
  saveRDS(bundle, out_path)

  list(
    dataset = "glasgow",
    n = nrow(sf_gl),
    crs = sf::st_crs(sf_gl)$input,
    total_y = sum(sf_gl$y),
    total_E = round(sum(sf_gl$E), 2),
    zero_count_n = sum(sf_gl$y == 0),
    zero_count_pct = round(100 * mean(sf_gl$y == 0), 2),
    min_E = round(min(sf_gl$E), 3),
    max_E = round(max(sf_gl$E), 3),
    queen_edges = as.integer(sum(spdep::card(nb_queen)) / 2L),
    queen_mean_deg = round(mean(spdep::card(nb_queen)), 2),
    queen_components = spdep::n.comp.nb(nb_queen)$nc,
    added_edges = attr(nb_queen, "added_edges"),
    knn6_edges = as.integer(sum(spdep::card(nb_knn6)) / 2L),
    mesf_retained = ncol(mesf$vectors),
    random_fold_sizes = as.list(as.integer(table(fold_random))),
    spatial_fold_sizes = as.list(as.integer(table(fold_spatial)))
  )
}

prepare_england_msoa <- function() {
  cli::cli_h2("Preparing England MSOA COVID-19 Wave 1 (N = 6,791)")
  raw_path <- file.path(PROJECT_ROOT, "data", "raw", "England_MSOA.Rdata")
  if (!file.exists(raw_path)) {
    cli::cli_abort("Missing {raw_path}. Download England_MSOA.Rdata first.")
  }
  env <- new.env(parent = emptyenv())
  load(raw_path, envir = env)

  sf_en <- env$carto |>
    sf::st_make_valid() |>
    dplyr::arrange(CODE) |>
    dplyr::transmute(
      id = as.character(CODE),
      area_idx = dplyr::row_number(),
      name = as.character(NAME),
      region = droplevels(as.factor(Region)),
      urban_rural = droplevels(as.factor(`Urban-Rural`)),
      y = as.numeric(O),
      E = as.numeric(E),
      smr = y / E,
      isol = as.numeric(ISOL),
      nh = as.numeric(NH),
      hdd = as.numeric(HDD),
      airq = as.numeric(AIRQ),
      geometry = geometry
    )

  if (anyNA(sf::st_drop_geometry(sf_en))) {
    na_counts <- colSums(is.na(sf::st_drop_geometry(sf_en)))
    na_counts <- na_counts[na_counts > 0L]
    cli::cli_abort("Unexpected missing values in England MSOA: {paste(names(na_counts), na_counts, sep = '=', collapse = ', ')}")
  }
  if (any(sf_en$E <= 0)) {
    cli::cli_abort("Non-positive expected counts E found in England MSOA.")
  }

  # Use point_on_surface/centroid safely in projected CRS (EPSG:27700).
  pts <- sf::st_centroid(sf::st_geometry(sf_en))
  coords <- sf::st_coordinates(pts)
  sf_en$easting <- coords[, 1L]
  sf_en$northing <- coords[, 2L]

  nb_queen <- build_connected_queen_nb(sf_en, coords)
  lw_queen_w <- spdep::nb2listw(nb_queen, style = "W", zero.policy = FALSE)
  lw_queen_b <- spdep::nb2listw(nb_queen, style = "B", zero.policy = FALSE)
  adj_queen <- nb_to_sparse_adj(nb_queen)

  nb_knn6 <- build_sym_knn_nb(coords, k = 6L)
  lw_knn6_w <- spdep::nb2listw(nb_knn6, style = "W", zero.policy = FALSE)
  adj_knn6 <- nb_to_sparse_adj(nb_knn6)

  inla_graph_path <- file.path(PROJECT_ROOT, "data", "processed", "england_queen.graph")
  spdep::nb2INLA(inla_graph_path, nb_queen)

  mesf <- compute_mesf_features(lw_queen_w, k = 30L)

  # Locked Random 5-fold CV
  set.seed(BENCHMARK_SEED)
  fold_random <- sample(rep(seq_len(5L), length.out = nrow(sf_en)))

  # Locked Leave-Region-Out CV (9 official English Regions; Region excluded from X)
  fold_spatial <- as.integer(sf_en$region)

  cont_covs <- c("isol", "nh", "hdd", "airq")
  cat_covs <- c("urban_rural")

  bundle <- list(
    dataset = "england",
    sf = sf_en,
    coords = coords,
    cont_covs = cont_covs,
    cat_covs = cat_covs,
    all_covs = c(cont_covs, cat_covs),
    nb_queen = nb_queen,
    lw_queen_w = lw_queen_w,
    lw_queen_b = lw_queen_b,
    adj_queen = adj_queen,
    nb_knn6 = nb_knn6,
    lw_knn6_w = lw_knn6_w,
    adj_knn6 = adj_knn6,
    inla_graph_path = inla_graph_path,
    mesf = mesf,
    folds = list(random = fold_random, spatial = fold_spatial)
  )

  out_path <- file.path(PROJECT_ROOT, "data", "processed", "england_bundle.rds")
  saveRDS(bundle, out_path)

  added_edges_en <- attr(nb_queen, "added_edges")
  bridge_details <- purrr::map(added_edges_en, \(ed) {
    list(
      from = ed$from,
      to = ed$to,
      from_id = sf_en$id[ed$from],
      from_name = sf_en$name[ed$from],
      to_id = sf_en$id[ed$to],
      to_name = sf_en$name[ed$to],
      reason = ed$reason
    )
  })

  list(
    dataset = "england",
    n = nrow(sf_en),
    crs = sf::st_crs(sf_en)$input,
    total_y = sum(sf_en$y),
    total_E = round(sum(sf_en$E), 2),
    zero_count_n = sum(sf_en$y == 0),
    zero_count_pct = round(100 * mean(sf_en$y == 0), 2),
    min_E = round(min(sf_en$E), 3),
    median_E = round(stats::median(sf_en$E), 3),
    max_E = round(max(sf_en$E), 3),
    max_y = max(sf_en$y),
    queen_edges = as.integer(sum(spdep::card(nb_queen)) / 2L),
    queen_mean_deg = round(mean(spdep::card(nb_queen)), 2),
    queen_components = spdep::n.comp.nb(nb_queen)$nc,
    added_edges_n = length(bridge_details),
    added_edges = bridge_details,
    knn6_edges = as.integer(sum(spdep::card(nb_knn6)) / 2L),
    mesf_retained = ncol(mesf$vectors),
    random_fold_sizes = as.list(as.integer(table(fold_random))),
    spatial_fold_sizes = stats::setNames(as.list(as.integer(table(fold_spatial))), levels(sf_en$region)),
    region_levels = levels(sf_en$region),
    urban_rural_levels = levels(sf_en$urban_rural),
    urban_rural_counts = as.list(as.integer(table(sf_en$urban_rural)))
  )
}

args <- commandArgs(trailingOnly = TRUE)
which_ds <- if (length(args) == 0L) "all" else args[1L]

audit_path <- file.path(PROJECT_ROOT, "data", "processed", "weights_audit.json")
audit <- if (file.exists(audit_path)) {
  jsonlite::read_json(audit_path, simplifyVector = FALSE)
} else {
  list()
}
if (which_ds %in% c("all", "glasgow")) {
  audit$glasgow <- prepare_glasgow()
}
if (which_ds %in% c("all", "england")) {
  audit$england <- prepare_england_msoa()
}

jsonlite::write_json(audit, audit_path, auto_unbox = TRUE, pretty = TRUE)
cli::cli_alert_success("Saved weights & CV audit to {audit_path}")
print(jsonlite::toJSON(audit, auto_unbox = TRUE, pretty = TRUE))
