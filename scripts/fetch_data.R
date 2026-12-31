# Reproducible Raw Data Fetcher
# Downloads England MSOA COVID-19 Wave 1 mortality data into data/raw/
# Greater Glasgow (2010 respiratory hospitalizations) ships inside CARBayesdata.

suppressPackageStartupMessages({
  library(cli)
})

raw_dir <- file.path("data", "raw")
dir.create(raw_dir, recursive = TRUE, showWarnings = FALSE)

england_path <- file.path(raw_dir, "England_MSOA.Rdata")
england_url <- "https://raw.githubusercontent.com/spatialstatisticsupna/DBSC_RR_article/main/data/England_MSOA.Rdata"

if (file.exists(england_path)) {
  cli::cli_alert_info("Already present: {england_path}")
} else {
  cli::cli_inform("Downloading England MSOA dataset from {england_url} ...")
  utils::download.file(england_url, destfile = england_path, mode = "wb", quiet = FALSE)
  cli::cli_alert_success("Saved {england_path}")
}

if (!requireNamespace("CARBayesdata", quietly = TRUE)) {
  cli::cli_warn("Install CARBayesdata in R for Greater Glasgow (N = 271): install.packages('CARBayesdata')")
} else {
  cli::cli_alert_success("CARBayesdata package is installed (Greater Glasgow ready).")
}
