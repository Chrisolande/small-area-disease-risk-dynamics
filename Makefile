.PHONY: prep local kaggle eval figures book all

prep:
	Rscript scripts/fetch_data.R
	Rscript R/01_prep_and_weights.R

local:
	Rscript R/03b_sensitivity_audits.R glasgow --only-aoa
	Rscript R/03b_sensitivity_audits.R england --only-aoa
	Rscript R/02_tier1_classical.R glasgow
	Rscript R/02_tier1_classical.R england
	Rscript R/03_tier2_bayesian.R england --only-gam
	Rscript R/04_tier3_spatial_ml.R glasgow --only-trees --force
	Rscript R/04_tier3_spatial_ml.R england --only-trees --force
	Rscript R/05_tier4_dl_bridge.R glasgow --only-gcn
	Rscript R/05b_t4b_nb_gat_bridge.R glasgow
	Rscript R/05_tier4_dl_bridge.R england --only-gcn

kaggle:
	Rscript R/03b_sensitivity_audits.R glasgow
	Rscript R/03b_sensitivity_audits.R england
	Rscript R/03_tier2_bayesian.R glasgow --skip-full
	Rscript R/03_tier2_bayesian.R england --skip-full
	Rscript R/04_tier3_spatial_ml.R glasgow --only-spar --force
	Rscript R/04_tier3_spatial_ml.R england --only-spar --force
	Rscript R/04b_xgb_bym2.R glasgow
	Rscript R/04b_xgb_bym2.R england
	Rscript R/05_tier4_dl_bridge.R glasgow --only-dualgraph
	Rscript R/05a_gatv2_bym2_and_geoknn.R glasgow
	Rscript R/05b_t4b_nb_gat_bridge.R england
	Rscript R/05_tier4_dl_bridge.R england --only-dualgraph
	Rscript R/05a_gatv2_bym2_and_geoknn.R england --only-gatv2

eval:
	Rscript R/05c_ensemble_pool.R
	Rscript R/06_evaluate_compare.R glasgow
	Rscript R/06_evaluate_compare.R england
	Rscript R/08_deep_diagnostics.R glasgow
	Rscript R/08_deep_diagnostics.R england
	Rscript R/11_monograph_stats_and_charts.R

figures:
	Rscript R/07_publication_figures.R glasgow
	Rscript R/07_publication_figures.R england
	Rscript R/09_monograph_figures.R glasgow
	Rscript R/09_monograph_figures.R england
	Rscript R/10_synthesis_figures.R
	Rscript R/11b_modern_chapter_charts.R
	Rscript R/12_esda_figures.R
	Rscript R/13_audit_figures.R

book:
	quarto render

all: prep local kaggle eval figures book
