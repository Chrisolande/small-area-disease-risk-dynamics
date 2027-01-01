"""Shared utilities for PyTorch areal disease mapping GNN scripts.

Centralizes reproducibility seeding, peak-RAM reporting, library-first
scikit-learn preprocessing, spatial/random split masks, SciPy exact proper
count scoring rules, fair finite-sample discrete CRPS/RPS, and standardized
prediction-record packing.

Naming convention: no leading underscores on functions, methods, classes,
constants, or variables.
"""

from __future__ import annotations

import math
import resource

import numpy as np
import pandas as pd
import torch
from scipy.special import logsumexp
from scipy.stats import nbinom, poisson
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DEFAULT_SEED = 20261229


def get_peak_ram_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def set_reproducible_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_fold_feature_matrix(
    nodes: pd.DataFrame,
    meta: dict,
    train_mask: np.ndarray,
) -> np.ndarray:
    """Zero-leakage fold feature matrix using sklearn ColumnTransformer:
    StandardScaler on continuous cols (fit on train_mask) and OneHotEncoder on
    categorical cols with unseen levels mapped to the training mode."""
    cont_cols = meta.get("cont_cols", None)
    cat_cols = meta.get("cat_cols", None)

    if cont_cols is not None:
        work = nodes.copy()
        transformers = []
        if len(cont_cols) > 0:
            transformers.append(("cont", StandardScaler(), list(cont_cols)))
        if cat_cols:
            for col in cat_cols:
                vals = work[col].astype(str)
                tr_vals = vals.iloc[train_mask]
                mode_lvl = str(tr_vals.mode().iloc[0])
                seen = set(tr_vals.unique())
                work[col] = vals.where(vals.isin(seen), mode_lvl)
            transformers.append(
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    list(cat_cols),
                )
            )
        preproc = ColumnTransformer(transformers=transformers, remainder="drop")
        preproc.fit(work.iloc[train_mask])
        return preproc.transform(work).astype(np.float32)

    feat_cols = meta["feature_cols"]
    x_raw = nodes[feat_cols].to_numpy(dtype=np.float32)
    x_out = x_raw.copy()
    for j in range(x_raw.shape[1]):
        col_tr = x_raw[train_mask, j]
        uniq = np.unique(col_tr[np.isfinite(col_tr)])
        is_binary = uniq.size <= 2 and np.all(np.isin(uniq, [0.0, 1.0]))
        if not is_binary:
            mu = float(col_tr.mean())
            sd = float(col_tr.std())
            if sd == 0.0 or not math.isfinite(sd):
                sd = 1.0
            x_out[:, j] = (x_raw[:, j] - mu) / sd
    return x_out


def build_split_masks(
    folds: np.ndarray,
    unique_folds: list[int],
    idx_f: int,
    fold_id: int,
    regime: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    num_nodes = len(folds)
    train_full = folds != fold_id
    test_mask = folds == fold_id
    fit_mask = np.zeros(num_nodes, dtype=bool)
    val_mask = np.zeros(num_nodes, dtype=bool)
    if regime == "spatial" and len(unique_folds) >= 3:
        train_folds = [uf for uf in unique_folds if uf != fold_id]
        val_fold = train_folds[idx_f % len(train_folds)]
        val_mask = folds == val_fold
        fit_mask = train_full & (~val_mask)
    else:
        rng = np.random.default_rng(DEFAULT_SEED + fold_id)
        tr_indices = np.where(train_full)[0]
        rng.shuffle(tr_indices)
        n_val = max(10, int(round(0.15 * len(tr_indices))))
        val_mask[tr_indices[:n_val]] = True
        fit_mask[tr_indices[n_val:]] = True
    return train_full, fit_mask, val_mask, test_mask


def crps_from_draws(y_int: np.ndarray, y_samp: np.ndarray) -> np.ndarray:
    """Fair finite-sample discrete RPS / CRPS from (S, n_test) predictive draws."""
    s_cnt = y_samp.shape[0]
    ys = np.sort(y_samp.astype(np.float64), axis=0)
    w_j = (2.0 * np.arange(1, s_cnt + 1, dtype=np.float64) - float(s_cnt) - 1.0)[:, None]
    term1 = np.mean(np.abs(ys - y_int[None, :]), axis=0)
    term2 = np.sum(w_j * ys, axis=0) / float(s_cnt * (s_cnt - 1))
    return np.maximum(term1 - term2, 0.0)


def compute_poisson_proper_scores(
    y_test: np.ndarray,
    e_test: np.ndarray,
    mu_draws: np.ndarray,
    y_samp: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact proper count scoring rules from (S, n_test) Poisson mean draws."""
    s_cnt = mu_draws.shape[0]
    y_int = np.rint(y_test).astype(np.int64)
    thresh_int = np.floor(1.25 * e_test).astype(np.int64)
    mu_safe = np.maximum(mu_draws.astype(np.float64), 1e-8)

    log_pmf_y = poisson.logpmf(y_int[None, :], mu_safe)
    pred_loglik = logsumexp(log_pmf_y, axis=0) - math.log(float(s_cnt))
    f_lo = np.clip(np.where(y_int > 0, poisson.cdf(y_int[None, :] - 1, mu_safe).mean(axis=0), 0.0), 0.0, 1.0)
    f_hi = np.clip(poisson.cdf(y_int[None, :], mu_safe).mean(axis=0), f_lo, 1.0)
    exceed_obs_125 = np.clip(poisson.sf(thresh_int[None, :], mu_safe).mean(axis=0), 0.0, 1.0)

    rng = np.random.default_rng(seed + 31)
    pit_u = rng.uniform(f_lo, f_hi)
    pred_rps = crps_from_draws(y_int, y_samp)
    return pred_loglik, pred_rps, pit_u, exceed_obs_125


def compute_negbin_proper_scores(
    y_test: np.ndarray,
    e_test: np.ndarray,
    mu_draws: np.ndarray,
    y_samp: np.ndarray,
    theta_hat: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact NB proper count scoring rules from (S, n_test) mean draws + theta_hat."""
    s_cnt = mu_draws.shape[0]
    y_int = np.rint(y_test).astype(np.int64)
    thresh_int = np.floor(1.25 * e_test).astype(np.int64)
    th = max(float(theta_hat), 1e-4)
    mu_safe = np.maximum(mu_draws.astype(np.float64), 1e-8)
    prob = th / (th + mu_safe)

    log_pmf_y = nbinom.logpmf(y_int[None, :], n=th, p=prob)
    pred_loglik = logsumexp(log_pmf_y, axis=0) - math.log(float(s_cnt))
    f_lo = np.clip(np.where(y_int > 0, nbinom.cdf(y_int[None, :] - 1, n=th, p=prob).mean(axis=0), 0.0), 0.0, 1.0)
    f_hi = np.clip(nbinom.cdf(y_int[None, :], n=th, p=prob).mean(axis=0), f_lo, 1.0)
    exceed_obs_125 = np.clip(nbinom.sf(thresh_int[None, :], n=th, p=prob).mean(axis=0), 0.0, 1.0)

    rng = np.random.default_rng(seed + 31)
    pit_u = rng.uniform(f_lo, f_hi)
    pred_rps = crps_from_draws(y_int, y_samp)
    return pred_loglik, pred_rps, pit_u, exceed_obs_125


def pack_prediction_records(
    ids: list[str],
    test_idx: np.ndarray,
    fold_id: int,
    y_all: np.ndarray,
    e_all: np.ndarray,
    mu_hat: np.ndarray,
    rr_hat: np.ndarray,
    lo95: np.ndarray,
    hi95: np.ndarray,
    exceed_125: np.ndarray,
    runtime_sec: float,
    peak_ram_mb: float,
    pred_loglik: np.ndarray,
    pred_rps: np.ndarray,
    pit_u: np.ndarray,
    exceed_obs_125: np.ndarray,
    theta_hat: float | None = None,
) -> list[dict]:
    records: list[dict] = []
    for pos, node_i in enumerate(test_idx):
        rec = {
            "id": ids[node_i],
            "fold": int(fold_id),
            "y_obs": float(y_all[node_i]),
            "E_obs": float(e_all[node_i]),
            "mu_hat": float(mu_hat[pos]),
            "rr_hat": float(rr_hat[pos]),
            "lo95": float(lo95[pos]),
            "hi95": float(hi95[pos]),
            "exceed_125": float(exceed_125[pos]),
            "runtime_sec": float(runtime_sec),
            "peak_ram_mb": float(peak_ram_mb),
        }
        if theta_hat is not None:
            rec["theta_hat"] = float(theta_hat)
        rec.update(
            {
                "pred_loglik": float(pred_loglik[pos]),
                "pred_rps": float(pred_rps[pos]),
                "pit_u": float(pit_u[pos]),
                "exceed_obs_125": float(exceed_obs_125[pos]),
            }
        )
        records.append(rec)
    return records
