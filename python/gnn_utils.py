"""Shared utilities for PyTorch areal disease mapping GNN scripts.

Centralizes reproducibility seeding, peak-RAM reporting, zero-leakage fold
feature encoding, spatial/random train-val-test split masks, fair finite-sample
discrete CRPS/RPS, and standardized prediction-record packing.

Naming convention: no leading underscores on functions, methods, classes,
constants, or variables.
"""

from __future__ import annotations

import math
import resource

import numpy as np
import pandas as pd
import torch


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
    """Zero-leakage fold feature matrix: z-score continuous cols on train_mask,
    anchor categorical cols to train_mask levels (unseen -> train mode)."""
    cont_cols = meta.get("cont_cols", None)
    cat_cols = meta.get("cat_cols", None)

    if cont_cols is not None:
        parts: list[np.ndarray] = []
        if len(cont_cols) > 0:
            x_c = nodes[cont_cols].to_numpy(dtype=np.float32)
            mu = x_c[train_mask].mean(axis=0)
            sd = x_c[train_mask].std(axis=0)
            sd = np.where((sd == 0.0) | (~np.isfinite(sd)), 1.0, sd)
            parts.append(((x_c - mu) / sd).astype(np.float32))
        for col in (cat_cols or []):
            vals = nodes[col].astype(str).to_numpy()
            tr_vals = vals[train_mask]
            uniq_lvls, counts = np.unique(tr_vals, return_counts=True)
            mode_lvl = uniq_lvls[int(np.argmax(counts))]
            safe_vals = np.where(np.isin(vals, uniq_lvls), vals, mode_lvl)
            onehot = np.zeros((len(vals), len(uniq_lvls)), dtype=np.float32)
            for j, lvl in enumerate(uniq_lvls):
                onehot[:, j] = (safe_vals == lvl).astype(np.float32)
            parts.append(onehot)
        return np.concatenate(parts, axis=1).astype(np.float32)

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
