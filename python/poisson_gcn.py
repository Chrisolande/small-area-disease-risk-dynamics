"""Sparse residual 2-layer Poisson-GCN for areal disease mapping (CPU/CUDA PyTorch).

Reads exported fold CSV/JSON artifacts from R/05_tier4_dl_bridge.R, applies
train-fold-only standardization (continuous features) and train-fold-anchored
one-hot encoding (categorical features, unseen levels mapped to train mode),
trains a transductive GCN with Poisson NLL loss masked strictly to training
nodes, performs MC-Dropout forward passes, and emits strictly proper count
scores (pred_loglik, pred_rps, pit_u, exceed_obs_125) in pure PyTorch/NumPy.

Naming convention: no leading underscores on functions, methods, classes,
constants, or variables.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as functional

from gnn_utils import (
    DEFAULT_SEED,
    build_fold_feature_matrix,
    build_split_masks,
    crps_from_draws,
    get_peak_ram_mb,
    pack_prediction_records,
    set_reproducible_seed,
)


def compute_poisson_proper_scores(
    y_test: np.ndarray,
    e_test: np.ndarray,
    mu_draws: np.ndarray,
    y_samp: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact proper count scoring rules from (S, n_test) Poisson mean draws."""
    s_cnt, n_test = mu_draws.shape
    y_int = np.rint(y_test).astype(np.int64)
    thresh_int = np.floor(1.25 * e_test).astype(np.int64)
    k_max = int(max(int(y_int.max()), int(thresh_int.max()), 1))

    k_grid = torch.arange(k_max + 1, dtype=torch.float64)
    lgamma_k = torch.lgamma(k_grid + 1.0).numpy()  # (k_max + 1,)

    mu_safe = np.maximum(mu_draws.astype(np.float64), 1e-8)
    log_mu = np.log(mu_safe)

    # Exact predictive log-likelihood log(1/S * sum_s dpois(y_i | mu_{i,s})).
    log_pmf_y = y_int[None, :] * log_mu - mu_safe - lgamma_k[y_int][None, :]
    max_lp = log_pmf_y.max(axis=0)
    pred_loglik = max_lp + np.log(np.mean(np.exp(log_pmf_y - max_lp[None, :]), axis=0))

    # Exact mixture CDF at y-1, y, and floor(1.25*E) via PMF accumulation.
    f_lo_sum = np.zeros(n_test, dtype=np.float64)
    f_hi_sum = np.zeros(n_test, dtype=np.float64)
    f_th_sum = np.zeros(n_test, dtype=np.float64)
    k_vec = np.arange(k_max + 1, dtype=np.float64)[None, :]  # (1, K+1)
    y_idx = np.arange(n_test)

    for s in range(s_cnt):
        m_col = mu_safe[s, :, None]
        lm_col = log_mu[s, :, None]
        pmf = np.exp(k_vec * lm_col - m_col - lgamma_k[None, :])
        cdf = np.cumsum(pmf, axis=1)
        f_hi_sum += cdf[y_idx, y_int]
        f_lo_sum += np.where(y_int > 0, cdf[y_idx, np.maximum(y_int - 1, 0)], 0.0)
        f_th_sum += cdf[y_idx, thresh_int]

    f_lo = np.clip(f_lo_sum / float(s_cnt), 0.0, 1.0)
    f_hi = np.clip(f_hi_sum / float(s_cnt), f_lo, 1.0)
    exceed_obs_125 = np.clip(1.0 - f_th_sum / float(s_cnt), 0.0, 1.0)

    rng = np.random.default_rng(seed + 31)
    pit_u = rng.uniform(f_lo, f_hi)
    pred_rps = crps_from_draws(y_int, y_samp)

    return pred_loglik, pred_rps, pit_u, exceed_obs_125


def build_normalized_sparse_adj(edges_df: pd.DataFrame, num_nodes: int) -> torch.Tensor:
    src = edges_df["from"].to_numpy(dtype=np.int64)
    dst = edges_df["to"].to_numpy(dtype=np.int64)
    self_idx = np.arange(num_nodes, dtype=np.int64)

    all_src = np.concatenate([src, dst, self_idx])
    all_dst = np.concatenate([dst, src, self_idx])

    pairs = np.unique(np.stack([all_src, all_dst], axis=1), axis=0)
    rows = pairs[:, 0]
    cols = pairs[:, 1]

    deg = np.bincount(rows, minlength=num_nodes).astype(np.float32)
    deg_inv_sqrt = np.where(deg > 0, np.power(deg, -0.5), 0.0).astype(np.float32)
    vals = deg_inv_sqrt[rows] * deg_inv_sqrt[cols]

    indices = torch.tensor(np.stack([rows, cols], axis=0), dtype=torch.long)
    values = torch.tensor(vals, dtype=torch.float32)
    return torch.sparse_coo_tensor(indices, values, size=(num_nodes, num_nodes)).coalesce()


class ResidualPoissonGCN(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 32, dropout: float = 0.2):
        super().__init__()
        self.lin_skip = nn.Linear(in_dim, 1)
        self.gc1 = nn.Linear(in_dim, hidden_dim)
        self.gc2 = nn.Linear(hidden_dim, 1)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        skip = self.lin_skip(x).squeeze(-1)
        h1 = torch.sparse.mm(adj_norm, self.gc1(x))
        h1 = functional.relu(h1)
        h1 = functional.dropout(h1, p=self.dropout, training=self.training)
        gcn_out = torch.sparse.mm(adj_norm, self.gc2(h1)).squeeze(-1)
        return skip + gcn_out


def poisson_nll_loss(eta: torch.Tensor, log_e: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    log_mu = torch.clamp(log_e[mask] + eta[mask], min=-15.0, max=15.0)
    mu = torch.exp(log_mu)
    return torch.mean(mu - y[mask] * log_mu)


def train_and_predict_fold(
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    e_vec: np.ndarray,
    adj_norm: torch.Tensor,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    val_mask: np.ndarray,
    hidden_dim: int,
    dropout: float,
    lr: float,
    weight_decay: float,
    max_epochs: int,
    mc_passes: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    set_reproducible_seed(seed)
    x_t = torch.tensor(x_mat, dtype=torch.float32)
    y_t = torch.tensor(y_vec, dtype=torch.float32)
    log_e_t = torch.tensor(np.log(np.maximum(e_vec, 1e-8)), dtype=torch.float32)
    tr_t = torch.tensor(train_mask, dtype=torch.bool)
    val_t = torch.tensor(val_mask, dtype=torch.bool)

    model = ResidualPoissonGCN(in_dim=x_mat.shape[1], hidden_dim=hidden_dim, dropout=dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val = math.inf
    best_state = None
    patience = 60
    stale = 0

    for epoch in range(max_epochs):
        model.train()
        optimizer.zero_grad()
        eta = model(x_t, adj_norm)
        loss = poisson_nll_loss(eta, log_e_t, y_t, tr_t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        model.eval()
        with torch.no_grad():
            eta_val = model(x_t, adj_norm)
            val_loss = float(poisson_nll_loss(eta_val, log_e_t, y_t, val_t).item())

        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.train()
    eta_draws = np.zeros((mc_passes, x_mat.shape[0]), dtype=np.float32)
    with torch.no_grad():
        for s in range(mc_passes):
            eta_draws[s] = model(x_t, adj_norm).numpy()

    eta_test = np.clip(eta_draws[:, test_mask], -12.0, 12.0)
    rr_draws = np.exp(eta_test)
    mu_draws = np.maximum(rr_draws * e_vec[test_mask][None, :], 1e-8)

    rng = np.random.default_rng(seed)
    y_samp = rng.poisson(lam=mu_draws)

    mu_hat = mu_draws.mean(axis=0)
    rr_hat = rr_draws.mean(axis=0)
    lo95 = np.quantile(y_samp, 0.025, axis=0)
    hi95 = np.quantile(y_samp, 0.975, axis=0)
    exceed_125 = (rr_draws > 1.25).mean(axis=0)

    pred_loglik, pred_rps, pit_u, exceed_obs_125 = compute_poisson_proper_scores(
        y_vec[test_mask], e_vec[test_mask], mu_draws, y_samp, seed
    )
    return mu_hat, rr_hat, lo95, hi95, exceed_125, pred_loglik, pred_rps, pit_u, exceed_obs_125


def run_benchmark(input_dir: Path, output_csv: Path, mc_passes: int, max_epochs: int, regime: str = "random") -> None:
    meta = json.loads((input_dir / "meta.json").read_text(encoding="utf-8"))
    nodes = pd.read_csv(input_dir / "nodes.csv")
    edges = pd.read_csv(input_dir / "edges.csv")
    num_nodes = len(nodes)
    y_all = nodes["y"].to_numpy(dtype=np.float32)
    e_all = nodes["E"].to_numpy(dtype=np.float32)
    folds = nodes["fold"].to_numpy(dtype=np.int64)
    ids = nodes["id"].astype(str).to_numpy()

    adj_norm = build_normalized_sparse_adj(edges, num_nodes)
    torch.set_num_threads(min(3, torch.get_num_threads()))

    records: list[dict] = []
    unique_folds = sorted(np.unique(folds).tolist())
    hidden_dim = int(meta.get("hidden_dim", 32))
    dropout = float(meta.get("dropout", 0.2))
    lr = float(meta.get("lr", 0.01))
    weight_decay = float(meta.get("weight_decay", 1e-3))

    for idx_f, fold_id in enumerate(unique_folds):
        t0 = time.perf_counter()
        train_full, fit_mask, val_mask, test_mask = build_split_masks(
            folds, unique_folds, idx_f, fold_id, regime
        )
        x_std = build_fold_feature_matrix(nodes, meta, train_full)

        mu_hat, rr_hat, lo95, hi95, ex125, pll, prps, pitu, ex_obs = train_and_predict_fold(
            x_mat=x_std,
            y_vec=y_all,
            e_vec=e_all,
            adj_norm=adj_norm,
            train_mask=fit_mask,
            test_mask=test_mask,
            val_mask=val_mask,
            hidden_dim=hidden_dim,
            dropout=dropout,
            lr=lr,
            weight_decay=weight_decay,
            max_epochs=max_epochs,
            mc_passes=mc_passes,
            seed=DEFAULT_SEED + fold_id,
        )
        dt = time.perf_counter() - t0
        ram_mb = get_peak_ram_mb()
        test_idx = np.where(test_mask)[0]
        records.extend(
            pack_prediction_records(
                ids=ids,
                test_idx=test_idx,
                fold_id=fold_id,
                y_all=y_all,
                e_all=e_all,
                mu_hat=mu_hat,
                rr_hat=rr_hat,
                lo95=lo95,
                hi95=hi95,
                exceed_125=ex125,
                runtime_sec=dt,
                peak_ram_mb=ram_mb,
                pred_loglik=pll,
                pred_rps=prps,
                pit_u=pitu,
                exceed_obs_125=ex_obs,
            )
        )

    pd.DataFrame(records).to_csv(output_csv, index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--mc-passes", type=int, default=200)
    parser.add_argument("--max-epochs", type=int, default=400)
    parser.add_argument("--regime", choices=["random", "spatial"], default="random")
    args = parser.parse_args()
    run_benchmark(Path(args.input_dir), Path(args.output_csv), args.mc_passes, args.max_epochs, args.regime)


if __name__ == "__main__":
    main()
