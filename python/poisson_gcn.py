"""Sparse residual 2-layer Poisson-GCN for areal disease mapping (CPU PyTorch).

Reads exported fold CSV/NPZ artifacts from R/05_tier4_dl_bridge.R, trains a
transductive GCN with Poisson NLL loss masked strictly to training nodes,
performs MC-Dropout forward passes for epistemic uncertainty, and writes
predictions back to CSV.

Naming convention: no leading underscores on functions, methods, classes,
constants, or variables.
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as functional


DEFAULT_SEED = 20261229


def get_peak_ram_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def set_reproducible_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_normalized_sparse_adj(edges_df: pd.DataFrame, num_nodes: int) -> torch.Tensor:
    src = edges_df["from"].to_numpy(dtype=np.int64)
    dst = edges_df["to"].to_numpy(dtype=np.int64)
    self_idx = np.arange(num_nodes, dtype=np.int64)

    all_src = np.concatenate([src, dst, self_idx])
    all_dst = np.concatenate([dst, src, self_idx])

    # Deduplicate undirected edges + self-loops.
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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

    # MC-Dropout forward passes for epistemic uncertainty + Poisson sampling.
    model.train()
    eta_draws = np.zeros((mc_passes, x_mat.shape[0]), dtype=np.float32)
    with torch.no_grad():
        for s in range(mc_passes):
            eta_draws[s] = model(x_t, adj_norm).numpy()

    eta_test = np.clip(eta_draws[:, test_mask], -12.0, 12.0)
    rr_draws = np.exp(eta_test)
    mu_draws = rr_draws * e_vec[test_mask][None, :]

    rng = np.random.default_rng(seed)
    y_samp = rng.poisson(lam=np.maximum(mu_draws, 1e-8))

    mu_hat = mu_draws.mean(axis=0)
    rr_hat = rr_draws.mean(axis=0)
    lo95 = np.quantile(y_samp, 0.025, axis=0)
    hi95 = np.quantile(y_samp, 0.975, axis=0)
    exceed_125 = (rr_draws > 1.25).mean(axis=0)
    return mu_hat, rr_hat, lo95, hi95, exceed_125


def run_benchmark(input_dir: Path, output_csv: Path, mc_passes: int, max_epochs: int, regime: str = "random") -> None:
    meta = json.loads((input_dir / "meta.json").read_text(encoding="utf-8"))
    nodes = pd.read_csv(input_dir / "nodes.csv")
    edges = pd.read_csv(input_dir / "edges.csv")
    feat_cols = meta["feature_cols"]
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
        train_full = folds != fold_id
        test_mask = folds == fold_id

        # Standardize features strictly inside training fold.
        x_raw = nodes[feat_cols].to_numpy(dtype=np.float32)
        mu_f = x_raw[train_full].mean(axis=0)
        sd_f = x_raw[train_full].std(axis=0)
        sd_f = np.where(sd_f == 0, 1.0, sd_f)
        x_std = (x_raw - mu_f) / sd_f

        # Strict spatial inner validation fold in spatial regime (zero neighbor leakage).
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

        mu_hat, rr_hat, lo95, hi95, ex125 = train_and_predict_fold(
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
        for pos, node_i in enumerate(test_idx):
            records.append(
                {
                    "id": ids[node_i],
                    "fold": int(fold_id),
                    "y_obs": float(y_all[node_i]),
                    "E_obs": float(e_all[node_i]),
                    "mu_hat": float(mu_hat[pos]),
                    "rr_hat": float(rr_hat[pos]),
                    "lo95": float(lo95[pos]),
                    "hi95": float(hi95[pos]),
                    "exceed_125": float(ex125[pos]),
                    "runtime_sec": float(dt),
                    "peak_ram_mb": float(ram_mb),
                }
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
