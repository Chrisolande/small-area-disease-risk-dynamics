"""Pure-PyTorch Residual Negative-Binomial GATv2 & Attention Laplacian Exporter.

Implements two modes on CPU or CUDA with zero PyTorch Geometric dependency:
  1. nb_gat: Overdispersed Negative-Binomial 2-layer multi-head GATv2 with
     linear skip connection, strict train-fold preprocessing (continuous z-score,
     categorical mode fallback), strict spatial inner validation in spatial CV,
     renormalized MC-Dropout attention, learned log-dispersion theta, and exact
     Negative-Binomial proper count scoring (pred_loglik, pred_rps, pit_u, exceed_obs_125).
  2. export_attn: Trains 2-layer GATv2 on a pre-defined covariate k-NN graph
     per fold (Bamidele et al. 2026 Algorithm 1) with NB NLL, averages Layer-2
     attention weights across heads and MC-Dropout passes, and writes per-fold
     attention-weighted edge CSVs for R-INLA generic1 + BYM2.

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


def compute_negbin_proper_scores(
    y_test: np.ndarray,
    e_test: np.ndarray,
    mu_draws: np.ndarray,
    y_samp: np.ndarray,
    theta_hat: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact NB proper count scoring rules from (S, n_test) mean draws + theta_hat."""
    s_cnt, n_test = mu_draws.shape
    y_int = np.rint(y_test).astype(np.int64)
    thresh_int = np.floor(1.25 * e_test).astype(np.int64)
    k_max = int(max(int(y_int.max()), int(thresh_int.max()), 1))
    th = max(float(theta_hat), 1e-4)

    k_grid = torch.arange(k_max + 1, dtype=torch.float64)
    lgamma_k_th = torch.lgamma(k_grid + th).numpy()
    lgamma_k1 = torch.lgamma(k_grid + 1.0).numpy()
    lgamma_th = float(torch.lgamma(torch.tensor(th, dtype=torch.float64)).item())
    const_k = lgamma_k_th - lgamma_th - lgamma_k1  # (K+1,)

    mu_safe = np.maximum(mu_draws.astype(np.float64), 1e-8)
    log_mu = np.log(mu_safe)
    log_th = math.log(th)
    log_th_mu = np.log(th + mu_safe)

    # Exact predictive log-likelihood log(1/S * sum_s dnbinom(y_i | mu_{i,s}, theta)).
    log_pmf_y = (
        const_k[y_int][None, :]
        + th * (log_th - log_th_mu)
        + y_int[None, :] * (log_mu - log_th_mu)
    )
    max_lp = log_pmf_y.max(axis=0)
    pred_loglik = max_lp + np.log(np.mean(np.exp(log_pmf_y - max_lp[None, :]), axis=0))

    # Exact mixture NB CDF at y-1, y, and floor(1.25*E).
    f_lo_sum = np.zeros(n_test, dtype=np.float64)
    f_hi_sum = np.zeros(n_test, dtype=np.float64)
    f_th_sum = np.zeros(n_test, dtype=np.float64)
    k_vec = np.arange(k_max + 1, dtype=np.float64)[None, :]
    y_idx = np.arange(n_test)

    for s in range(s_cnt):
        ltm = log_th_mu[s, :, None]
        lm = log_mu[s, :, None]
        log_p = const_k[None, :] + th * (log_th - ltm) + k_vec * (lm - ltm)
        pmf = np.exp(np.clip(log_p, -700.0, 0.0))
        cdf = np.cumsum(pmf, axis=1)
        f_hi_sum += cdf[y_idx, y_int]
        f_lo_sum += np.where(y_int > 0, cdf[y_idx, np.maximum(y_int - 1, 0)], 0.0)
        f_th_sum += cdf[y_idx, thresh_int]

    f_lo = np.clip(f_lo_sum / float(s_cnt), 0.0, 1.0)
    f_hi = np.clip(f_hi_sum / float(s_cnt), f_lo, 1.0)
    exceed_obs_125 = np.clip(1.0 - f_th_sum / float(s_cnt), 0.0, 1.0)

    rng = np.random.default_rng(seed + 31)
    pit_u = rng.uniform(f_lo, f_hi)

    # Fair finite-sample discrete RPS / CRPS from Gamma-Poisson draws y_samp.
    ys = np.sort(y_samp.astype(np.float64), axis=0)
    w_j = (2.0 * np.arange(1, s_cnt + 1, dtype=np.float64) - float(s_cnt) - 1.0)[:, None]
    term1 = np.mean(np.abs(ys - y_int[None, :]), axis=0)
    term2 = np.sum(w_j * ys, axis=0) / float(s_cnt * (s_cnt - 1))
    pred_rps = np.maximum(term1 - term2, 0.0)

    return pred_loglik, pred_rps, pit_u, exceed_obs_125


def edge_softmax(scores: torch.Tensor, dst: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Numerically stable segment softmax over incoming edges grouped by dst."""
    num_heads = scores.shape[1]
    max_per_dst = torch.full(
        (num_nodes, num_heads), -1e9, dtype=scores.dtype, device=scores.device
    )
    max_per_dst.scatter_reduce_(
        0, dst.unsqueeze(1).expand(-1, num_heads), scores, reduce="amax", include_self=True
    )
    shifted = torch.exp(torch.clamp(scores - max_per_dst[dst], min=-30.0, max=30.0))
    denom = torch.zeros((num_nodes, num_heads), dtype=scores.dtype, device=scores.device)
    denom.index_add_(0, dst, shifted)
    return shifted / torch.clamp(denom[dst], min=1e-12)


class SparseGATv2Layer(nn.Module):
    """Dynamic graph attention layer (Brody et al. 2022) over directed edge lists."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        heads: int = 4,
        concat: bool = True,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.heads = heads
        self.out_dim = out_dim
        self.concat = concat
        self.dropout = dropout
        self.lin_src = nn.Linear(in_dim, heads * out_dim, bias=False)
        self.lin_dst = nn.Linear(in_dim, heads * out_dim, bias=True)
        self.att = nn.Parameter(torch.empty(heads, out_dim))
        nn.init.xavier_uniform_(self.att)

    def forward(
        self,
        x: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        num_nodes = x.shape[0]
        h_src = self.lin_src(x).view(num_nodes, self.heads, self.out_dim)
        h_dst = self.lin_dst(x).view(num_nodes, self.heads, self.out_dim)

        pair = functional.leaky_relu(h_src[src] + h_dst[dst], negative_slope=0.2)
        scores = (pair * self.att.unsqueeze(0)).sum(dim=-1)
        alpha = edge_softmax(scores, dst, num_nodes)
        if self.training and self.dropout > 0.0:
            keep = (torch.rand_like(alpha) >= self.dropout).to(alpha.dtype)
            alpha_drop = alpha * keep
            denom = torch.zeros(
                (num_nodes, self.heads), dtype=alpha.dtype, device=alpha.device
            )
            denom.index_add_(0, dst, alpha_drop)
            alpha_drop = torch.where(
                denom[dst] > 1e-12,
                alpha_drop / torch.clamp(denom[dst], min=1e-12),
                alpha,
            )
        else:
            alpha_drop = alpha

        messages = h_src[src] * alpha_drop.unsqueeze(-1)
        out = torch.zeros(
            (num_nodes, self.heads, self.out_dim), dtype=x.dtype, device=x.device
        )
        out.index_add_(0, dst, messages)

        if self.concat:
            out = out.reshape(num_nodes, self.heads * self.out_dim)
        else:
            out = out.mean(dim=1)

        if return_attn:
            return out, alpha.detach()
        return out, None


class ResidualNBGATv2(nn.Module):
    """2-layer residual GATv2 with learnable Negative Binomial dispersion."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 16,
        heads: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.lin_skip = nn.Linear(in_dim, 1)
        self.gat1 = SparseGATv2Layer(in_dim, hidden_dim, heads=heads, concat=True, dropout=dropout)
        self.norm1 = nn.LayerNorm(hidden_dim * heads)
        self.gat2 = SparseGATv2Layer(
            hidden_dim * heads, hidden_dim, heads=heads, concat=False, dropout=dropout
        )
        self.out_head = nn.Linear(hidden_dim, 1)
        self.dropout = dropout
        self.log_theta = nn.Parameter(torch.tensor(math.log(5.0), dtype=torch.float32))

    def forward(
        self,
        x: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        skip = self.lin_skip(x).squeeze(-1)
        h1, _ = self.gat1(x, src, dst, return_attn=False)
        h1 = self.norm1(h1)
        h1 = functional.elu(h1)
        h1 = functional.dropout(h1, p=self.dropout, training=self.training)
        h2, attn2 = self.gat2(h1, src, dst, return_attn=return_attn)
        h2 = functional.elu(h2)
        h2 = functional.dropout(h2, p=self.dropout, training=self.training)
        eta = skip + self.out_head(h2).squeeze(-1)
        return eta, attn2


def negbin_nll_loss(
    eta: torch.Tensor,
    log_e: torch.Tensor,
    y: torch.Tensor,
    log_theta: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    log_mu = torch.clamp(log_e[mask] + eta[mask], min=-12.0, max=12.0)
    mu = torch.exp(log_mu)
    theta = torch.exp(torch.clamp(log_theta, min=-2.0, max=8.0))
    ym = y[mask]
    log_prob = (
        torch.lgamma(ym + theta)
        - torch.lgamma(theta)
        - torch.lgamma(ym + 1.0)
        + theta * (torch.log(theta) - torch.log(theta + mu))
        + ym * (log_mu - torch.log(theta + mu))
    )
    return -torch.mean(log_prob)


def build_directed_edges(
    edges_df: pd.DataFrame, num_nodes: int, add_self_loops: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    src = edges_df["from"].to_numpy(dtype=np.int64)
    dst = edges_df["to"].to_numpy(dtype=np.int64)
    if add_self_loops:
        self_idx = np.arange(num_nodes, dtype=np.int64)
        all_src = np.concatenate([src, dst, self_idx])
        all_dst = np.concatenate([dst, src, self_idx])
    else:
        all_src = np.concatenate([src, dst])
        all_dst = np.concatenate([dst, src])
    pairs = np.unique(np.stack([all_src, all_dst], axis=1), axis=0)
    return pairs[:, 0], pairs[:, 1]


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


def fit_gatv2_fold(
    x_std: np.ndarray,
    y_vec: np.ndarray,
    e_vec: np.ndarray,
    src_np: np.ndarray,
    dst_np: np.ndarray,
    fit_mask: np.ndarray,
    val_mask: np.ndarray,
    hidden_dim: int,
    heads: int,
    dropout: float,
    lr: float,
    weight_decay: float,
    max_epochs: int,
    seed: int,
    device: torch.device,
) -> ResidualNBGATv2:
    set_reproducible_seed(seed)
    x_t = torch.tensor(x_std, dtype=torch.float32, device=device)
    y_t = torch.tensor(y_vec, dtype=torch.float32, device=device)
    log_e_t = torch.tensor(np.log(np.maximum(e_vec, 1e-8)), dtype=torch.float32, device=device)
    src_t = torch.tensor(src_np, dtype=torch.long, device=device)
    dst_t = torch.tensor(dst_np, dtype=torch.long, device=device)
    fit_t = torch.tensor(fit_mask, dtype=torch.bool, device=device)
    val_t = torch.tensor(val_mask, dtype=torch.bool, device=device)

    model = ResidualNBGATv2(
        in_dim=x_std.shape[1], hidden_dim=hidden_dim, heads=heads, dropout=dropout
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val = math.inf
    best_state = None
    patience = 60
    stale = 0

    for epoch in range(max_epochs):
        model.train()
        optimizer.zero_grad()
        eta, _ = model(x_t, src_t, dst_t, return_attn=False)
        loss = negbin_nll_loss(eta, log_e_t, y_t, model.log_theta, fit_t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        model.eval()
        with torch.no_grad():
            eta_val, _ = model(x_t, src_t, dst_t, return_attn=False)
            val_loss = float(negbin_nll_loss(eta_val, log_e_t, y_t, model.log_theta, val_t).item())

        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return model


def run_nb_gat(
    input_dir: Path,
    output_csv: Path,
    regime: str,
    mc_passes: int,
    max_epochs: int,
) -> None:
    meta = json.loads((input_dir / "meta.json").read_text(encoding="utf-8"))
    nodes = pd.read_csv(input_dir / "nodes.csv")
    edges = pd.read_csv(input_dir / "edges.csv")
    num_nodes = len(nodes)
    y_all = nodes["y"].to_numpy(dtype=np.float32)
    e_all = nodes["E"].to_numpy(dtype=np.float32)
    folds = nodes["fold"].to_numpy(dtype=np.int64)
    ids = nodes["id"].astype(str).to_numpy()

    src_np, dst_np = build_directed_edges(edges, num_nodes, add_self_loops=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(3, torch.get_num_threads()))

    hidden_dim = int(meta.get("hidden_dim", 16))
    heads = int(meta.get("heads", 4))
    dropout = float(meta.get("dropout", 0.2))
    lr = float(meta.get("lr", 0.008))
    weight_decay = float(meta.get("weight_decay", 1e-3))

    records: list[dict] = []
    unique_folds = sorted(np.unique(folds).tolist())
    src_t = torch.tensor(src_np, dtype=torch.long, device=device)
    dst_t = torch.tensor(dst_np, dtype=torch.long, device=device)

    for idx_f, fold_id in enumerate(unique_folds):
        t0 = time.perf_counter()
        train_full, fit_mask, val_mask, test_mask = build_split_masks(
            folds, unique_folds, idx_f, fold_id, regime
        )

        x_std = build_fold_feature_matrix(nodes, meta, train_full)

        model = fit_gatv2_fold(
            x_std=x_std,
            y_vec=y_all,
            e_vec=e_all,
            src_np=src_np,
            dst_np=dst_np,
            fit_mask=fit_mask,
            val_mask=val_mask,
            hidden_dim=hidden_dim,
            heads=heads,
            dropout=dropout,
            lr=lr,
            weight_decay=weight_decay,
            max_epochs=max_epochs,
            seed=DEFAULT_SEED + fold_id,
            device=device,
        )

        theta_hat = float(torch.exp(torch.clamp(model.log_theta, min=-2.0, max=8.0)).item())
        x_t = torch.tensor(x_std, dtype=torch.float32, device=device)

        model.train()
        eta_draws = np.zeros((mc_passes, num_nodes), dtype=np.float32)
        with torch.no_grad():
            for s in range(mc_passes):
                eta_s, _ = model(x_t, src_t, dst_t, return_attn=False)
                eta_draws[s] = eta_s.detach().cpu().numpy()

        eta_test = np.clip(eta_draws[:, test_mask], -12.0, 12.0)
        rr_draws = np.exp(eta_test)
        mu_draws = np.maximum(rr_draws * e_all[test_mask][None, :], 1e-8)

        rng = np.random.default_rng(DEFAULT_SEED + fold_id)
        lam_draws = rng.gamma(shape=theta_hat, scale=mu_draws / theta_hat)
        y_samp = rng.poisson(lam=np.maximum(lam_draws, 1e-8))

        mu_hat = mu_draws.mean(axis=0)
        rr_hat = rr_draws.mean(axis=0)
        lo95 = np.quantile(y_samp, 0.025, axis=0)
        hi95 = np.quantile(y_samp, 0.975, axis=0)
        exceed_125 = (rr_draws > 1.25).mean(axis=0)

        pll, prps, pitu, ex_obs = compute_negbin_proper_scores(
            y_all[test_mask], e_all[test_mask], mu_draws, y_samp, theta_hat, DEFAULT_SEED + fold_id
        )

        dt = time.perf_counter() - t0
        ram_mb = get_peak_ram_mb()
        test_idx = np.where(test_mask)[0]
        print(
            f"[nb_gat/{regime}] fold={fold_id} device={device.type} "
            f"theta={theta_hat:.2f} ll={pll.mean():.3f} dt={dt:.2f}s ram={ram_mb:.0f}MB",
            flush=True,
        )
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
                    "exceed_125": float(exceed_125[pos]),
                    "runtime_sec": float(dt),
                    "peak_ram_mb": float(ram_mb),
                    "theta_hat": float(theta_hat),
                    "pred_loglik": float(pll[pos]),
                    "pred_rps": float(prps[pos]),
                    "pit_u": float(pitu[pos]),
                    "exceed_obs_125": float(ex_obs[pos]),
                }
            )

    pd.DataFrame(records).to_csv(output_csv, index=False)


def run_export_attn(
    input_dir: Path,
    output_dir: Path,
    regime: str,
    mc_passes: int,
    max_epochs: int,
) -> None:
    """Export per-fold MC-Dropout averaged Layer-2 attention weights on covariate k-NN edges."""
    meta = json.loads((input_dir / "meta.json").read_text(encoding="utf-8"))
    nodes = pd.read_csv(input_dir / "nodes.csv")
    num_nodes = len(nodes)
    y_all = nodes["y"].to_numpy(dtype=np.float32)
    e_all = nodes["E"].to_numpy(dtype=np.float32)
    folds = nodes["fold"].to_numpy(dtype=np.int64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(3, torch.get_num_threads()))

    hidden_dim = int(meta.get("hidden_dim", 16))
    heads = int(meta.get("heads", 4))
    dropout = float(meta.get("dropout", 0.2))
    lr = float(meta.get("lr", 0.008))
    weight_decay = float(meta.get("weight_decay", 1e-3))

    output_dir.mkdir(parents=True, exist_ok=True)
    unique_folds = sorted(np.unique(folds).tolist())
    timings: dict[str, float] = {}

    for idx_f, fold_id in enumerate(unique_folds):
        t0 = time.perf_counter()
        edge_file = input_dir / f"cov_edges_fold_{fold_id:02d}.csv"
        cov_edges = pd.read_csv(edge_file)
        src_np, dst_np = build_directed_edges(cov_edges, num_nodes, add_self_loops=False)

        train_full, fit_mask, val_mask, _ = build_split_masks(
            folds, unique_folds, idx_f, fold_id, regime
        )
        x_std = build_fold_feature_matrix(nodes, meta, train_full)

        model = fit_gatv2_fold(
            x_std=x_std,
            y_vec=y_all,
            e_vec=e_all,
            src_np=src_np,
            dst_np=dst_np,
            fit_mask=fit_mask,
            val_mask=val_mask,
            hidden_dim=hidden_dim,
            heads=heads,
            dropout=dropout,
            lr=lr,
            weight_decay=weight_decay,
            max_epochs=max_epochs,
            seed=DEFAULT_SEED + fold_id,
            device=device,
        )

        x_t = torch.tensor(x_std, dtype=torch.float32, device=device)
        src_t = torch.tensor(src_np, dtype=torch.long, device=device)
        dst_t = torch.tensor(dst_np, dtype=torch.long, device=device)

        model.train()
        attn_sum = np.zeros(len(src_np), dtype=np.float64)
        with torch.no_grad():
            for _ in range(mc_passes):
                _, attn2 = model(x_t, src_t, dst_t, return_attn=True)
                attn_sum += attn2.mean(dim=1).cpu().numpy()
        attn_mean = attn_sum / float(mc_passes)

        dt = time.perf_counter() - t0
        timings[str(fold_id)] = dt
        out_edges = pd.DataFrame(
            {"from": src_np, "to": dst_np, "weight": attn_mean.astype(np.float64)}
        )
        out_edges.to_csv(output_dir / f"attn_edges_fold_{fold_id:02d}.csv", index=False)
        print(
            f"[export_attn/{regime}] fold={fold_id} device={device.type} "
            f"edges={len(src_np)} mean_w={attn_mean.mean():.4f} dt={dt:.2f}s",
            flush=True,
        )

    (output_dir / "stage1_timings.json").write_text(
        json.dumps(timings, indent=2), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["nb_gat", "export_attn"], required=True)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-csv", default="")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--regime", choices=["random", "spatial"], default="random")
    parser.add_argument("--mc-passes", type=int, default=200)
    parser.add_argument("--max-epochs", type=int, default=400)
    args = parser.parse_args()

    if args.mode == "nb_gat":
        run_nb_gat(
            Path(args.input_dir),
            Path(args.output_csv),
            args.regime,
            args.mc_passes,
            args.max_epochs,
        )
    else:
        run_export_attn(
            Path(args.input_dir),
            Path(args.output_dir),
            args.regime,
            args.mc_passes,
            args.max_epochs,
        )


if __name__ == "__main__":
    main()
