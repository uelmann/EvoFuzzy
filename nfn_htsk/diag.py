"""Firing-strength diagnostics — the measurement this phase exists to make.

Reports, for a firing matrix R [n_samples, n_rules]:
  mean firing, normalized entropy of the firing distribution, dead-rule
  fraction (pre-registered: rules never activated across samples) and sample
  sparsity (per-sample share of zeroed rules, reported, never used in verdicts).

v0 firing is reconstructed exactly from the Phase-7 per-fold metas, which carry
the trained memberships (c, s) and exponents — no v0 retraining needed.
"""

from __future__ import annotations

import numpy as np

from nfn.constants import LOG_EPS, N_RULES
from nfn_htsk.constants import DEAD_RULE_EPS


def firing_stats(r: np.ndarray, *, eps: float = DEAD_RULE_EPS, tag: str = "") -> dict:
    """Distribution summary of a non-negative firing matrix [n, R]."""
    r = np.asarray(r, dtype=np.float64)
    if r.ndim != 2 or r.size == 0:
        return {"tag": tag, "status": "empty", "n_samples": 0, "n_rules": int(N_RULES)}
    finite = np.isfinite(r).all(axis=1)
    r = r[finite]
    if r.shape[0] == 0:
        return {"tag": tag, "status": "nonfinite", "n_samples": 0, "n_rules": int(r.shape[1])}
    r = np.maximum(r, 0.0)
    n, n_r = r.shape

    tot = r.sum(axis=1)
    live = tot > 0
    p = np.zeros_like(r)
    p[live] = r[live] / tot[live][:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        logp = np.where(p > 0, np.log(p), 0.0)
    ent = -(p * logp).sum(axis=1)
    ent_norm = ent / np.log(float(n_r)) if n_r > 1 else np.zeros_like(ent)
    ent_norm = ent_norm[live]

    rule_mean = r.mean(axis=0)
    dead_mask = rule_mean < float(eps)
    per_sample_below = (r < float(eps)).mean(axis=1)

    return {
        "tag": tag,
        "status": "ok",
        "n_samples": int(n),
        "n_rules": int(n_r),
        "mean_firing": float(r.mean()),
        "median_firing": float(np.median(r)),
        "max_firing": float(r.max()),
        "firing_p05": float(np.quantile(r, 0.05)),
        "firing_p95": float(np.quantile(r, 0.95)),
        "log10_mean_firing": float(np.log10(max(float(r.mean()), 1e-300))),
        "entropy_norm_mean": float(np.mean(ent_norm)) if ent_norm.size else float("nan"),
        "entropy_norm_median": float(np.median(ent_norm)) if ent_norm.size else float("nan"),
        "entropy_nats_mean": float(np.mean(ent[live])) if int(live.sum()) else float("nan"),
        # PRE-REGISTERED verdict statistic: a rule never activated by any sample
        "dead_rule_fraction": float(dead_mask.mean()),
        "n_dead_rules": int(dead_mask.sum()),
        "dead_rule_ids": [int(i) for i in np.flatnonzero(dead_mask)],
        # reported only — LN-ReLU zeroes ~half the rules per sample BY DESIGN
        "sample_sparsity": float(per_sample_below.mean()),
        "collapsed_sample_frac": float(1.0 - float(live.mean())),
        "rule_mean_min": float(rule_mean.min()),
        "rule_mean_max": float(rule_mean.max()),
        "rule_mean_p10": float(np.quantile(rule_mean, 0.10)),
        "eps": float(eps),
    }


def firing_from_params(
    z: np.ndarray,
    c: np.ndarray,
    s: np.ndarray,
    e: np.ndarray,
    *,
    log_eps: float = LOG_EPS,
) -> tuple[np.ndarray, np.ndarray]:
    """Phase-7 v0 firing, in numpy: returns (r_v0 = exp(u), u)."""
    z = np.asarray(z, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    s = np.maximum(np.asarray(s, dtype=np.float64), 1e-6)
    e = np.asarray(e, dtype=np.float64)
    mu = 1.0 / (1.0 + np.exp(-np.clip((z[:, :, None] - c[None, :, :]) / s[None, :, :], -60.0, 60.0)))
    prim = np.concatenate([mu.reshape(z.shape[0], -1), 1.0 - mu.reshape(z.shape[0], -1)], axis=1)
    prim = np.clip(prim, 0.0, 1.0)
    u = np.log(prim + float(log_eps)) @ e.T
    return np.exp(np.clip(u, -700.0, 700.0)), u


def rows_for_dates(pack, date_ids: np.ndarray, *, max_rows: int = 20000, seed: int = 42) -> np.ndarray:
    parts = []
    for di in np.asarray(date_ids, dtype=np.int64):
        a, b = int(pack.starts[int(di)]), int(pack.ends[int(di)])
        if b > a:
            parts.append(np.arange(a, b, dtype=np.int64))
    if not parts:
        return np.zeros(0, dtype=np.int64)
    idx = np.concatenate(parts)
    if len(idx) > int(max_rows):
        rng = np.random.default_rng(int(seed))
        idx = idx[np.sort(rng.choice(len(idx), size=int(max_rows), replace=False))]
    return idx


def v0_firing_stats_from_meta(pack, date_ids: np.ndarray, meta: dict, *, tag: str) -> dict:
    """Trained-v0 firing, reconstructed from a Phase-7 fold meta (c, s, exponents)."""
    mem = (meta or {}).get("membership") or {}
    e = (meta or {}).get("exponents")
    if not mem or e is None:
        return {"tag": tag, "status": "unavailable", "n_samples": 0}
    idx = rows_for_dates(pack, date_ids)
    if idx.size == 0:
        return {"tag": tag, "status": "empty", "n_samples": 0}
    r, _u = firing_from_params(
        np.asarray(pack.z, dtype=np.float64)[idx],
        np.asarray(mem.get("c"), dtype=np.float64),
        np.asarray(mem.get("s"), dtype=np.float64),
        np.asarray(e, dtype=np.float64),
    )
    out = firing_stats(r, tag=tag)
    out["source"] = "phase7_v0_meta"
    out["fold_id"] = (meta or {}).get("fold_id")
    out["seed"] = (meta or {}).get("seed")
    out["best_epoch"] = (meta or {}).get("best_epoch")
    return out


def v0_firing_stats_at_init(pack, date_ids: np.ndarray, seed: int, *, tag: str) -> dict:
    """Epoch-0 v0 firing from the frozen Phase-7 initialization."""
    from nfn.model import build_nfn

    idx = rows_for_dates(pack, date_ids)
    if idx.size == 0:
        return {"tag": tag, "status": "empty", "n_samples": 0}
    model = build_nfn(int(seed))
    r, _u = firing_from_params(
        np.asarray(pack.z, dtype=np.float64)[idx],
        model.c.detach().cpu().numpy(),
        model.scales().detach().cpu().numpy(),
        model.exponents().detach().cpu().numpy(),
    )
    out = firing_stats(r, tag=tag)
    out["source"] = "phase7_v0_init"
    out["seed"] = int(seed)
    return out


def htsk_firing_stats(model, pack, date_ids: np.ndarray, *, tag: str, device: str = "cpu") -> dict:
    """Cured-model firing on the given dates. eval() so DropRule is off."""
    import torch

    idx = rows_for_dates(pack, date_ids)
    if idx.size == 0:
        return {"tag": tag, "status": "empty", "n_samples": 0}
    was_training = model.training
    model.eval()
    chunks_r, chunks_u = [], []
    with torch.no_grad():
        for start in range(0, len(idx), 4096):
            sl = idx[start : start + 4096]
            z = torch.from_numpy(np.asarray(pack.z, dtype=np.float32)[sl]).to(device)
            r, u = model.firing(z)
            chunks_r.append(r.detach().cpu().numpy())
            chunks_u.append(u.detach().cpu().numpy())
    if was_training:
        model.train()
    r = np.concatenate(chunks_r, axis=0)
    u = np.concatenate(chunks_u, axis=0)
    out = firing_stats(r, tag=tag)
    out["source"] = "nfn_htsk"
    out["log_firing_mean"] = float(np.mean(u))
    out["log_firing_std"] = float(np.std(u))
    out["effective_d"] = float(model.effective_d())
    return out


def mean_stat(rows: list[dict], key: str) -> float:
    vals = []
    for r in rows or []:
        if (r or {}).get("status") != "ok":
            continue
        try:
            v = float(r.get(key))
        except (TypeError, ValueError):
            continue
        if np.isfinite(v):
            vals.append(v)
    return float(np.mean(vals)) if vals else float("nan")


def pathology_row(label: str, rows: list[dict]) -> dict:
    return {
        "label": label,
        "n_cells": int(sum(1 for r in rows or [] if (r or {}).get("status") == "ok")),
        "mean_firing": mean_stat(rows, "mean_firing"),
        "log10_mean_firing": mean_stat(rows, "log10_mean_firing"),
        "entropy_norm": mean_stat(rows, "entropy_norm_mean"),
        "dead_rule_fraction": mean_stat(rows, "dead_rule_fraction"),
        "sample_sparsity": mean_stat(rows, "sample_sparsity"),
        "collapsed_sample_frac": mean_stat(rows, "collapsed_sample_frac"),
    }
