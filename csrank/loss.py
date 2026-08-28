"""Listwise soft Spearman IC (differentiable ranking correlation)."""

from __future__ import annotations

import torch


def pairwise_soft_rank(scores: torch.Tensor, valid: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
    """Differentiable ranks: rank_i ≈ sum_j 1[score_i > score_j] via sigmoid.

    scores: (B, N), valid: (B, N) True = listed in the universe that date.
    Invalid assets are excluded from every pairwise comparison.
    """
    tau = max(float(tau), 1e-4)
    diff = scores.unsqueeze(-1) - scores.unsqueeze(-2)
    pair = valid.unsqueeze(-1) & valid.unsqueeze(-2)
    sr = torch.sigmoid(diff / tau)
    sr = sr.masked_fill(~pair, 0.0)
    return sr.sum(dim=-1)


def _masked_pearson(a: torch.Tensor, b: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    w = valid.float()
    n = w.sum(dim=-1).clamp_min(3.0)
    a = torch.where(valid, a, torch.zeros_like(a))
    b = torch.where(valid, b, torch.zeros_like(b))
    ma = a.sum(dim=-1) / n
    mb = b.sum(dim=-1) / n
    da = (a - ma.unsqueeze(-1)) * w
    db = (b - mb.unsqueeze(-1)) * w
    cov = (da * db).sum(dim=-1) / n
    va = (da.square()).sum(dim=-1) / n
    vb = (db.square()).sum(dim=-1) / n
    return cov / (va.sqrt() * vb.sqrt()).clamp_min(1e-8)


def hard_rank(y: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Average ranks of targets among valid assets. Invalid -> 0."""
    y2 = y.clone()
    y2 = y2.masked_fill(~valid, -1e30)
    # argsort twice: rank 0 = lowest. Average ties via ranking with mask.
    order = torch.argsort(y2, dim=-1, stable=True)
    ranks = torch.argsort(order, dim=-1).float()
    ranks = ranks.masked_fill(~valid, 0.0)
    return ranks


def soft_spearman_loss(
    scores: torch.Tensor,
    y: torch.Tensor,
    valid: torch.Tensor,
    tau: float = 1.0,
    min_list: int = 10,
) -> torch.Tensor:
    """Negative mean soft Spearman over dates with enough valid labelled names."""
    finite = valid & torch.isfinite(y) & torch.isfinite(scores)
    n = finite.sum(dim=-1)
    keep = n >= int(min_list)
    if not bool(keep.any()):
        return scores.sum() * 0.0
    pred_r = pairwise_soft_rank(scores, finite, tau=tau)
    tgt_r = hard_rank(y, finite)
    ic = _masked_pearson(pred_r, tgt_r, finite)
    ic = torch.where(keep, ic, torch.zeros_like(ic))
    return -(ic.sum() / keep.float().sum().clamp_min(1.0))
