"""Cure 4 — fuzzy c-means on the fold's TRAIN-window feature matrix.

Strictly train-only and walk-forward safe: the caller passes inner-train row
indices only, and `assert_train_only` refuses anything touching the inner
holdout or the validation window.
"""

from __future__ import annotations

import numpy as np

from nfn.constants import MEMBERSHIP_C_INIT, N_FEATURES, N_MEMBERSHIPS
from nfn_htsk.constants import (
    FCM_K,
    FCM_M,
    FCM_MAX_ITER,
    FCM_MAX_ROWS,
    FCM_QUANTILES,
    FCM_SEED,
    FCM_TOL,
)


def fuzzy_cmeans(
    x: np.ndarray,
    *,
    k: int = FCM_K,
    m: float = FCM_M,
    max_iter: int = FCM_MAX_ITER,
    tol: float = FCM_TOL,
    seed: int = FCM_SEED,
) -> dict:
    """Standard FCM. Returns centers V [k, d] plus convergence diagnostics."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"fcm expects a 2-d matrix, got {x.shape}")
    n, d = x.shape
    k = int(k)
    if n < k:
        raise ValueError(f"fcm needs n >= k, got n={n} k={k}")
    rng = np.random.default_rng(int(seed))
    u = rng.random((n, k))
    u /= np.clip(u.sum(axis=1, keepdims=True), 1e-12, None)

    v = np.zeros((k, d), dtype=np.float64)
    n_iter = 0
    shift = float("inf")
    for it in range(int(max_iter)):
        n_iter = it + 1
        um = u**float(m)
        denom = np.clip(um.sum(axis=0)[:, None], 1e-12, None)
        v_new = (um.T @ x) / denom
        shift = float(np.max(np.abs(v_new - v))) if it else float("inf")
        v = v_new
        # squared euclidean distance to every center
        d2 = np.maximum(
            (x**2).sum(axis=1)[:, None] - 2.0 * (x @ v.T) + (v**2).sum(axis=1)[None, :],
            0.0,
        )
        exact = d2 <= 1e-12
        any_exact = exact.any(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = d2 ** (-1.0 / (float(m) - 1.0))
        inv = np.where(np.isfinite(inv), inv, 0.0)
        s = np.clip(inv.sum(axis=1, keepdims=True), 1e-300, None)
        u = inv / s
        if any_exact.any():
            # a point sitting on a center gets all its mass there
            rows = np.flatnonzero(any_exact)
            u[rows] = exact[rows].astype(np.float64)
            u[rows] /= np.clip(u[rows].sum(axis=1, keepdims=True), 1e-12, None)
        if it and shift < float(tol):
            break
    fpc = float((u**2).sum() / float(n)) if n else float("nan")
    return {
        "centers": v,
        "n_iter": int(n_iter),
        "shift": float(shift) if np.isfinite(shift) else None,
        "converged": bool(np.isfinite(shift) and shift < float(tol)),
        "fpc": fpc,
        "n_rows": int(n),
        "k": int(k),
        "occupancy": np.bincount(np.argmax(u, axis=1), minlength=int(k)).astype(int),
    }


def centers_to_membership_anchors(v: np.ndarray) -> np.ndarray:
    """Map FCM centers V [k, J] onto the frozen J×K membership-anchor bank.

    The frozen architecture has one shared bank of K anchors per feature, not
    per-rule Gaussians, so per feature j we take the K empirical quantiles of
    the k cluster coordinates {V[:, j]}. The v0 anchors (-0.67, 0, +0.67) are
    the standard-normal quantiles at the same probabilities, so this is the
    data-driven replacement for a distributional assumption — same shape, same
    low/mid/high semantics, nothing else touched.
    """
    v = np.asarray(v, dtype=np.float64)
    if v.shape[1] != int(N_FEATURES):
        raise ValueError(f"fcm centers must have {N_FEATURES} columns, got {v.shape}")
    q = np.quantile(v, np.asarray(FCM_QUANTILES, dtype=np.float64), axis=0).T  # [J, K]
    q = np.sort(q, axis=1)
    if q.shape != (int(N_FEATURES), int(N_MEMBERSHIPS)):
        raise ValueError(f"anchor shape {q.shape} != {(N_FEATURES, N_MEMBERSHIPS)}")
    # A degenerate feature (all clusters identical along j) would collapse the
    # three anchors onto one point and kill that feature's memberships; fall
    # back to the frozen anchors for that feature only.
    base = np.asarray(MEMBERSHIP_C_INIT, dtype=np.float64)
    span = q[:, -1] - q[:, 0]
    degenerate = ~np.isfinite(span) | (span < 1e-6)
    if degenerate.any():
        q[degenerate] = base[None, :]
    return np.ascontiguousarray(q, dtype=np.float64)


def subsample_rows(row_idx: np.ndarray, *, max_rows: int = FCM_MAX_ROWS, seed: int = FCM_SEED) -> np.ndarray:
    """Deterministic cap on the clustering fit size. Order preserved."""
    row_idx = np.asarray(row_idx, dtype=np.int64)
    if len(row_idx) <= int(max_rows):
        return row_idx
    rng = np.random.default_rng(int(seed))
    keep = rng.choice(len(row_idx), size=int(max_rows), replace=False)
    return row_idx[np.sort(keep)]


def assert_train_only(
    pack,
    row_idx: np.ndarray,
    *,
    fold,
    forbidden_date_ids: np.ndarray,
) -> dict:
    """Walk-forward safety: nothing at or after val_start, nothing from the holdout."""
    import pandas as pd

    row_idx = np.asarray(row_idx, dtype=np.int64)
    if row_idx.size == 0:
        raise RuntimeError("FCM train-only assert: empty clustering set")
    d_ids = np.asarray(pack.date_id, dtype=np.int64)[row_idx]
    forbidden = set(int(x) for x in np.asarray(forbidden_date_ids, dtype=np.int64).ravel())
    overlap = sorted(set(int(x) for x in np.unique(d_ids)) & forbidden)
    if overlap:
        raise RuntimeError(
            f"FCM train-only assert FAILED: {len(overlap)} holdout/val date ids in the "
            f"clustering set (first={overlap[:5]}) fold={getattr(fold, 'fold_id', '?')}"
        )
    dates = pd.DatetimeIndex(pd.to_datetime(np.asarray(pack.dates)[np.unique(d_ids)], utc=True))
    max_date = pd.Timestamp(dates.max())
    val_start = pd.Timestamp(fold.val_start)
    train_end = pd.Timestamp(fold.train_end)
    for t in (val_start, train_end):
        if t.tzinfo is None:
            raise RuntimeError("fold bounds must be tz-aware")
    if max_date >= val_start:
        raise RuntimeError(
            f"FCM train-only assert FAILED: max clustering date {max_date} >= val_start {val_start} "
            f"fold={getattr(fold, 'fold_id', '?')}"
        )
    if max_date > train_end:
        raise RuntimeError(
            f"FCM train-only assert FAILED: max clustering date {max_date} > train_end {train_end} "
            f"fold={getattr(fold, 'fold_id', '?')}"
        )
    return {
        "passed": True,
        "n_rows": int(len(row_idx)),
        "n_dates": int(len(np.unique(d_ids))),
        "max_date": str(max_date.date()),
        "val_start": str(val_start.date()),
        "train_end": str(train_end.date()),
    }


def fcm_centers_for_fold(
    pack,
    fold,
    inner_tr_date_ids: np.ndarray,
    forbidden_date_ids: np.ndarray,
    *,
    seed: int = FCM_SEED,
) -> tuple[np.ndarray, dict]:
    """FCM anchors for one fold from inner-train rows only."""
    inner_tr_date_ids = np.asarray(inner_tr_date_ids, dtype=np.int64)
    rows = []
    for di in inner_tr_date_ids:
        a, b = int(pack.starts[int(di)]), int(pack.ends[int(di)])
        if b > a:
            rows.append(np.arange(a, b, dtype=np.int64))
    if not rows:
        raise RuntimeError("FCM: no train rows")
    row_idx = np.concatenate(rows)
    guard = assert_train_only(pack, row_idx, fold=fold, forbidden_date_ids=forbidden_date_ids)
    fit_idx = subsample_rows(row_idx, seed=int(seed))
    x = np.asarray(pack.z, dtype=np.float64)[fit_idx]
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    res = fuzzy_cmeans(x, seed=int(seed))
    anchors = centers_to_membership_anchors(res["centers"])
    diag = {
        "train_only": guard,
        "n_fit_rows": int(len(fit_idx)),
        "n_train_rows": int(len(row_idx)),
        "n_iter": res["n_iter"],
        "converged": res["converged"],
        "fpc": res["fpc"],
        "k": res["k"],
        "occupancy": [int(x) for x in res["occupancy"]],
        "empty_clusters": int(sum(1 for c in res["occupancy"] if int(c) == 0)),
        "anchor_mean": [float(x) for x in anchors.mean(axis=0)],
        "anchor_min": float(np.min(anchors)),
        "anchor_max": float(np.max(anchors)),
    }
    return anchors, diag
