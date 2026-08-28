"""RankIC, deciles, dollar-neutral LS book, Barroso–Santa-Clara vol scale, vol-matched null."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from baseline.evaluate import newey_west_t


def vol_bucket_ids(vol: np.ndarray, n_bins: int = 5) -> np.ndarray:
    """Rank-based quintiles; missing vol gets its own bucket (−1). Copied to avoid importing LightGBM."""
    v = np.asarray(vol, dtype=float)
    n = len(v)
    out = np.full(n, -1, dtype=int)
    m = np.isfinite(v)
    nm = int(m.sum())
    n_bins = int(n_bins)
    if nm < max(4, n_bins):
        out[m] = 0
        return out
    r = pd.Series(v[m]).rank(method="average", pct=True).to_numpy(dtype=float)
    q = np.minimum((r * n_bins).astype(int), n_bins - 1)
    out[m] = q
    return out


def _utc(s) -> pd.Series:
    return pd.to_datetime(s, utc=True).dt.tz_convert("UTC").dt.normalize()


def daily_rank_ic(df: pd.DataFrame, score_col: str = "score", y_col: str = "y") -> pd.Series:
    rows = []
    for dt, g in df.groupby("date", sort=True):
        gg = g.dropna(subset=[score_col, y_col])
        if len(gg) < 5:
            continue
        x = np.asarray(gg[score_col].values, dtype=float)
        y = np.asarray(gg[y_col].values, dtype=float)
        if np.unique(x).size < 2 or np.unique(y).size < 2:
            continue
        res = stats.spearmanr(x, y)
        c = getattr(res, "correlation", None)
        if c is None:
            c = getattr(res, "statistic", np.nan)
        arr = np.asarray(c, dtype=float).reshape(-1)
        if arr.size and np.isfinite(arr[0]):
            rows.append((pd.Timestamp(dt), float(arr[0])))
    if not rows:
        return pd.Series(dtype=float)
    idx, vals = zip(*rows)
    return pd.Series(list(vals), index=pd.DatetimeIndex(list(idx)), dtype=float)


def rankic_summary(ic: pd.Series, horizon: int) -> dict:
    v = ic.dropna().to_numpy(dtype=float)
    return {
        "n_days": int(len(v)),
        "rankic_mean": float(np.mean(v)) if len(v) else float("nan"),
        "rankic_std": float(np.std(v, ddof=1)) if len(v) > 1 else float("nan"),
        "rankic_nw_t": newey_west_t(v, lag=max(int(horizon), 1)),
    }


def fold_sign_count(df: pd.DataFrame) -> int:
    n_pos = 0
    n = 0
    for _, g in df.groupby("fold_id", sort=True):
        ic = daily_rank_ic(g)
        if ic.empty:
            continue
        n += 1
        if float(ic.mean()) > 0:
            n_pos += 1
    return int(n_pos)


def n_folds_in_pred(df: pd.DataFrame) -> int:
    return int(df["fold_id"].nunique()) if "fold_id" in df.columns and len(df) else 0


def decile_mean_y(df: pd.DataFrame, n_dec: int = 10) -> list[float]:
    acc = [[] for _ in range(n_dec)]
    for _, g in df.groupby("date", sort=True):
        gg = g.dropna(subset=["score", "y"])
        if len(gg) < n_dec:
            continue
        try:
            q = pd.qcut(gg["score"], n_dec, labels=False, duplicates="drop")
        except ValueError:
            continue
        tmp = gg.copy()
        tmp["q"] = q
        nq = int(tmp["q"].max()) + 1 if len(tmp) else 0
        if nq != n_dec:
            continue
        for qi, grp in tmp.groupby("q"):
            acc[int(qi)].append(float(grp["y"].mean()))
    return [float(np.mean(a)) if a else float("nan") for a in acc]


def _maxdd(eq: pd.Series) -> float:
    if eq is None or len(eq) == 0:
        return float("nan")
    return float((eq / eq.cummax() - 1.0).min())


def _sharpe(x: pd.Series, ann: int = 365) -> float:
    x = x.dropna()
    if len(x) < 5 or float(x.std()) == 0:
        return float("nan")
    return float(x.mean() / x.std() * np.sqrt(ann))


def long_short_book(
    pred: pd.DataFrame,
    n_side: int = 5,
    cost_bps: float = 10.0,
    target_vol: float = 0.15,
    vol_span: int = 63,
    max_leverage: float = 2.0,
    ann: int = 365,
) -> dict:
    """Dollar-neutral extreme-quantile LS, then Barroso–Santa-Clara vol scaling.

    Weights at t use scores at t. PnL uses next-bar simple returns (ret1).
    Leverage at t uses only unscaled gross returns strictly before t.
    Delisted names (missing ret1) are force-exited: weight goes to 0, no fill assumed.
    """
    df = pred.copy()
    df["date"] = _utc(df["date"])
    df["id"] = df["id"].astype(int)
    dates = sorted(df["date"].unique())
    prev_w = pd.Series(dtype=float)
    unscaled = []
    gross = []
    net = []
    costs = []
    turnovers = []
    eq_dates = []
    n_forced = 0
    rate = float(cost_bps) / 1e4
    k = int(n_side)
    for dt in dates:
        g = df.loc[df["date"] == dt].dropna(subset=["score"])
        g = g[np.isfinite(g["ret1"])]
        if len(g) < max(6, 2 * k):
            w = pd.Series(dtype=float)
        else:
            g = g.sort_values("score", kind="mergesort")
            short = g.head(k)
            long = g.tail(k)
            w = pd.Series(0.0, index=pd.Index(g["id"].astype(int)))
            w.loc[short["id"].astype(int)] = -0.5 / k
            w.loc[long["id"].astype(int)] = 0.5 / k
            w = w[w != 0]
        idx = w.index.union(prev_w.index)
        a = w.reindex(idx).fillna(0.0)
        p = prev_w.reindex(idx).fillna(0.0)
        dw = a - p
        to = 0.5 * float(dw.abs().sum())
        cost0 = float(dw.abs().sum()) * rate
        r0 = 0.0
        if len(w):
            sl = g.set_index("id")["ret1"]
            for iid, wi in w.items():
                if iid in sl.index and np.isfinite(sl.loc[iid]):
                    r0 += float(wi) * float(sl.loc[iid])
                else:
                    n_forced += 1
        unscaled.append(r0)
        turnovers.append(to)
        costs.append(cost0)
        eq_dates.append(dt)
        prev_w = w

    uns = pd.Series(unscaled, index=pd.DatetimeIndex(eq_dates), dtype=float)
    # Lagged realised vol of the unscaled book (Barroso–Santa-Clara).
    trail = uns.shift(1).rolling(int(vol_span), min_periods=max(10, int(vol_span) // 3)).std()
    lev = float(target_vol) / (trail * np.sqrt(ann)).replace(0, np.nan)
    lev = lev.clip(upper=float(max_leverage)).fillna(1.0)
    # Rebuild with scaled weights so costs scale with leverage.
    prev_w = pd.Series(dtype=float)
    n_forced = 0
    gross = []
    net = []
    costs = []
    turnovers = []
    for dt in dates:
        g = df.loc[df["date"] == dt].dropna(subset=["score"])
        g = g[np.isfinite(g["ret1"])]
        L = float(lev.loc[dt]) if dt in lev.index and np.isfinite(lev.loc[dt]) else 1.0
        if len(g) < max(6, 2 * k):
            w0 = pd.Series(dtype=float)
        else:
            g = g.sort_values("score", kind="mergesort")
            short = g.head(k)
            long = g.tail(k)
            w0 = pd.Series(0.0, index=pd.Index(g["id"].astype(int)))
            w0.loc[short["id"].astype(int)] = -0.5 / k
            w0.loc[long["id"].astype(int)] = 0.5 / k
            w0 = w0[w0 != 0]
        w = w0 * L
        idx = w.index.union(prev_w.index)
        a = w.reindex(idx).fillna(0.0)
        p = prev_w.reindex(idx).fillna(0.0)
        dw = a - p
        to = 0.5 * float(dw.abs().sum())
        cost = float(dw.abs().sum()) * rate
        r = 0.0
        if len(w0):
            sl = g.set_index("id")["ret1"]
            for iid, wi in w.items():
                if iid in sl.index and np.isfinite(sl.loc[iid]):
                    r += float(wi) * float(sl.loc[iid])
                else:
                    n_forced += 1
        gross.append(r)
        net.append(r - cost)
        costs.append(cost)
        turnovers.append(to)
        prev_w = w

    gser = pd.Series(gross, index=pd.DatetimeIndex(eq_dates), dtype=float)
    nser = pd.Series(net, index=pd.DatetimeIndex(eq_dates), dtype=float)
    eq_g = (1.0 + gser.fillna(0.0)).cumprod()
    eq_n = (1.0 + nser.fillna(0.0)).cumprod()
    to_s = pd.Series(turnovers, dtype=float)
    return {
        "n_days": int(len(gser)),
        "sharpe_gross": _sharpe(gser, ann=ann),
        "sharpe_net": _sharpe(nser, ann=ann),
        "maxdd_gross": _maxdd(eq_g),
        "maxdd_net": _maxdd(eq_n),
        "turnover_ann": float(to_s.mean() * ann) if len(to_s) else float("nan"),
        "mean_cost": float(np.mean(costs)) if costs else float("nan"),
        "total_gross": float(eq_g.iloc[-1] - 1.0) if len(eq_g) else float("nan"),
        "total_net": float(eq_n.iloc[-1] - 1.0) if len(eq_n) else float("nan"),
        "forced_exits": int(n_forced),
        "mean_leverage": float(lev.mean()) if len(lev) else float("nan"),
        "gross": gser,
        "net": nser,
    }


def vol_matched_shuffle_scores(df: pd.DataFrame, rng: np.random.Generator, n_bins: int = 5) -> pd.DataFrame:
    """Signal-side null: permute scores within date × vol quintile. No retrain."""
    out = df.copy()
    parts = []
    for _, g in out.groupby("date", sort=False):
        g = g.copy()
        n = len(g)
        if n <= 1:
            parts.append(g)
            continue
        vol = g["vol"].to_numpy(dtype=float) if "vol" in g.columns else np.full(n, np.nan)
        buckets = vol_bucket_ids(vol, n_bins=n_bins)
        arr = g["score"].to_numpy(dtype=float).copy()
        for b in np.unique(buckets):
            idx = np.flatnonzero(buckets == b)
            if len(idx) > 1:
                arr[idx] = arr[idx][rng.permutation(len(idx))]
        g["score"] = arr
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def own_null(
    pred: pd.DataFrame,
    cfg: dict,
    horizon: int,
) -> dict:
    """Each configuration vs its own vol-matched score shuffle."""
    bcfg = cfg["backtest"]
    seeds = [int(s) for s in bcfg["null_shuffle_seeds"]][: int(bcfg["n_null"])]
    obs_ic = daily_rank_ic(pred)
    obs = rankic_summary(obs_ic, horizon=horizon)
    book = long_short_book(
        pred,
        n_side=int(bcfg["n_side"]),
        cost_bps=float(bcfg["cost_bps"]),
        target_vol=float(bcfg["target_vol"]),
        vol_span=int(bcfg["vol_span"]),
        max_leverage=float(bcfg["max_leverage"]),
        ann=int(bcfg["ann"]),
    )
    null_ic = []
    null_sharpe = []
    for ss in seeds:
        rng = np.random.default_rng(int(ss))
        sh = vol_matched_shuffle_scores(pred, rng)
        ic = daily_rank_ic(sh)
        sm = rankic_summary(ic, horizon=horizon)
        null_ic.append(sm["rankic_mean"])
        bk = long_short_book(
            sh,
            n_side=int(bcfg["n_side"]),
            cost_bps=float(bcfg["cost_bps"]),
            target_vol=float(bcfg["target_vol"]),
            vol_span=int(bcfg["vol_span"]),
            max_leverage=float(bcfg["max_leverage"]),
            ann=int(bcfg["ann"]),
        )
        null_sharpe.append(bk["sharpe_net"])
    arr = np.asarray(null_ic, dtype=float)
    arr = arr[np.isfinite(arr)]
    p95 = float(np.percentile(arr, 95)) if len(arr) else float("nan")
    p50 = float(np.median(arr)) if len(arr) else float("nan")
    sh_arr = np.asarray(null_sharpe, dtype=float)
    sh_arr = sh_arr[np.isfinite(sh_arr)]
    sh_p95 = float(np.percentile(sh_arr, 95)) if len(sh_arr) else float("nan")
    beats_ic = bool(np.isfinite(obs["rankic_mean"]) and np.isfinite(p95) and obs["rankic_mean"] > p95)
    beats_sh = bool(np.isfinite(book["sharpe_net"]) and np.isfinite(sh_p95) and book["sharpe_net"] > sh_p95)
    return {
        "obs_rankic": obs["rankic_mean"],
        "obs_nw_t": obs["rankic_nw_t"],
        "null_rankic_mean": float(np.mean(arr)) if len(arr) else float("nan"),
        "null_rankic_p95": p95,
        "null_rankic_p50": p50,
        "null_sharpe_net_mean": float(np.mean(sh_arr)) if len(sh_arr) else float("nan"),
        "null_sharpe_net_p95": sh_p95,
        "beats_null_rankic": beats_ic,
        "beats_null_sharpe": beats_sh,
        "beats_own_null": bool(beats_ic),
        "n_null": int(len(arr)),
        "design": "signal-side vol-matched shuffle of scores within date x vol quintile; 15 replicates; no retrain",
    }


def metrics_for_seed(pred: pd.DataFrame, cfg: dict) -> dict:
    h = int(cfg["data"]["horizon"])
    ic = daily_rank_ic(pred)
    sm = rankic_summary(ic, horizon=h)
    dec = decile_mean_y(pred)
    book = long_short_book(
        pred,
        n_side=int(cfg["backtest"]["n_side"]),
        cost_bps=float(cfg["backtest"]["cost_bps"]),
        target_vol=float(cfg["backtest"]["target_vol"]),
        vol_span=int(cfg["backtest"]["vol_span"]),
        max_leverage=float(cfg["backtest"]["max_leverage"]),
        ann=int(cfg["backtest"]["ann"]),
    )
    n_pos = fold_sign_count(pred)
    n_folds = n_folds_in_pred(pred)
    null = own_null(pred, cfg, horizon=h)
    out = {
        **sm,
        "n_folds_positive": int(n_pos),
        "n_folds": int(n_folds),
        "decile_mean_y": dec,
        "sharpe_gross": book["sharpe_gross"],
        "sharpe_net": book["sharpe_net"],
        "maxdd": book["maxdd_net"],
        "turnover_ann": book["turnover_ann"],
        "forced_exits": book["forced_exits"],
        "mean_leverage": book["mean_leverage"],
        "null": null,
        "beats_own_null": null["beats_own_null"],
    }
    return out


def mean_std(values: list[float]) -> dict:
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return {"mean": float("nan"), "std": float("nan"), "n": 0}
    return {
        "mean": float(np.mean(a)),
        "std": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
        "n": int(len(a)),
    }


def aggregate_seeds(per_seed: list[dict]) -> dict:
    keys = [
        "rankic_mean",
        "rankic_nw_t",
        "n_folds_positive",
        "sharpe_gross",
        "sharpe_net",
        "maxdd",
        "turnover_ann",
    ]
    out = {}
    for k in keys:
        out[k] = mean_std([p.get(k) for p in per_seed])
    # deciles: mean/std across seeds per bucket
    decs = [p.get("decile_mean_y") or [] for p in per_seed]
    n_d = max((len(d) for d in decs), default=0)
    dec_ms = []
    for i in range(n_d):
        dec_ms.append(mean_std([d[i] if i < len(d) else float("nan") for d in decs]))
    out["decile_mean_y"] = dec_ms
    n_beat = sum(1 for p in per_seed if p.get("beats_own_null"))
    out["n_seeds_beat_null"] = int(n_beat)
    out["n_seeds"] = int(len(per_seed))
    out["beats_own_null"] = bool(n_beat >= max(4, int(np.ceil(0.8 * len(per_seed))))) if per_seed else False
    # pooled null p95 vs seed-mean RankIC (explicit row)
    null_p95 = mean_std([((p.get("null") or {}).get("null_rankic_p95")) for p in per_seed])
    out["null_rankic_p95"] = null_p95
    out["null_rankic_mean"] = mean_std([((p.get("null") or {}).get("null_rankic_mean")) for p in per_seed])
    return out


def attention_beats_zscore(a0: dict, a1: dict) -> tuple[bool, str]:
    """Clear and stable across seeds: A0 mean RankIC above A1, and A0 mean−std still above A1 mean."""
    a0m = (a0.get("rankic_mean") or {}).get("mean")
    a0s = (a0.get("rankic_mean") or {}).get("std")
    a1m = (a1.get("rankic_mean") or {}).get("mean")
    a0f = (a0.get("n_folds_positive") or {}).get("mean")
    a1f = (a1.get("n_folds_positive") or {}).get("mean")
    if not all(np.isfinite(x) for x in (a0m, a0s, a1m)):
        return False, "missing RankIC mean/std"
    higher = a0m > a1m
    stable = (a0m - a0s) > a1m
    folds = (a0f >= a1f) if (np.isfinite(a0f) and np.isfinite(a1f)) else True
    ok = bool(higher and stable and folds)
    msg = (
        f"A0 RankIC {a0m:.4f}±{a0s:.4f} vs A1 {a1m:.4f}; "
        f"mean-std {a0m - a0s:.4f} vs A1 mean; "
        f"folds+ {a0f} vs {a1f}; higher={higher} stable={stable} folds={folds}"
    )
    return ok, msg
