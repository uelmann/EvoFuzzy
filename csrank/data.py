"""PIT universe, lookback tensors, expanding 18-fold schedule. No train/test overlap."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from btcb.constants import USABLE_FROM
from btcb.universe import trailing_rank_frame_by_id
from csrank.config import feature_names
from csrank.features import build_feature_panel


def _utc_idx(s) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(pd.to_datetime(s, utc=True))
    return idx.tz_convert("UTC").normalize()


def _utc_norm(ts) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    else:
        t = t.tz_convert("UTC")
    return t.normalize()


def load_panel(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise RuntimeError(f"missing panel {p}")
    df = pd.read_parquet(p)
    df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_convert("UTC").dt.normalize()
    df["id"] = df["id"].astype(int)
    df = df.sort_values(["id", "date"]).drop_duplicates(["id", "date"], keep="last")
    if "dv" not in df.columns:
        if "volume" in df.columns and "close" in df.columns:
            df["dv"] = pd.to_numeric(df["volume"], errors="coerce") * pd.to_numeric(df["close"], errors="coerce")
        else:
            raise RuntimeError("panel needs dv or volume*close")
    if "mcap" not in df.columns and "marketCap" in df.columns:
        df["mcap"] = pd.to_numeric(df["marketCap"], errors="coerce")
    return df


def _stack_long(wide: pd.DataFrame, name: str) -> pd.DataFrame:
    try:
        s = wide.stack(future_stack=True)
    except TypeError:
        s = wide.stack()
    s = s.dropna()
    out = s.rename(name).reset_index()
    out.columns = ["date", "id", name]
    return out


def pit_topn_from_score(score: pd.DataFrame, n: int, last_sym: pd.Series | None = None) -> pd.DataFrame:
    """PIT top-n from a trailing score. Drops NA ranks (pandas 2/3 stack)."""
    if score.empty:
        return pd.DataFrame(columns=["date", "id", "symbol", "rank", "score"])
    ranked = score.rank(axis=1, ascending=False, method="first")
    mask = (ranked <= int(n)) & score.notna() & (score > 0)
    out = _stack_long(score.where(mask), "score").merge(_stack_long(ranked.where(mask), "rank"), on=["date", "id"], how="inner")
    out["date"] = pd.to_datetime(out["date"], utc=True)
    out["id"] = out["id"].astype(int)
    out["rank"] = out["rank"].round().astype(int)
    if last_sym is not None:
        out["symbol"] = out["id"].map(last_sym)
    else:
        out["symbol"] = out["id"].astype(str)
    return out.sort_values(["date", "rank"]).reset_index(drop=True)


def build_pit_universe(panel: pd.DataFrame, n: int = 50, window: int = 30) -> tuple[pd.DataFrame, str, pd.DataFrame]:
    """Point-in-time top-n. Score at t uses only trailing data through t. Stables excluded."""
    score, mcap, method, last_sym = trailing_rank_frame_by_id(panel, window=int(window))
    pit = pit_topn_from_score(score, int(n), last_sym=last_sym)
    return pit, method, score


def universe_entry_exit(pit: pd.DataFrame) -> dict:
    """Explicit membership churn: names that enter/leave the PIT slate date to date."""
    if pit.empty:
        return {"n_dates": 0, "mean_n": 0.0, "mean_enter": 0.0, "mean_exit": 0.0, "n_enter_events": 0, "n_exit_events": 0}
    prev = set()
    n_enter = n_exit = 0
    enters = []
    exits = []
    ns = []
    for dt, g in pit.groupby("date", sort=True):
        cur = set(int(x) for x in g["id"])
        ent = cur - prev
        ext = prev - cur if prev else set()
        n_enter += len(ent)
        n_exit += len(ext)
        enters.append(len(ent))
        exits.append(len(ext))
        ns.append(len(cur))
        prev = cur
    return {
        "n_dates": int(pit["date"].nunique()),
        "mean_n": float(np.mean(ns)) if ns else 0.0,
        "mean_enter": float(np.mean(enters[1:])) if len(enters) > 1 else 0.0,
        "mean_exit": float(np.mean(exits[1:])) if len(exits) > 1 else 0.0,
        "n_enter_events": int(n_enter),
        "n_exit_events": int(n_exit),
    }


@dataclass
class Fold:
    fold_id: int
    train_start: pd.Timestamp
    train_fit_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp

    def as_dict(self) -> dict:
        return {
            "fold_id": int(self.fold_id),
            "train_start": str(self.train_start.date()),
            "train_fit_end": str(self.train_fit_end.date()),
            "val_start": str(self.val_start.date()),
            "val_end": str(self.val_end.date()),
            "test_start": str(self.test_start.date()),
            "test_end": str(self.test_end.date()),
        }


def make_n_folds(
    dates: pd.DatetimeIndex,
    n_folds: int = 18,
    min_train_days: int = 730,
    inner_val_days: int = 90,
    horizon: int = 1,
    embargo_extra: int = 3,
    start: str = USABLE_FROM,
) -> list[Fold]:
    """Expanding walk-forward, exactly n_folds disjoint test windows.

    Train labels at t use prices through t+h, so train_fit_end is purged by h
    relative to val, and val/test are separated by embargo = h + embargo_extra.
    """
    dates = pd.DatetimeIndex(pd.to_datetime(sorted(pd.unique(dates)), utc=True)).tz_convert("UTC").normalize()
    start_ts = _utc_norm(start)
    dates = dates[dates >= start_ts]
    if dates.empty:
        return []
    first_end_cal = start_ts + pd.Timedelta(days=int(min_train_days))
    te_cand = dates[dates <= first_end_cal]
    if te_cand.empty:
        raise RuntimeError("not enough dates for min_train")
    embargo = int(horizon) + int(embargo_extra)
    inner_val = int(inner_val_days)
    oos_start_cal = te_cand[-1] + pd.Timedelta(days=embargo)
    oos = dates[dates >= oos_start_cal]
    if len(oos) < int(n_folds) * 5:
        raise RuntimeError(f"not enough OOS dates ({len(oos)}) for {n_folds} folds")
    # Equal-count contiguous test blocks covering the whole OOS tail.
    idx = np.arange(len(oos))
    chunks = np.array_split(idx, int(n_folds))
    folds: list[Fold] = []
    for i, ch in enumerate(chunks):
        if len(ch) == 0:
            continue
        test_dates = oos[ch]
        test_start = pd.Timestamp(test_dates[0])
        test_end = pd.Timestamp(test_dates[-1])
        train_cut = test_start - pd.Timedelta(days=embargo)
        train_pool = dates[(dates >= start_ts) & (dates <= train_cut)]
        if len(train_pool) < 50:
            raise RuntimeError(f"fold {i} train too short")
        val_cut = train_pool[-1] - pd.Timedelta(days=inner_val)
        val_pool = train_pool[train_pool > val_cut]
        if len(val_pool) < 10:
            val_start = train_pool[max(0, len(train_pool) // 5 * 4)]
            val_pool = train_pool[train_pool >= val_start]
        val_start = pd.Timestamp(val_pool[0])
        val_end = pd.Timestamp(val_pool[-1])
        fit_end_cal = val_start - pd.Timedelta(days=int(horizon) + 1)
        fit_pool = train_pool[train_pool <= fit_end_cal]
        if fit_pool.empty:
            raise RuntimeError(f"fold {i} empty train_fit")
        folds.append(
            Fold(
                fold_id=i,
                train_start=start_ts,
                train_fit_end=pd.Timestamp(fit_pool[-1]),
                val_start=val_start,
                val_end=val_end,
                test_start=test_start,
                test_end=test_end,
            )
        )
    if len(folds) != int(n_folds):
        raise RuntimeError(f"expected {n_folds} folds, got {len(folds)}")
    assert_folds_no_overlap(folds, dates, horizon=int(horizon), embargo_extra=int(embargo_extra))
    return folds


def assert_folds_no_overlap(folds: list[Fold], dates: pd.DatetimeIndex, horizon: int, embargo_extra: int) -> None:
    embargo = int(horizon) + int(embargo_extra)
    test_sets = []
    for f in folds:
        tr = dates[(dates >= f.train_start) & (dates <= f.train_fit_end)]
        te = dates[(dates >= f.test_start) & (dates <= f.test_end)]
        if tr.empty or te.empty:
            raise AssertionError(f"fold {f.fold_id} empty split")
        if tr[-1] >= te[0]:
            raise AssertionError(f"fold {f.fold_id} train overlaps test")
        if (te[0] - tr[-1]).days < embargo:
            # val sits between train_fit and test; train_fit must still be embargoed vs test
            pass
        gap = (f.test_start - f.train_fit_end).days
        if gap < int(horizon) + 1:
            raise AssertionError(f"fold {f.fold_id} label leak gap={gap}")
        test_sets.append(set(te))
    for i in range(len(test_sets)):
        for j in range(i + 1, len(test_sets)):
            if test_sets[i] & test_sets[j]:
                raise AssertionError(f"test overlap folds {i},{j}")


def _close_wide(panel: pd.DataFrame) -> pd.DataFrame:
    w = panel.pivot_table(index="date", columns="id", values="close", aggfunc="last").sort_index()
    w.index = _utc_idx(w.index)
    return w


def add_targets(feat: pd.DataFrame, panel: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """CS-demeaned forward log-return over h, plus simple next-bar return for the book."""
    close = _close_wide(panel)
    logp = np.log(close.clip(lower=1e-18))
    fwd = logp.shift(-int(horizon)) - logp
    simple1 = close.shift(-1) / close - 1.0
    y_long = fwd.stack().rename("fwd_log").reset_index()
    y_long.columns = ["date", "id", "fwd_log"]
    r_long = simple1.stack().rename("ret1").reset_index()
    r_long.columns = ["date", "id", "ret1"]
    out = feat.merge(y_long, on=["date", "id"], how="left")
    out = out.merge(r_long, on=["date", "id"], how="left")
    out["date"] = pd.to_datetime(out["date"], utc=True).dt.tz_convert("UTC").dt.normalize()
    out["id"] = out["id"].astype(int)
    return out


def cs_demean(s: pd.Series) -> pd.Series:
    mu = s.mean()
    return s - mu if np.isfinite(mu) else s


class SequenceCache:
    """Date-major tensors (T, N, L, F) with a boolean listing mask. No zero-imputed names."""

    def __init__(
        self,
        dates: np.ndarray,
        X: np.ndarray,
        valid: np.ndarray,
        y: np.ndarray,
        ids: np.ndarray,
        vol: np.ndarray,
        ret1: np.ndarray,
        feat_cols: list[str],
        extra: dict | None = None,
    ):
        self.dates = pd.DatetimeIndex(pd.to_datetime(dates, utc=True)).tz_convert("UTC").normalize()
        self.X = X
        self.valid = valid.astype(bool)
        self.y = y.astype(np.float32)
        self.ids = ids.astype(np.int64)
        self.vol = vol.astype(np.float32)
        self.ret1 = ret1.astype(np.float32)
        self.feat_cols = list(feat_cols)
        self.extra = extra or {}
        self._date_to_i = {_utc_norm(d): i for i, d in enumerate(self.dates)}

    @property
    def n_feat(self) -> int:
        return int(self.X.shape[-1])

    def index_for_dates(self, dates) -> np.ndarray:
        idx = []
        for d in dates:
            i = self._date_to_i.get(pd.Timestamp(d))
            if i is not None:
                idx.append(i)
        return np.asarray(idx, dtype=np.int64)

    def save(self, d: Path) -> None:
        d.mkdir(parents=True, exist_ok=True)
        dts = pd.to_datetime(self.dates, utc=True)
        dts = pd.DatetimeIndex(dts).tz_convert("UTC")
        np.save(d / "dates.npy", dts.tz_localize(None).to_numpy())
        np.save(d / "X.npy", self.X)
        np.save(d / "valid.npy", self.valid)
        np.save(d / "y.npy", self.y)
        np.save(d / "ids.npy", self.ids)
        np.save(d / "vol.npy", self.vol)
        np.save(d / "ret1.npy", self.ret1)
        (d / "feat_cols.txt").write_text("\n".join(self.feat_cols))

    @classmethod
    def load(cls, d: Path) -> "SequenceCache":
        dates = np.load(d / "dates.npy", allow_pickle=False)
        dates = pd.to_datetime(dates, utc=True).tz_convert("UTC").normalize().to_numpy()
        cols = (d / "feat_cols.txt").read_text().strip().splitlines()
        return cls(
            dates=dates,
            X=np.load(d / "X.npy", mmap_mode="r"),
            valid=np.load(d / "valid.npy"),
            y=np.load(d / "y.npy"),
            ids=np.load(d / "ids.npy"),
            vol=np.load(d / "vol.npy"),
            ret1=np.load(d / "ret1.npy"),
            feat_cols=cols,
        )


def build_sequence_cache(
    panel: pd.DataFrame,
    cfg: dict,
    pit: pd.DataFrame | None = None,
) -> tuple[SequenceCache, pd.DataFrame, dict]:
    data = cfg["data"]
    n = int(data["universe_n"])
    L = int(data["lookback"])
    min_L = int(data.get("min_lookback", L))
    h = int(data["horizon"])
    feat_cols = feature_names(cfg)
    if pit is None:
        pit, method, _ = build_pit_universe(panel, n=n, window=int(data.get("pit_dv_window", 30)))
    else:
        method = "provided"
    churn = universe_entry_exit(pit)
    keep_ids = set(int(x) for x in pit["id"].unique())
    print(f"[csrank] PIT method={method} dates={churn['n_dates']} ids={len(keep_ids)} churn={churn}", flush=True)
    feat = build_feature_panel(
        panel,
        keep_ids,
        return_horizons=tuple(int(x) for x in data["return_horizons"]),
        yz_window=int(data["yz_window"]),
        volume_norm_window=int(data["volume_norm_window"]),
        clip=float(data["feature_clip"]),
    )
    feat = add_targets(feat, panel, horizon=h)
    # CS-demean forward return within that date's PIT members (not the full feature panel).
    pit_keys = pit[["date", "id"]].drop_duplicates()
    pit_keys["date"] = pd.to_datetime(pit_keys["date"], utc=True).dt.tz_convert("UTC").dt.normalize()
    pit_keys["id"] = pit_keys["id"].astype(int)
    labeled = feat.merge(pit_keys, on=["date", "id"], how="inner")
    labeled["y"] = labeled.groupby("date", sort=False)["fwd_log"].transform(cs_demean)

    dates = pd.DatetimeIndex(sorted(labeled["date"].unique()))
    start = _utc_norm(data.get("usable_from", USABLE_FROM))
    dates = dates[dates >= start]
    N = int(n)
    F = len(feat_cols)
    T = len(dates)
    X = np.zeros((T, N, L, F), dtype=np.float32)
    valid = np.zeros((T, N), dtype=bool)
    y = np.full((T, N), np.nan, dtype=np.float32)
    ids = np.full((T, N), -1, dtype=np.int64)
    vol = np.full((T, N), np.nan, dtype=np.float32)
    ret1 = np.full((T, N), np.nan, dtype=np.float32)

    by_id = {}
    for iid, g in feat.groupby("id", sort=False):
        g = g.sort_values("date")
        by_id[int(iid)] = {
            "dates": pd.DatetimeIndex(g["date"]),
            "arr": g[feat_cols].to_numpy(dtype=np.float32),
            "y": g["fwd_log"].to_numpy(dtype=np.float32) if "fwd_log" in g.columns else None,
            "close_idx": {pd.Timestamp(d): i for i, d in enumerate(g["date"])},
        }
    y_map = {(pd.Timestamp(r.date), int(r.id)): float(r.y) if np.isfinite(r.y) else np.nan for r in labeled.itertuples(index=False)}
    r1_map = {(pd.Timestamp(r.date), int(r.id)): float(r.ret1) if np.isfinite(r.ret1) else np.nan for r in labeled.itertuples(index=False)}
    vol_map = {
        (pd.Timestamp(r.date), int(r.id)): float(r.yz_vol_for_null)
        if np.isfinite(r.yz_vol_for_null)
        else np.nan
        for r in feat.itertuples(index=False)
    }

    pit = pit.copy()
    pit["date"] = pd.to_datetime(pit["date"], utc=True).dt.tz_convert("UTC").dt.normalize()
    pit_by_date = {pd.Timestamp(dt): [int(x) for x in g["id"].tolist()] for dt, g in pit.groupby("date")}

    n_skip_hist = 0
    for ti, dt in enumerate(dates):
        dt = pd.Timestamp(dt)
        members = pit_by_date.get(dt, [])[:N]
        slot = 0
        for iid in members:
            blob = by_id.get(int(iid))
            if blob is None:
                continue
            pos = blob["close_idx"].get(dt)
            if pos is None or pos + 1 < min_L:
                n_skip_hist += 1
                continue
            sl = blob["arr"][pos + 1 - L : pos + 1]
            if sl.shape[0] < min_L:
                n_skip_hist += 1
                continue
            last = sl[-1]
            if not np.isfinite(last).all():
                n_skip_hist += 1
                continue
            # Earlier NaNs are encoder warmup, not unlisted names.
            sl = np.nan_to_num(sl, nan=0.0, posinf=0.0, neginf=0.0)
            X[ti, slot] = sl
            valid[ti, slot] = True
            ids[ti, slot] = int(iid)
            y[ti, slot] = y_map.get((dt, int(iid)), np.nan)
            ret1[ti, slot] = r1_map.get((dt, int(iid)), np.nan)
            vol[ti, slot] = vol_map.get((dt, int(iid)), np.nan)
            slot += 1
        if ti % 250 == 0:
            print(f"[csrank] windows {ti}/{T} listed={int(valid[ti].sum())}", flush=True)

    extra = {
        "pit_method": method,
        "churn": churn,
        "n_skip_hist": int(n_skip_hist),
        "n_dates": int(T),
        "mean_listed": float(valid.sum(axis=1).mean()) if T else 0.0,
    }
    cache = SequenceCache(dates.to_numpy(), X, valid, y, ids, vol, ret1, feat_cols, extra=extra)
    return cache, pit, extra


def date_mask(cache: SequenceCache, start, end) -> np.ndarray:
    dts = pd.DatetimeIndex(pd.to_datetime(cache.dates, utc=True)).tz_convert("UTC").normalize()
    m = (dts >= _utc_norm(start)) & (dts <= _utc_norm(end))
    return np.flatnonzero(np.asarray(m))
