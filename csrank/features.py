"""Causal per-asset features. Every value at t uses OHLCV at dates <= t only."""

from __future__ import annotations

import numpy as np
import pandas as pd

from btcb.features import _yang_zhang


def _utc(s) -> pd.Series:
    return pd.to_datetime(s, utc=True).dt.tz_convert("UTC").dt.normalize()


def feature_columns(return_horizons, yz_window: int) -> list[str]:
    return [f"ret_{int(h)}" for h in return_horizons] + [
        f"yz_vol_{int(yz_window)}",
        "range_norm",
        "vol_norm",
    ]


def features_for_id(
    df: pd.DataFrame,
    return_horizons: tuple[int, ...] = (1, 5, 10, 21),
    yz_window: int = 20,
    volume_norm_window: int = 20,
    clip: float = 10.0,
) -> pd.DataFrame:
    """OHLCV -> specified feature family. Rolling windows include t, never t+1."""
    d = df.sort_values("date").copy()
    d["date"] = _utc(d["date"])
    d = d.drop_duplicates("date", keep="last").set_index("date")
    o, h, l, c = d["open"], d["high"], d["low"], d["close"]
    vol = d["dv"] if "dv" in d.columns else d["volume"] * c
    out = pd.DataFrame(index=d.index)
    logc = np.log(c.replace(0, np.nan).clip(lower=1e-18))
    for w in return_horizons:
        w = int(w)
        out[f"ret_{w}"] = logc - logc.shift(w)
    out[f"yz_vol_{int(yz_window)}"] = _yang_zhang(o, h, l, c, int(yz_window))
    out["range_norm"] = (h - l) / c.replace(0, np.nan)
    med = vol.rolling(int(volume_norm_window), min_periods=max(5, int(volume_norm_window) // 3)).median()
    out["vol_norm"] = vol / med.replace(0, np.nan)
    out = out.replace([np.inf, -np.inf], np.nan)
    out = out.clip(-float(clip), float(clip))
    out["id"] = int(df["id"].iloc[0])
    if "symbol" in df.columns:
        out["symbol"] = str(df["symbol"].iloc[0])
    out["close"] = c
    out["dv"] = vol
    out["mcap"] = d["mcap"] if "mcap" in d.columns else np.nan
    out["yz_vol_for_null"] = out[f"yz_vol_{int(yz_window)}"]
    return out.reset_index()


def build_feature_panel(
    panel: pd.DataFrame,
    keep_ids: set[int],
    return_horizons: tuple[int, ...] = (1, 5, 10, 21),
    yz_window: int = 20,
    volume_norm_window: int = 20,
    clip: float = 10.0,
) -> pd.DataFrame:
    sub = panel[panel["id"].isin(keep_ids)].copy()
    sub["date"] = _utc(sub["date"])
    parts = []
    ids = sorted(int(i) for i in sub["id"].unique())
    for i, iid in enumerate(ids, start=1):
        g = sub.loc[sub["id"] == iid]
        if len(g) < 10:
            continue
        parts.append(
            features_for_id(
                g,
                return_horizons=tuple(int(h) for h in return_horizons),
                yz_window=int(yz_window),
                volume_norm_window=int(volume_norm_window),
                clip=float(clip),
            )
        )
        if i % 50 == 0 or i == len(ids):
            print(f"[csrank] features {i}/{len(ids)} parts={len(parts)}", flush=True)
    if not parts:
        raise RuntimeError("no feature rows")
    feat = pd.concat(parts, ignore_index=True)
    feat["date"] = _utc(feat["date"])
    feat["id"] = feat["id"].astype(int)
    return feat


def last_row_uses_only_through_t(panel_t: pd.DataFrame, panel_full: pd.DataFrame, t, **kwargs) -> pd.DataFrame:
    """Helper for the lookahead test: features at t from a truncated panel."""
    cut = panel_full.loc[pd.to_datetime(panel_full["date"], utc=True).dt.normalize() <= pd.Timestamp(t, tz="UTC").normalize()]
    return features_for_id(cut, **kwargs)
