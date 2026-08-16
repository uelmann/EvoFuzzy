"""Vol-matched null for NFN-HTSK. Folds {5,15,21,24} × 15, house design unchanged.

Each replicate retrains the cured model cold on that fold with within-vol-quintile
shuffled labels — including a fresh FCM fit on the same (unshuffled) train
features, since the shuffle touches labels only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from btcb.model import FoldSpec
from btcb.phase4b import fold_tail_pack
from nfn.data import PackedPanel
from nfn.nulls import _fold_cell, assemble_null
from nfn_htsk.constants import N_BAG, NULL_TRAIN_SEED
from nfn_htsk.train import train_one_fold_htsk


def _mean_bag_spreads(frames: list[pd.DataFrame]) -> pd.DataFrame:
    acc = None
    for i, df in enumerate(frames):
        if df is None or df.empty:
            continue
        sl = df[["date", "id", "fold_id", "spread"]].copy()
        sl = sl.rename(columns={"spread": f"s{i}"})
        acc = sl if acc is None else acc.merge(sl, on=["date", "id", "fold_id"], how="outer")
    if acc is None:
        return pd.DataFrame(columns=["date", "id", "fold_id", "spread"])
    cols = [c for c in acc.columns if c.startswith("s") and c[1:].isdigit()]
    acc["spread"] = acc[cols].mean(axis=1)
    return acc[["date", "id", "fold_id", "spread"]]


def run_null_cell_htsk(
    pack: PackedPanel,
    fold: FoldSpec,
    shuffle_seed: int,
    labeled: pd.DataFrame,
    close,
    btc_id: int,
    n_bag: int = N_BAG,
) -> dict:
    frames, metas = [], []
    for bag in range(int(n_bag)):
        pred, meta, _ = train_one_fold_htsk(
            pack,
            fold,
            seed=int(NULL_TRAIN_SEED),
            bag=int(bag),
            prev_state=None,
            shuffle_labels=True,
            shuffle_seed=int(shuffle_seed) * 1009 + int(bag),
        )
        metas.append(meta)
        if pred is not None and not pred.empty and meta.get("status") == "ok":
            frames.append(pred)
    if not frames:
        return {
            "fold_id": int(fold.fold_id),
            "shuffle_seed": int(shuffle_seed),
            "tail_ic_top": None,
            "overlap": None,
            "monster": None,
            "status": "empty",
            "n_bags_ok": 0,
        }
    bagged = _mean_bag_spreads(frames)
    sm = fold_tail_pack(bagged, labeled, close, btc_id, "spread")
    ok = [m for m in metas if m.get("status") == "ok"]
    epochs = [m.get("selected_epoch") for m in ok]
    dead = [((m.get("firing_selected") or {}).get("dead_rule_fraction")) for m in ok]
    dead = [float(d) for d in dead if d is not None and np.isfinite(float(d))]
    return {
        "fold_id": int(fold.fold_id),
        "shuffle_seed": int(shuffle_seed),
        "tail_ic_top": sm.get("tail_ic_top"),
        "overlap": sm.get("overlap"),
        "monster": sm.get("monster"),
        "status": "ok",
        "n_bags_ok": int(len(frames)),
        "selected_epoch_mean": float(np.nanmean(np.asarray(epochs, dtype=float))) if epochs else None,
        "dead_rule_fraction_mean": float(np.mean(dead)) if dead else None,
        "windows": [m.get("selected_epoch_window") for m in ok],
    }


def cells_from_replicates(folds: list[FoldSpec], recs: list[dict], real: dict[int, dict]) -> dict:
    by_fold: dict[int, list[dict]] = {}
    for r in recs:
        by_fold.setdefault(int(r["fold_id"]), []).append(r)
    cells = {"tail_ic_top": [], "overlap": [], "monster": []}
    for fold in folds:
        rows = by_fold.get(int(fold.fold_id), [])
        cells["tail_ic_top"].append(_fold_cell(fold, [r.get("tail_ic_top") for r in rows], real, "tail_ic_top"))
        cells["overlap"].append(_fold_cell(fold, [r.get("overlap") for r in rows], real, "overlap"))
        cells["monster"].append(_fold_cell(fold, [r.get("monster") for r in rows], real, "monster"))
    out = assemble_null(
        cells,
        {"tail_ic_top": "real_tail_ic_top", "overlap": "real_overlap", "monster": "real_monster"},
    )
    out["name"] = "nfn_htsk_vol_matched_null"
    return out
