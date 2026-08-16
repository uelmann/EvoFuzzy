"""
BTC-BEATER Phase 7.e — NFN-HTSK: the four documented cures for fuzzy-network pathology.

BACKTEST / ANALYSIS ONLY. CPU only. Zero GPU. One shot. Nothing adopted.
Frozen products untouched. Master only.
Usage: modal run btcb_phase7e_pipeline.py
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import modal

APP_NAME = "quant-btcb-p7e-nfn-htsk"
VOL_Q = "quant-baseline"
quant_vol = modal.Volume.from_name(VOL_Q, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "numpy",
        "pandas==2.2.2",
        "pyarrow",
        "scipy",
        "lightgbm",
        "matplotlib",
        "httpx",
        "pyyaml",
        "scikit-learn",
    )
    .pip_install("torch==2.4.1", extra_index_url="https://download.pytorch.org/whl/cpu")
    .env({"PYTHONUNBUFFERED": "1", "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "4"})
    .add_local_python_source("baseline", "btcb", "nfn", "nfn_htsk")
    .add_local_file(
        "reports/btcb_phase7e_nfn_htsk_addendum.md",
        remote_path="/root/btcb_phase7e_nfn_htsk_addendum.md",
    )
    .add_local_file("reports/numbers_ledger.md", remote_path="/root/numbers_ledger.md")
    .add_local_file("config.yaml", remote_path="/root/config.yaml")
)

app = modal.App(APP_NAME, image=image)
CMC_PANEL = Path("/data/quant/btcb/full/panel.parquet")
V0_WORK = Path("/data/quant/btcb/phase7")
V1_WORK = Path("/data/quant/btcb/phase7c")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _jsonable(x, drop=None):
    import numpy as np
    import pandas as pd

    drop = drop or {
        "daily_ret",
        "equity",
        "id_to_sym",
        "btc_ret",
        "exponents",
        "membership",
        "train_curve",
        "holdout_curve",
        "film",
        "aucs",
    }
    if isinstance(x, dict):
        return {str(k): _jsonable(v, drop) for k, v in x.items() if k not in drop}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v, drop) for v in x]
    if isinstance(x, pd.Timestamp):
        return str(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        v = float(x)
        return v if np.isfinite(v) else None
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, (pd.Series, pd.DataFrame)):
        return None
    if isinstance(x, float):
        return x if np.isfinite(x) else None
    return x


def _as_utc(ts):
    import pandas as pd

    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        return t.tz_localize("UTC").normalize()
    return t.tz_convert("UTC").normalize()


def _load_close_long(raw_dir: Path, symbols: list[str]):
    import pandas as pd

    parts = []
    for sym in symbols:
        pq = raw_dir / f"{sym}.parquet"
        if not pq.exists():
            continue
        df = pd.read_parquet(pq)
        if df is None or df.empty or "close" not in df.columns:
            continue
        if "symbol" not in df.columns:
            df["symbol"] = sym
        parts.append(df[["date", "close", "symbol"]])
    if not parts:
        return pd.DataFrame(columns=["date", "close", "symbol"])
    return pd.concat(parts, ignore_index=True)


def _cmc_close_wide(panel):
    import pandas as pd

    df = panel.copy()
    df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_convert("UTC").dt.normalize()
    df["id"] = df["id"].astype(int)
    wide = df.pivot_table(index="date", columns="id", values="close", aggfunc="last").sort_index()
    wide.index = pd.DatetimeIndex(pd.to_datetime(wide.index, utc=True)).tz_convert("UTC").normalize()
    return wide


def _hybrid_close(cmc_wide, spot_wide):
    import pandas as pd

    idx = cmc_wide.index.union(spot_wide.index).sort_values()
    cmc = cmc_wide.reindex(idx)
    spot = spot_wide.reindex(idx)
    cols = sorted(set(int(c) for c in cmc.columns) | set(int(c) for c in spot.columns))
    out = {}
    for c in cols:
        s = spot[c] if c in spot.columns else None
        m = cmc[c] if c in cmc.columns else None
        if s is not None and m is not None:
            out[c] = s.astype(float).combine_first(m.astype(float))
        elif s is not None:
            out[c] = s.astype(float)
        else:
            out[c] = m.astype(float)
    wide = pd.DataFrame(out).sort_index()
    wide.index = pd.DatetimeIndex(pd.to_datetime(wide.index, utc=True)).tz_convert("UTC").normalize()
    return wide


def _fold_to_dict(f) -> dict:
    return {
        "fold_id": int(f.fold_id),
        "train_start": str(f.train_start),
        "train_end": str(f.train_end),
        "purge_end": str(f.purge_end),
        "embargo_end": str(f.embargo_end),
        "val_start": str(f.val_start),
        "val_end": str(f.val_end),
        "horizon": int(f.horizon),
    }


def _fold_from_dict(d):
    from btcb.model import FoldSpec

    return FoldSpec(
        fold_id=int(d["fold_id"]),
        train_start=_as_utc(d["train_start"]),
        train_end=_as_utc(d["train_end"]),
        purge_end=_as_utc(d["purge_end"]),
        embargo_end=_as_utc(d["embargo_end"]),
        val_start=_as_utc(d["val_start"]),
        val_end=_as_utc(d["val_end"]),
        horizon=int(d["horizon"]),
    )


def _mean_spread(frames: list, col: str = "spread"):
    import pandas as pd

    acc = None
    for i, df in enumerate(frames):
        sl = df[["date", "id", col]].copy()
        sl = sl.rename(columns={col: f"s{i}"})
        acc = sl if acc is None else acc.merge(sl, on=["date", "id"], how="outer")
    if acc is None:
        return pd.DataFrame(columns=["date", "id", "spread"])
    cols = [c for c in acc.columns if c.startswith("s") and c[1:].isdigit()]
    acc["spread"] = acc[cols].mean(axis=1)
    return acc[["date", "id", "spread"]]


@app.function(
    timeout=60 * 60 * 4,
    retries=0,
    volumes={"/data/quant": quant_vol},
    cpu=2,
    memory=8192,
    max_containers=40,
)
def p7e_null_job(payload: dict) -> dict:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import json

    import pandas as pd

    from nfn.data import load_pack
    from nfn_htsk.nulls import run_null_cell_htsk

    cache = Path(payload.get("null_cache_dir") or "/data/quant/btcb/phase7e/null")
    cache.mkdir(parents=True, exist_ok=True)
    outp = cache / f"fold{payload['fold']['fold_id']}_seed{payload['shuffle_seed']}.json"
    if outp.exists():
        try:
            rec = json.loads(outp.read_text())
            if rec.get("status") == "ok" and rec.get("cache_ver") == payload.get("cache_ver"):
                print(
                    f"[HB] null CACHE HIT fold={payload['fold']['fold_id']} "
                    f"shuffle={payload['shuffle_seed']}",
                    flush=True,
                )
                return rec
        except Exception:
            pass
    pack = load_pack(payload["pack_path"])
    fold = _fold_from_dict(payload["fold"])
    labeled = pd.read_parquet(payload["labeled_path"])
    close = pd.read_parquet(payload["close_path"])
    close.index = pd.DatetimeIndex(pd.to_datetime(close.index, utc=True)).tz_convert("UTC").normalize()
    close.columns = [int(c) for c in close.columns]
    print(f"[HB] null-p7e fold={fold.fold_id} shuffle={payload['shuffle_seed']}", flush=True)
    rec = run_null_cell_htsk(pack, fold, int(payload["shuffle_seed"]), labeled, close, int(payload["btc_id"]))
    rec["cache_ver"] = payload.get("cache_ver")
    outp.write_text(json.dumps(_jsonable(rec), default=str))
    try:
        quant_vol.commit()
    except Exception:
        pass
    return _jsonable(rec)


@app.function(
    timeout=60 * 60 * 12,
    retries=0,
    volumes={"/data/quant": quant_vol},
    cpu=4,
    memory=16384,
    max_containers=16,
)
def p7e_chain_job(payload: dict) -> dict:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch

    torch.set_num_threads(4)
    from nfn.data import load_pack
    from nfn_htsk.train import train_chain_htsk

    pack = load_pack(payload["pack_path"])
    folds = [_fold_from_dict(d) for d in payload["folds"]]
    seed = int(payload["seed"])
    bag = int(payload["bag"])
    cache_dir = Path(payload["cache_dir"])
    print(f"[HB] chain seed={seed} bag={bag} n_folds={len(folds)}", flush=True)
    pred, metas = train_chain_htsk(
        pack,
        folds,
        seed=seed,
        bag=bag,
        device="cpu",
        cache_dir=cache_dir,
        cache_ver=payload.get("cache_ver") or "p7ev2",
        commit_fn=quant_vol.commit,
    )
    n_ok = sum(1 for m in metas if m.get("status") == "ok")
    print(f"[HB] chain seed={seed} bag={bag} folds_ok={n_ok}/{len(metas)} rows={len(pred)}", flush=True)
    return {
        "seed": seed,
        "bag": bag,
        "n_ok": n_ok,
        "n_rows": int(len(pred)),
        "metas": [_jsonable(m) for m in metas],
    }


@app.function(
    timeout=60 * 60 * 20,
    retries=0,
    volumes={"/data/quant": quant_vol},
    cpu=8,
    memory=32768,
)
def run_btcb_p7e() -> dict:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import numpy as np
    import pandas as pd
    import torch

    torch.set_num_threads(8)

    from baseline.seedutil import seed_everything
    from btcb.academic_factor import pit_members
    from btcb.binance_replay import build_id_symbol_map, close_wide_from_panel
    from btcb.constants import (
        ALT_BPS,
        CMC_PANEL_SHA256,
        DEATH_CONVENTION,
        NULL_SHUFFLE_SEEDS,
        PHASE2C_PRED_N_FILES,
        PHASE2C_PRED_SHA256,
        PHASE3C_REF_END,
        PHASE3C_REF_H,
        PHASE3C_REF_START,
        STAGE_S_COLS,
    )
    from btcb.features import btc_id_from_panel
    from btcb.gates import assert_no_context, pick_folds_by_id
    from btcb.hygiene import clean_panel
    from btcb.labels import add_twin_quintile_labels
    from btcb.model import make_expanding_folds
    from btcb.oracle_ladder import ffill_members, formation_dates, run_periodic_long
    from btcb.phase4b import real_fold_metrics, vol_col_name
    from btcb.phase4v2 import (
        collapse_fold_preds,
        per_date_tail_metrics,
        preds_to_score_at,
        restrict_eval_frame,
    )
    from btcb.spread_ls import hash_pred_dir, load_twin_from_cache
    from nfn.constants import (
        FIREWALL,
        FIREWALL_PHASE7,
        HORIZON,
        NULL_FOLD_IDS,
        NULL_MAP_CONCURRENCY,
        NULL_REPLICATES,
        SEEDS,
    )
    from nfn.data import pack_labeled, save_pack
    from nfn.interpret import membership_movement, top_rules
    from nfn.report import plot_film_ribbon, plot_membership
    from nfn.report_v1 import aggregate_seed_fold
    from nfn_htsk.constants import (
        BEST_EPOCH_DEFINITION,
        CACHE_VER,
        CURES,
        DEAD_RULE_DEFINITION,
        FCM_TRAIN_ONLY_ASSERT,
        N_BAG,
        N_PARAMS_EXPECTED,
        PHASE7E_CRITERION,
        PHASE7E_NULL_REGISTRATION,
        WORK_DIR,
        assert_only_four_cures,
    )
    from nfn_htsk.diag import pathology_row, v0_firing_stats_at_init, v0_firing_stats_from_meta
    from nfn_htsk.firewall import assert_firewall_p7e
    from nfn_htsk.model import build_nfn_htsk, htsk_init_record
    from nfn_htsk.nulls import cells_from_replicates
    from nfn_htsk.report import (
        plot_epoch_hist_p7e,
        plot_firing_hist,
        plot_tail_ic_null_p7e,
        update_ledger_p7e,
        write_phase7e,
    )
    from nfn_htsk.verdict import mechanical_verdict_p7e

    t0 = time.time()
    seed_everything(int(SEEDS[0]))
    fw = assert_firewall_p7e()
    arch = assert_only_four_cures()
    addendum = Path("/root/btcb_phase7e_nfn_htsk_addendum.md").read_text()
    for txt in (
        FIREWALL,
        FIREWALL_PHASE7,
        PHASE7E_CRITERION,
        PHASE7E_NULL_REGISTRATION,
        BEST_EPOCH_DEFINITION,
        DEAD_RULE_DEFINITION,
        FCM_TRAIN_ONLY_ASSERT,
        DEATH_CONVENTION,
    ):
        if txt not in addendum:
            raise RuntimeError(f"phase7e addendum missing freeze text: {txt[:80]}")
    print("[HB] PHASE 7.e NFN-HTSK ANALYSIS ONLY; zero GPU; four cures only; nothing adopted", flush=True)
    print(f"[HB] {PHASE7E_CRITERION}", flush=True)
    print(f"[HB] config-equality assert {arch}", flush=True)

    if not CMC_PANEL.exists():
        raise RuntimeError(f"missing panel {CMC_PANEL}")
    cmc_panel_sha0 = _file_sha256(CMC_PANEL)
    print(f"[HB] CMC READ-ONLY snapshot panel_sha256={cmc_panel_sha0}", flush=True)
    if cmc_panel_sha0 != CMC_PANEL_SHA256:
        raise RuntimeError(f"CMC panel hash mismatch {cmc_panel_sha0}")

    end = pd.Timestamp(PHASE3C_REF_END, tz="UTC")
    start = pd.Timestamp(PHASE3C_REF_START, tz="UTC")
    panel = pd.read_parquet(CMC_PANEL)
    panel["date"] = pd.to_datetime(panel["date"], utc=True).dt.tz_convert("UTC").dt.normalize()
    panel["id"] = panel["id"].astype(int)
    panel = panel[panel["date"] <= end].copy()
    btc_id = btc_id_from_panel(panel)
    print(f"[HB] btc_id={btc_id} rows={len(panel)}", flush=True)

    def _load_pit(name: str):
        for p in (Path(f"/data/quant/btcb/universe/{name}"), Path(f"/data/quant/universe/{name}")):
            if p.exists():
                pit = pd.read_parquet(p)
                pit["date"] = pd.to_datetime(pit["date"], utc=True).dt.tz_convert("UTC").dt.normalize()
                pit["id"] = pit["id"].astype(int)
                pit = pit[pit["date"] <= end].copy()
                print(f"[HB] pit from {p} rows={len(pit)}", flush=True)
                return pit
        return None

    pit100 = _load_pit("btcb_top100_floor.parquet")
    pit50 = _load_pit("btcb_top50_floor.parquet")
    if pit100 is None:
        raise RuntimeError("missing floored PIT top-100")
    if pit50 is None:
        raise RuntimeError("missing floored PIT top-50")

    print("[HB] re-applying frozen 2.b cleaner (no CMC writes)...", flush=True)
    cleaned, _ = clean_panel(panel, btc_id=btc_id)
    cleaned = cleaned[cleaned["date"] <= end].copy()

    pred_dir_2c = Path("/data/quant/btcb/phase2c/preds")
    pred_hash = hash_pred_dir(pred_dir_2c)
    print(f"[HB] 2.c cache sha256={pred_hash['sha256']} n={pred_hash['n_files']}", flush=True)
    if pred_hash["sha256"] != PHASE2C_PRED_SHA256 or int(pred_hash["n_files"]) != int(PHASE2C_PRED_N_FILES):
        raise RuntimeError(f"2.c cache mutated {pred_hash['sha256']}")
    twin = load_twin_from_cache(pred_dir_2c, int(PHASE3C_REF_H))
    twin = twin[twin["date"] <= end].copy()

    feat_path = Path("/data/quant/btcb/phase2b/feat_s.parquet")
    if not feat_path.exists():
        raise RuntimeError("missing feat_s")
    feat = pd.read_parquet(feat_path)
    feat["date"] = pd.to_datetime(feat["date"], utc=True).dt.tz_convert("UTC").dt.normalize()
    feat["id"] = feat["id"].astype(int)
    from btcb.constants import CTX_COLS

    leaked = [c for c in CTX_COLS if c in feat.columns]
    if leaked:
        raise RuntimeError(f"context leaked into feat_s: {leaked}")
    assert_no_context(list(STAGE_S_COLS))

    print("[HB] labels h=14 twin quintiles...", flush=True)
    labeled = add_twin_quintile_labels(feat, cleaned, btc_id, horizons=(HORIZON,))
    labeled = labeled[labeled["id"] != int(btc_id)].copy()
    labeled["date"] = pd.to_datetime(labeled["date"], utc=True).dt.tz_convert("UTC").dt.normalize()
    labeled["id"] = labeled["id"].astype(int)
    volc = vol_col_name(labeled)
    print(f"[HB] labeled rows={len(labeled)} dates={labeled['date'].nunique()} vol_col={volc}", flush=True)

    print("[HB] regime vector m_t...", flush=True)
    from nfn.regime import regime_frame

    regime = regime_frame(cleaned, pit50, pit100, btc_id)

    print("[HB] canonical hybrid close...", flush=True)
    spot_dir = Path("/data/quant/raw/spot_klines")
    spot_syms = sorted(p.stem.upper() for p in spot_dir.glob("*.parquet")) if spot_dir.exists() else []
    all_ids = sorted(set(int(i) for i in pit100["id"].unique()) | {int(btc_id)})
    id_to_spot = build_id_symbol_map(all_ids, cleaned, set(spot_syms), set(spot_syms))
    id_to_spot[int(btc_id)] = "BTCUSDT" if "BTCUSDT" in set(spot_syms) else id_to_spot.get(int(btc_id))
    spot_needed = sorted({s for s in id_to_spot.values() if s})
    spot_long = _load_close_long(spot_dir, spot_needed)
    spot_wide = close_wide_from_panel(spot_long.rename(columns={"close": "close"}), id_to_spot)
    cmc_wide = _cmc_close_wide(cleaned)
    close = _hybrid_close(cmc_wide, spot_wide)
    close = close[close.index <= end].sort_index()
    if int(btc_id) not in close.columns:
        raise RuntimeError("BTC missing from hybrid close")
    print(f"[HB] close {close.shape} {close.index.min().date()}→{close.index.max().date()}", flush=True)

    pack = pack_labeled(labeled, regime)
    work = Path(WORK_DIR)
    work.mkdir(parents=True, exist_ok=True)
    pack_path = work / "pack.npz"
    labeled_path = work / "labeled.parquet"
    close_path = work / "close.parquet"
    save_pack(pack, pack_path)
    labeled.to_parquet(labeled_path, index=False)
    close.to_parquet(close_path)
    quant_vol.commit()

    folds_all = make_expanding_folds(pd.DatetimeIndex(labeled["date"].unique()), horizon=HORIZON)
    print(f"[HB] n_folds={len(folds_all)} bags={N_BAG} seeds={list(SEEDS)}", flush=True)
    n_params = int(build_nfn_htsk(42).n_params())
    if int(n_params) != int(N_PARAMS_EXPECTED):
        raise RuntimeError(f"n_params {n_params} != {N_PARAMS_EXPECTED}")
    print(f"[HB] n_params={n_params} htsk={htsk_init_record()} gpu=false", flush=True)

    cache_dir = work / "preds"
    fold_dicts = [_fold_to_dict(f) for f in folds_all]
    chain_payloads = []
    for seed in SEEDS:
        for bag in range(int(N_BAG)):
            chain_payloads.append(
                {
                    "pack_path": str(pack_path),
                    "folds": fold_dicts,
                    "seed": int(seed),
                    "bag": int(bag),
                    "cache_dir": str(cache_dir),
                    "cache_ver": CACHE_VER,
                }
            )
    print(f"[HB] map {len(chain_payloads)} walk-forward chains", flush=True)
    chain_recs = list(p7e_chain_job.map(chain_payloads, order_outputs=True))
    try:
        quant_vol.reload()
    except Exception:
        pass

    hygiene = []
    bag_frames: dict[tuple[int, int], pd.DataFrame] = {}
    for rec in chain_recs:
        seed, bag = int(rec["seed"]), int(rec["bag"])
        for m in rec.get("metas") or []:
            hygiene.append(m)
        parts = []
        for fold in folds_all:
            pq = cache_dir / f"preds_seed{seed}_bag{bag}_fold{fold.fold_id}.parquet"
            if pq.exists():
                parts.append(pd.read_parquet(pq))
        if parts:
            bag_frames[(seed, bag)] = pd.concat(parts, ignore_index=True)

    last_fold_id = int(folds_all[-1].fold_id)
    last_js = cache_dir / f"meta_seed42_bag0_fold{last_fold_id}.json"
    last_meta_42_0 = json.loads(last_js.read_text()) if last_js.exists() else None

    seed_raw, seed_collapsed = {}, {}
    for seed in SEEDS:
        frames = [bag_frames[(int(seed), b)] for b in range(int(N_BAG)) if (int(seed), b) in bag_frames]
        frames = [f for f in frames if f is not None and not f.empty]
        raw = _mean_spread(frames) if frames else pd.DataFrame(columns=["date", "id", "spread"])
        if not raw.empty:
            b0 = bag_frames.get((int(seed), 0))
            if b0 is not None and not b0.empty and "fold_id" in b0.columns:
                raw = raw.merge(
                    b0[["date", "id", "fold_id"]].drop_duplicates(["date", "id"]),
                    on=["date", "id"],
                    how="left",
                )
        seed_raw[int(seed)] = raw
        seed_collapsed[int(seed)] = (
            collapse_fold_preds(raw, "spread") if raw is not None and not raw.empty else pd.DataFrame()
        )
        print(f"[HB] seed={seed} bagged rows={len(raw)}", flush=True)

    frozen = collapse_fold_preds(twin.rename(columns={"spread": "p"}), "p").rename(columns={"p": "spread"})
    ensemble = _mean_spread(
        [seed_collapsed[s] for s in SEEDS if s in seed_collapsed and not seed_collapsed[s].empty]
    )

    def _eval(df, col, name):
        if df is None or df.empty:
            return {"label": name, "tail_ic_top": float("nan"), "overlap": float("nan"), "rankic": float("nan")}
        ev = restrict_eval_frame(df, labeled, close, btc_id, col)
        met = per_date_tail_metrics(ev, col)
        met["label"] = name
        print(
            f"[HB] {name} tailIC_top={met.get('tail_ic_top')} overlap={met.get('overlap')} "
            f"rankic={met.get('rankic')} n={met.get('n_dates')}",
            flush=True,
        )
        return met

    # ---- prior-phase arms, read off the volume (no retraining) ----------------
    def _prior_ensemble(work_dir: Path, seeds, n_bag: int | None) -> pd.DataFrame:
        pdir = work_dir / "preds"
        if not pdir.exists():
            return pd.DataFrame()
        per_seed = []
        for s in seeds:
            if n_bag is None:
                files = sorted(pdir.glob(f"preds_seed{int(s)}_fold*.parquet"))
            else:
                files = sorted(pdir.glob(f"preds_seed{int(s)}_bag*_fold*.parquet"))
            frames = []
            for f in files:
                try:
                    frames.append(pd.read_parquet(f))
                except Exception:
                    continue
            if not frames:
                continue
            raw = pd.concat(frames, ignore_index=True)
            if n_bag is not None:
                raw = raw.groupby(["date", "id"], as_index=False)["spread"].mean()
            col = collapse_fold_preds(raw, "spread") if not raw.empty else pd.DataFrame()
            if col is not None and not col.empty:
                per_seed.append(col)
        return _mean_spread(per_seed) if per_seed else pd.DataFrame()

    v0_ens = _prior_ensemble(V0_WORK, SEEDS, None)
    v1_ens = _prior_ensemble(V1_WORK, SEEDS, int(N_BAG))
    print(f"[HB] prior arms: v0 rows={len(v0_ens)} v1 rows={len(v1_ens)}", flush=True)

    grid = {
        "frozen_spread": _eval(frozen, "spread", "frozen_spread"),
        "nfn_ensemble": _eval(ensemble, "spread", "nfn_htsk_ensemble"),
    }
    if v0_ens is not None and not v0_ens.empty:
        grid["nfn_v0_ensemble"] = _eval(v0_ens, "spread", "nfn_v0_ensemble")
    if v1_ens is not None and not v1_ens.empty:
        grid["nfn_v1_ensemble"] = _eval(v1_ens, "spread", "nfn_v1_ensemble")
    seed_metrics = {int(s): _eval(df, "spread", f"nfn_htsk_seed_{s}") for s, df in seed_collapsed.items()}

    # ---- per-cycle tail-IC ---------------------------------------------------
    CYCLES = [
        ("2019-10-19", "2020-12-31", "2019-20"),
        ("2021-01-01", "2021-12-31", "2021"),
        ("2022-01-01", "2022-12-31", "2022"),
        ("2023-01-01", "2023-12-31", "2023"),
        ("2024-01-01", "2024-12-31", "2024"),
        ("2025-01-01", "2026-08-13", "2025-26"),
    ]
    cycle_labels = [c[2] for c in CYCLES]
    cycles = {}
    for name, df in (
        ("frozen spread", frozen),
        ("NFN-HTSK ensemble", ensemble),
    ):
        vals = []
        for lo, hi, _lab in CYCLES:
            if df is None or df.empty:
                vals.append(float("nan"))
                continue
            d = df.copy()
            d["date"] = pd.to_datetime(d["date"], utc=True)
            sub = d[(d["date"] >= pd.Timestamp(lo, tz="UTC")) & (d["date"] <= pd.Timestamp(hi, tz="UTC"))]
            if sub.empty:
                vals.append(float("nan"))
                continue
            met = per_date_tail_metrics(restrict_eval_frame(sub, labeled, close, btc_id, "spread"), "spread")
            vals.append(met.get("tail_ic_top", float("nan")))
        cycles[name] = vals
    print(f"[HB] per-cycle done {cycle_labels}", flush=True)

    # ---- vol-matched null ----------------------------------------------------
    null_folds = pick_folds_by_id(folds_all, NULL_FOLD_IDS)
    real = {}
    raw42 = seed_raw.get(42)
    if raw42 is not None and not raw42.empty:
        real = real_fold_metrics(raw42, null_folds, labeled, close, btc_id, "spread")
    print(f"[HB] real fold metrics { {k: (v or {}).get('tail_ic_top') for k, v in real.items()} }", flush=True)

    use_seeds = list(NULL_SHUFFLE_SEEDS)[: int(NULL_REPLICATES)]
    payloads = []
    for fold in null_folds:
        for ss in use_seeds:
            payloads.append(
                {
                    "pack_path": str(pack_path),
                    "labeled_path": str(labeled_path),
                    "close_path": str(close_path),
                    "btc_id": int(btc_id),
                    "fold": _fold_to_dict(fold),
                    "shuffle_seed": int(ss),
                    "null_cache_dir": str(work / "null"),
                    "cache_ver": CACHE_VER,
                }
            )
    print(f"[HB] vol-matched null map n={len(payloads)} concurrency={NULL_MAP_CONCURRENCY}", flush=True)
    recs = list(p7e_null_job.map(payloads, order_outputs=True))
    null = cells_from_replicates(null_folds, recs, real)
    print(
        f"[HB] null passed={null.get('passed')} verdict={(null.get('tail_ic_top') or {}).get('verdict')}",
        flush=True,
    )

    # ---- pathology measurement ----------------------------------------------
    print("[HB] pathology: reconstructing Phase 7 v0 firing from the v0 fold metas...", flush=True)
    v0_meta_dir = V0_WORK / "preds"
    v0_rows_sel, v0_rows_e0 = [], []
    v0_epochs = []
    diag_folds = [f for f in folds_all if int(f.fold_id) % 4 == 3]  # 7 evenly spaced folds
    from nfn.craft_math import split_inner_holdout
    from nfn.data import date_index_window

    for f in diag_folds:
        tr_ids = date_index_window(pack, f.train_start, f.train_end)
        if len(tr_ids) < 20:
            continue
        _inner_tr, inner_ho = split_inner_holdout(tr_ids, horizon=int(f.horizon))
        for s in SEEDS:
            mp = v0_meta_dir / f"meta_seed{int(s)}_fold{int(f.fold_id)}.json"
            if not mp.exists():
                continue
            try:
                m0 = json.loads(mp.read_text())
            except Exception:
                continue
            if m0.get("best_epoch") is not None:
                v0_epochs.append(float(m0["best_epoch"]))
            v0_rows_sel.append(
                v0_firing_stats_from_meta(pack, inner_ho, m0, tag=f"v0_sel_f{f.fold_id}_s{s}")
            )
        v0_rows_e0.append(v0_firing_stats_at_init(pack, inner_ho, int(SEEDS[0]), tag=f"v0_e0_f{f.fold_id}"))
    # v0 best_epoch over ALL folds/seeds from the v0 metas (not just the diag subset)
    v0_epochs_all = []
    for mp in sorted(v0_meta_dir.glob("meta_seed*_fold*.json")):
        try:
            m0 = json.loads(mp.read_text())
        except Exception:
            continue
        if m0.get("status") == "ok" and m0.get("best_epoch") is not None:
            v0_epochs_all.append(float(m0["best_epoch"]))
    if v0_epochs_all:
        v0_epochs = v0_epochs_all

    v2_rows_sel = [h.get("firing_selected") for h in hygiene if (h.get("firing_selected") or {}).get("status") == "ok"]
    v2_rows_e0 = [h.get("firing_epoch0") for h in hygiene if (h.get("firing_epoch0") or {}).get("status") == "ok"]
    firing_rows = {
        "v0_epoch0": pathology_row("Phase 7 v0 @ epoch 0", v0_rows_e0),
        "v2_epoch0": pathology_row("Phase 7.e v2 @ epoch 0", v2_rows_e0),
        "v0_selected": pathology_row("Phase 7 v0 @ selected epoch", v0_rows_sel),
        "v2_selected": pathology_row("Phase 7.e v2 @ selected epoch", v2_rows_sel),
    }
    for k, v in firing_rows.items():
        print(f"[HB] pathology {k}: {v}", flush=True)

    hygiene_sf = aggregate_seed_fold(hygiene)
    verdict = mechanical_verdict_p7e(grid, null, seed_metrics, hygiene)

    # ---- v1 (Phase 7.c) column, only if 7.c actually completed ---------------
    v1_json = Path("/data/quant/reports/btcb_phase7c_nfn_v1.json")
    v1_blob = None
    if v1_json.exists():
        try:
            v1_blob = json.loads(v1_json.read_text())
        except Exception:
            v1_blob = None
    v1_epochs = []
    v1_disp = None
    if v1_blob:
        for h in v1_blob.get("hygiene") or []:
            ep = h.get("selected_epoch", h.get("best_epoch"))
            if ep is not None:
                try:
                    v1_epochs.append(float(ep))
                except (TypeError, ValueError):
                    pass
        v1_disp = (v1_blob.get("verdict") or {}).get("seed_dispersion_tail_ic")

    v2_epochs = [
        float(h.get("selected_epoch"))
        for h in hygiene
        if h.get("status") == "ok" and h.get("selected_epoch") is not None
    ]

    def _le2(xs):
        xs = [x for x in xs if x is not None and np.isfinite(float(x))]
        return float(np.mean([1.0 if float(x) <= 2.0 else 0.0 for x in xs])) if xs else float("nan")

    pathology = {
        "v0_mean_best_epoch": float(np.mean(v0_epochs)) if v0_epochs else float("nan"),
        "v1_mean_best_epoch": float(np.mean(v1_epochs)) if v1_epochs else float("nan"),
        "v2_mean_best_epoch": verdict.get("mean_best_epoch"),
        "v0_epoch_le2_frac": _le2(v0_epochs),
        "v1_epoch_le2_frac": _le2(v1_epochs),
        "v2_epoch_le2_frac": _le2(v2_epochs),
        "v0_dead_rule_fraction": firing_rows["v0_selected"].get("dead_rule_fraction"),
        "v1_dead_rule_fraction": float("nan"),  # 7.c predates the firing diagnostic
        "v2_dead_rule_fraction": verdict.get("dead_rule_fraction"),
        "v0_entropy": firing_rows["v0_selected"].get("entropy_norm"),
        "v1_entropy": float("nan"),
        "v2_entropy": firing_rows["v2_selected"].get("entropy_norm"),
        "v0_dispersion": 0.023081138810684305,
        "v1_dispersion": v1_disp if v1_disp is not None else float("nan"),
        "v2_dispersion": verdict.get("seed_dispersion_tail_ic"),
        "v1_available": bool(v1_blob),
        "v1_note": (
            "Phase 7.c report present on the volume"
            if v1_blob
            else "Phase 7.c had not completed — superseded by this phase; firing diagnostics did not "
            "exist in 7.c, so its dead-rule/entropy cells are structurally unavailable"
        ),
    }

    # ---- FCM summary ---------------------------------------------------------
    fcm_recs = [h.get("fcm") for h in hygiene if h.get("fcm")]
    guards = [(r or {}).get("train_only") or {} for r in fcm_recs]
    fcm_summary = {
        "n_folds": int(len(fcm_recs)),
        "all_passed": bool(fcm_recs) and all(bool(g.get("passed")) for g in guards),
        "all_before_val": bool(fcm_recs) and all(
            str(g.get("max_date", "")) < str(g.get("val_start", "")) for g in guards if g
        ),
        "mean_fit_rows": float(np.mean([r.get("n_fit_rows", np.nan) for r in fcm_recs])) if fcm_recs else float("nan"),
        "mean_iter": float(np.mean([r.get("n_iter", np.nan) for r in fcm_recs])) if fcm_recs else float("nan"),
        "converged_frac": float(np.mean([1.0 if r.get("converged") else 0.0 for r in fcm_recs])) if fcm_recs else float("nan"),
        "mean_fpc": float(np.mean([r.get("fpc", np.nan) for r in fcm_recs])) if fcm_recs else float("nan"),
        "mean_empty_clusters": float(np.mean([r.get("empty_clusters", np.nan) for r in fcm_recs])) if fcm_recs else float("nan"),
        "k": int((fcm_recs[0] or {}).get("k", 24)) if fcm_recs else 24,
        "last_occupancy": ((last_meta_42_0 or {}).get("fcm") or {}).get("occupancy") or [],
    }
    shifts = [
        (h.get("fcm_anchor_shift") or {}).get("mean_abs")
        for h in hygiene
        if h.get("fcm_anchor_shift")
    ]
    shifts = [float(x) for x in shifts if x is not None and np.isfinite(float(x))]
    fcm_summary["mean_anchor_shift"] = float(np.mean(shifts)) if shifts else float("nan")
    fcm_summary["n_reanchored_folds"] = int(len(shifts))
    print(f"[HB] FCM summary {fcm_summary}", flush=True)
    if fcm_recs and not fcm_summary["all_passed"]:
        raise RuntimeError("FCM train-only guard did not pass on every fold")

    # ---- crude books ---------------------------------------------------------
    dates = list(close.index)
    members = ffill_members(pit_members(pit100, btc_id), dates)
    oos = [d for d in dates if d >= start]
    pairs14 = formation_dates(oos, int(HORIZON))
    books = {}
    for name, df in (("frozen_spread", frozen), ("nfn_htsk_ensemble", ensemble)):
        if df is None or df.empty:
            continue
        scores = preds_to_score_at(df, "spread", [t for t, _, _ in pairs14])
        packed = run_periodic_long(close, members, btc_id, scores, pairs14, cost_bps=float(ALT_BPS), label=name)
        books[name] = packed
        print(f"[HB] book {name} total={packed.get('total')} sharpe={packed.get('sharpe')}", flush=True)

    # ---- interpretability ----------------------------------------------------
    e = np.asarray((last_meta_42_0 or {}).get("exponents") or np.zeros((24, 198)))
    w = np.asarray((last_meta_42_0 or {}).get("rule_w") or np.zeros(24))
    rules = top_rules(e, w, n_rules=8)
    mem = (last_meta_42_0 or {}).get("membership") or {}
    movement = membership_movement(
        mem.get("c") or np.zeros((33, 3)),
        mem.get("s") or np.ones((33, 3)),
        mem.get("c_init") or np.zeros((33, 3)),
        mem.get("s_init") or np.ones((33, 3)),
        mem.get("feat_names") or list(STAGE_S_COLS),
        top_n=20,
    )

    failed = verdict.get("failed_clauses") or []
    clause = "none" if not failed else ",".join(failed)
    failed_diag = verdict.get("failed_diagnostics") or []
    diag_s = "none" if not failed_diag else ",".join(failed_diag)
    plain = (
        f"{verdict.get('label')} (failed clauses={clause}). "
        f"PATHOLOGY-CURED={verdict.get('pathology_cured')} (failed diagnostics={diag_s}): "
        f"mean best_epoch {verdict.get('mean_best_epoch')} (bar ≥8), "
        f"dead-rule fraction {verdict.get('dead_rule_fraction')} (bar <0.20), "
        f"seed dispersion {verdict.get('dispersion')} (bar ≤0.010). "
        f"Ensemble vs frozen: Δtail-IC={verdict.get('delta_tail_ic')} Δoverlap={verdict.get('delta_overlap')}. "
        f"Seed dispersion v0→v2: {pathology['v0_dispersion']} → {verdict.get('seed_dispersion_tail_ic')}. "
        f"Vol-matched null passed={verdict.get('null_pass')}. Nothing adopted."
    )
    extra = {
        "pred_sha256": pred_hash["sha256"],
        "cmc_panel_sha256": cmc_panel_sha0,
        "cmc_readonly_ok": cmc_panel_sha0 == CMC_PANEL_SHA256,
        "start": str(close.index.min().date()) if len(close) else None,
        "end": str(close.index.max().date()) if len(close) else None,
        "gpu_used": False,
        "elapsed_sec": time.time() - t0,
        "plain": plain,
        "n_params": n_params,
        "n_folds": int(len(folds_all)),
        "n_bag": int(N_BAG),
        "seeds": list(SEEDS),
        "firewall_passed": bool(fw.get("passed")),
        "v0_dispersion": pathology["v0_dispersion"],
        "v0_mean_best_epoch": pathology["v0_mean_best_epoch"],
        "vol_col": volc,
        "htsk": htsk_init_record(),
        "cycles": cycles,
        "cycle_labels": cycle_labels,
        "effective_d": float((last_meta_42_0 or {}).get("effective_d") or float("nan")),
    }

    ledger_path = Path("/root/numbers_ledger.md")
    update_ledger_p7e(ledger_path, verdict, extra)

    rep_dir = Path("/data/quant/reports")
    chart_dir = Path("/data/quant/charts")
    for d in (rep_dir, chart_dir):
        d.mkdir(parents=True, exist_ok=True)
    write_phase7e(
        rep_dir / "btcb_phase7e_nfn_htsk.md",
        grid=grid,
        books={k: _jsonable(v) for k, v in books.items()},
        null=null,
        hygiene=hygiene,
        hygiene_seed_fold=hygiene_sf,
        seed_metrics=seed_metrics,
        verdict=verdict,
        rules=rules,
        movement=movement,
        pathology=pathology,
        firing_rows=firing_rows,
        fcm_summary=fcm_summary,
        extra=extra,
        arch=arch,
    )

    # charts
    def _firing_sample(rows, key="mean_firing"):
        out = []
        for r in rows or []:
            if (r or {}).get("status") != "ok":
                continue
            n = int(r.get("n_samples") or 0)
            for _ in range(max(1, min(n // 100, 400))):
                out.append(float(r.get(key)))
        return out

    plot_firing_hist(
        _firing_sample(v0_rows_sel),
        _firing_sample(v2_rows_sel),
        chart_dir / "btcb_phase7e_firing_hist.png",
    )
    plot_epoch_hist_p7e(v0_epochs, v2_epochs, chart_dir / "btcb_phase7e_epochs.png")
    plot_tail_ic_null_p7e(grid, null, chart_dir / "btcb_phase7e_tail_ic.png")
    plot_membership(movement, chart_dir / "btcb_phase7e_membership.png")
    plot_film_ribbon([last_meta_42_0] if last_meta_42_0 else hygiene, chart_dir / "btcb_phase7e_film.png")

    (rep_dir / "numbers_ledger.md").write_text(ledger_path.read_text())
    (rep_dir / "btcb_phase7e_nfn_htsk_addendum.md").write_text(addendum)
    payload = {
        "criterion": PHASE7E_CRITERION,
        "null_registration": PHASE7E_NULL_REGISTRATION,
        "best_epoch_definition": BEST_EPOCH_DEFINITION,
        "dead_rule_definition": DEAD_RULE_DEFINITION,
        "fcm_train_only_assert": FCM_TRAIN_ONLY_ASSERT,
        "firewall": FIREWALL,
        "cures": [dict(c) for c in CURES],
        "verdict": _jsonable(verdict),
        "grid": {k: _jsonable(v) for k, v in grid.items()},
        "seed_metrics": {str(k): _jsonable(v) for k, v in seed_metrics.items()},
        "pathology": _jsonable(pathology),
        "firing_rows": _jsonable(firing_rows),
        "fcm_summary": _jsonable(fcm_summary),
        "cycles": {"labels": cycle_labels, "values": cycles},
        "books": {k: _jsonable(v) for k, v in books.items()},
        "null": _jsonable(null),
        "hygiene": [_jsonable(h) for h in hygiene],
        "hygiene_seed_fold": hygiene_sf,
        "rules": rules[:8],
        "movement": movement,
        "extra": extra,
        "architecture": arch,
        "four_cures_only": True,
    }
    (rep_dir / "btcb_phase7e_nfn_htsk.json").write_text(json.dumps(payload, indent=2, default=str))
    quant_vol.commit()

    print(f"{verdict.get('label')}; failed clauses={clause}", flush=True)
    print(
        f"PATHOLOGY-CURED={verdict.get('pathology_cured')} | "
        f"mean best_epoch={verdict.get('mean_best_epoch')} (≥8) | "
        f"dead-rule frac={verdict.get('dead_rule_fraction')} (<0.20) | "
        f"dispersion={verdict.get('dispersion')} (≤0.010) | failed diagnostics={diag_s}",
        flush=True,
    )
    print(
        f"dispersion v0→v2 {pathology['v0_dispersion']} → {verdict.get('seed_dispersion_tail_ic')} | "
        f"Δ vs frozen spread: tail-IC={verdict.get('delta_tail_ic')} overlap={verdict.get('delta_overlap')}",
        flush=True,
    )
    print(
        f"ensemble tail-IC={grid['nfn_ensemble'].get('tail_ic_top')} "
        f"overlap={grid['nfn_ensemble'].get('overlap')} | "
        f"frozen tail-IC={grid['frozen_spread'].get('tail_ic_top')} "
        f"overlap={grid['frozen_spread'].get('overlap')}",
        flush=True,
    )
    for rec in rules[:3]:
        print(f"TOP-RULE {rec.get('formula')} w={rec.get('weight')}", flush=True)
    print(f"[HB] DONE elapsed={time.time()-t0:.1f}s gpu=false nothing_adopted=true", flush=True)
    return {
        "label": verdict.get("label"),
        "failed_clauses": verdict.get("failed_clauses"),
        "pathology_cured": verdict.get("pathology_cured"),
        "failed_diagnostics": verdict.get("failed_diagnostics"),
        "mean_best_epoch": verdict.get("mean_best_epoch"),
        "dead_rule_fraction": verdict.get("dead_rule_fraction"),
        "delta_tail_ic": verdict.get("delta_tail_ic"),
        "delta_overlap": verdict.get("delta_overlap"),
        "dispersion_v0": pathology["v0_dispersion"],
        "dispersion_v2": verdict.get("seed_dispersion_tail_ic"),
        "elapsed_sec": time.time() - t0,
        "gpu_used": False,
    }


@app.local_entrypoint()
def main():
    print("[local] Phase 7.e NFN-HTSK (detach-safe)...", flush=True)
    fc = run_btcb_p7e.spawn()
    print(f"[local] spawned {fc.object_id}", flush=True)
    summary = fc.get()
    import shutil
    import subprocess

    art = Path("artifacts")
    pulls = [
        ("reports/btcb_phase7e_nfn_htsk.md", "reports"),
        ("reports/btcb_phase7e_nfn_htsk.json", "reports"),
        ("reports/btcb_phase7e_nfn_htsk_addendum.md", "reports"),
        ("reports/numbers_ledger.md", "reports"),
        ("charts/btcb_phase7e_firing_hist.png", "charts"),
        ("charts/btcb_phase7e_epochs.png", "charts"),
        ("charts/btcb_phase7e_tail_ic.png", "charts"),
        ("charts/btcb_phase7e_membership.png", "charts"),
        ("charts/btcb_phase7e_film.png", "charts"),
    ]
    for remote, kind in pulls:
        name = Path(remote).name
        dest = art / kind / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["modal", "volume", "get", VOL_Q, remote, str(dest), "--force"], check=False)
        candidate = dest if dest.is_file() else dest / name
        if candidate.exists() and candidate.is_file():
            Path(kind).mkdir(exist_ok=True)
            shutil.copy2(candidate, Path(kind) / name)
    print(summary, flush=True)
