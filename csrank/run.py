"""Prepare cache, train 5 seeds × 18 folds, backtest, null, write reports."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from csrank.backtest import aggregate_seeds, metrics_for_seed
from csrank.config import feature_names, load_config
from csrank.data import SequenceCache, build_sequence_cache, date_mask, load_panel, make_n_folds
from csrank.report import render_step_md, write_json
from csrank.train import scores_to_long, train_fold


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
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


def data_fingerprint(cfg: dict) -> str:
    d = cfg["data"]
    blob = json.dumps(
        {
            "lookback": d["lookback"],
            "horizon": d["horizon"],
            "universe_n": d["universe_n"],
            "return_horizons": d["return_horizons"],
            "yz_window": d["yz_window"],
            "volume_norm_window": d["volume_norm_window"],
            "usable_from": d["usable_from"],
            "n_folds": d["n_folds"],
        },
        sort_keys=True,
    )
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def prepare(cfg: dict, work: Path, panel_path: Path | None = None) -> dict:
    work.mkdir(parents=True, exist_ok=True)
    fp = data_fingerprint(cfg)
    cache_dir = work / "cache" / fp
    meta_path = cache_dir / "meta.json"
    if (cache_dir / "X.npy").exists() and meta_path.exists():
        print(f"[csrank] reuse cache {cache_dir}", flush=True)
        return json.loads(meta_path.read_text())
    panel = load_panel(panel_path or cfg["data"]["panel"])
    cache, pit, extra = build_sequence_cache(panel, cfg)
    cache.save(cache_dir)
    pit_path = cache_dir / "pit.parquet"
    pit.to_parquet(pit_path, index=False)
    dates = pd.to_datetime(cache.dates, utc=True)
    folds = make_n_folds(
        pd.DatetimeIndex(dates),
        n_folds=int(cfg["data"]["n_folds"]),
        min_train_days=int(cfg["data"]["min_train_days"]),
        inner_val_days=int(cfg["data"]["inner_val_days"]),
        horizon=int(cfg["data"]["horizon"]),
        embargo_extra=int(cfg["data"]["embargo_extra"]),
        start=str(cfg["data"]["usable_from"]),
    )
    meta = {
        "fingerprint": fp,
        "cache_dir": str(cache_dir),
        "n_dates": int(len(cache.dates)),
        "n_feat": int(cache.n_feat),
        "feat_cols": cache.feat_cols,
        "extra": extra,
        "folds": [f.as_dict() for f in folds],
        "date_min": str(pd.Timestamp(dates.min()).date()),
        "date_max": str(pd.Timestamp(dates.max()).date()),
    }
    meta_path.write_text(json.dumps(meta, indent=2, default=str))
    print(f"[csrank] wrote cache {cache_dir} dates={meta['n_dates']} folds={len(folds)}", flush=True)
    return meta


def _folds_from_meta(meta: dict):
    from csrank.data import Fold

    folds = []
    for rec in meta["folds"]:
        folds.append(
            Fold(
                fold_id=int(rec["fold_id"]),
                train_start=pd.Timestamp(rec["train_start"], tz="UTC"),
                train_fit_end=pd.Timestamp(rec["train_fit_end"], tz="UTC"),
                val_start=pd.Timestamp(rec["val_start"], tz="UTC"),
                val_end=pd.Timestamp(rec["val_end"], tz="UTC"),
                test_start=pd.Timestamp(rec["test_start"], tz="UTC"),
                test_end=pd.Timestamp(rec["test_end"], tz="UTC"),
            )
        )
    return folds


def run_seed(cfg: dict, work: Path, seed: int, meta: dict | None = None) -> dict:
    t0 = time.time()
    if meta is None:
        meta = prepare(cfg, work)
    cache = SequenceCache.load(Path(meta["cache_dir"]))
    folds = _folds_from_meta(meta)
    parts = []
    n_params = None
    d_model = None
    for fold in folds:
        rec = train_fold(cache, fold, cfg, seed=int(seed), device="cpu")
        n_params = rec.n_params
        d_model = rec.d_model
        idx = date_mask(cache, fold.test_start, fold.test_end)
        parts.append(scores_to_long(cache, idx, rec.scores, fold.fold_id, seed))
        print(
            f"[csrank] seed={seed} fold={fold.fold_id} done val_ic={rec.best_val_ic:.4f} ep={rec.best_epoch}",
            flush=True,
        )
    pred = pd.concat(parts, ignore_index=True)
    pred_dir = work / "preds"
    pred_dir.mkdir(parents=True, exist_ok=True)
    pred_path = pred_dir / f"{cfg['step']}_seed{seed}.parquet"
    pred.to_parquet(pred_path, index=False)
    mets = metrics_for_seed(pred, cfg)
    mets["seed"] = int(seed)
    mets["n_params"] = int(n_params or 0)
    mets["d_model"] = int(d_model or 0)
    mets["elapsed_sec"] = float(time.time() - t0)
    mets["pred_path"] = str(pred_path)
    print(
        f"[csrank] seed={seed} RankIC={mets['rankic_mean']:.4f} NW-t={mets['rankic_nw_t']:.2f} "
        f"beats_null={mets['beats_own_null']} n_params={n_params}",
        flush=True,
    )
    return mets


def run_step(
    cfg_path: str | Path,
    work: Path,
    addendum_text: str,
    report_dir: Path,
    chart_dir: Path | None = None,
) -> dict:
    cfg = load_config(cfg_path)
    step = str(cfg["step"])
    t0 = time.time()
    print(f"[csrank] STEP {step} n_params budget={cfg['model']['max_params']}", flush=True)
    meta = prepare(cfg, work)
    seeds = [int(s) for s in cfg["train"]["seeds"]]
    per = []
    for seed in seeds:
        per.append(run_seed(cfg, work, seed, meta=meta))
    agg = aggregate_seeds(per)
    extra = {
        "n_params": per[0].get("n_params") if per else None,
        "d_model": per[0].get("d_model") if per else None,
        "feat_cols": feature_names(cfg),
        "churn": (meta.get("extra") or {}).get("churn"),
        "n_dates": meta.get("n_dates"),
        "folds": meta.get("folds"),
        "elapsed_sec": float(time.time() - t0),
    }
    md = render_step_md(step, cfg, agg, per, extra, addendum_text)
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / f"csrank_{step}.md").write_text(md)
    payload = {
        "step": step,
        "config": cfg,
        "agg": _jsonable(agg),
        "per_seed": _jsonable(per),
        "extra": _jsonable(extra),
        "meta": {k: _jsonable(v) for k, v in meta.items() if k != "folds"} | {"n_folds": len(meta.get("folds") or [])},
    }
    write_json(report_dir / f"csrank_{step}.json", payload)
    if chart_dir is not None:
        _plot_step(agg, per, chart_dir, step)
    print(
        f"[csrank] STEP {step} DONE RankIC={agg['rankic_mean']['mean']:.4f}±{agg['rankic_mean']['std']:.4f} "
        f"beats_null={agg['beats_own_null']} elapsed={time.time()-t0:.1f}s",
        flush=True,
    )
    return payload


def _plot_step(agg: dict, per: list[dict], chart_dir: Path, step: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chart_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    xs = [p.get("seed") for p in per]
    ys = [p.get("rankic_mean") for p in per]
    ax.bar([str(x) for x in xs], ys, color="#4c78a8")
    p95s = [((p.get("null") or {}).get("null_rankic_p95")) for p in per]
    ax.plot([str(x) for x in xs], p95s, "k--", label="own null p95")
    ax.axhline(0.0, color="grey", lw=0.8)
    ax.set_ylabel("RankIC")
    ax.set_title(f"CSRANK {step} RankIC vs own null p95")
    ax.legend()
    fig.tight_layout()
    fig.savefig(chart_dir / f"csrank_{step}_rankic.png", dpi=120)
    plt.close(fig)

    dec = agg.get("decile_mean_y") or []
    if dec:
        fig, ax = plt.subplots(figsize=(7, 4))
        means = [d.get("mean") for d in dec]
        stds = [d.get("std") or 0 for d in dec]
        ax.bar([f"D{i}" for i in range(len(dec))], means, yerr=stds, color="#f58518")
        ax.axhline(0.0, color="grey", lw=0.8)
        ax.set_ylabel("mean CS-demeaned y")
        ax.set_title(f"CSRANK {step} decile payoff")
        fig.tight_layout()
        fig.savefig(chart_dir / f"csrank_{step}_decile.png", dpi=120)
        plt.close(fig)
