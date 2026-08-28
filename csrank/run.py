"""Prepare cache, train 5 seeds × 18 folds, backtest, null, write reports."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from csrank.backtest import aggregate_seeds, long_short_book, metrics_for_seed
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


def seed_pred_path(work: Path, step: str, seed: int) -> Path:
    return Path(work) / "preds" / f"{step}_seed{seed}.parquet"


def fold_pred_path(work: Path, step: str, seed: int, fold_id: int) -> Path:
    return Path(work) / "preds" / f"{step}_seed{seed}_fold{int(fold_id)}.parquet"


def pred_covers_folds(pred: pd.DataFrame, n_folds: int) -> bool:
    """True iff pred contains every fold_id in 0..n_folds-1."""
    if pred is None or len(pred) == 0 or "fold_id" not in pred.columns:
        return False
    have = {int(x) for x in pred["fold_id"].dropna().unique()}
    need = set(range(int(n_folds)))
    return need.issubset(have)


def _count_params(cfg: dict, n_feat: int) -> tuple[int, int]:
    from csrank.model import build_model

    _, n_params, d_model = build_model(cfg, n_feat=int(n_feat))
    return int(n_params), int(d_model)


def _write_pred(path: Path, pred: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(path, index=False)


def run_seed(
    cfg: dict,
    work: Path,
    seed: int,
    meta: dict | None = None,
    on_checkpoint=None,
) -> dict:
    """Train 18 folds for one seed. Resume from a complete seed parquet or fold shards.

    `on_checkpoint` is called after each fold shard / complete parquet write so the
    Modal volume can commit and survive preemption.
    """
    t0 = time.time()
    step = str(cfg["step"])
    n_folds = int(cfg["data"]["n_folds"])
    pred_path = seed_pred_path(work, step, seed)
    work.mkdir(parents=True, exist_ok=True)
    (work / "preds").mkdir(parents=True, exist_ok=True)

    def _finish(pred: pd.DataFrame, n_params: int, d_model: int, resumed: bool) -> dict:
        mets = metrics_for_seed(pred, cfg)
        mets["seed"] = int(seed)
        mets["n_params"] = int(n_params)
        mets["d_model"] = int(d_model)
        mets["elapsed_sec"] = float(time.time() - t0)
        mets["pred_path"] = str(pred_path)
        mets["resumed"] = bool(resumed)
        print(
            f"[csrank] seed={seed} RankIC={mets['rankic_mean']:.4f} NW-t={mets['rankic_nw_t']:.2f} "
            f"beats_null={mets['beats_own_null']} n_params={n_params} resumed={resumed}",
            flush=True,
        )
        return mets

    if pred_path.exists():
        pred = pd.read_parquet(pred_path)
        if pred_covers_folds(pred, n_folds):
            if meta is None:
                meta = prepare(cfg, work)
            n_params, d_model = _count_params(cfg, int(meta.get("n_feat") or 7))
            print(
                f"[csrank] resume seed={seed} complete parquet folds={n_folds} "
                f"rows={len(pred)} n_params={n_params}",
                flush=True,
            )
            return _finish(pred, n_params, d_model, resumed=True)
        print(
            f"[csrank] incomplete seed parquet seed={seed} folds={pred['fold_id'].nunique()}; will fill missing",
            flush=True,
        )

    if meta is None:
        meta = prepare(cfg, work)
    cache = SequenceCache.load(Path(meta["cache_dir"]))
    folds = _folds_from_meta(meta)
    if len(folds) != n_folds:
        raise RuntimeError(f"meta folds={len(folds)} cfg n_folds={n_folds}")
    n_params, d_model = _count_params(cfg, int(cache.n_feat))

    parts: list[pd.DataFrame] = []
    done: set[int] = set()
    if pred_path.exists():
        existing = pd.read_parquet(pred_path)
        for fid, g in existing.groupby("fold_id", sort=True):
            parts.append(g.reset_index(drop=True))
            done.add(int(fid))
    for fold in folds:
        fid = int(fold.fold_id)
        if fid in done:
            continue
        shard = fold_pred_path(work, step, seed, fid)
        if shard.exists():
            g = pd.read_parquet(shard)
            parts.append(g)
            done.add(fid)
            print(f"[csrank] resume seed={seed} fold={fid} from shard rows={len(g)}", flush=True)

    n_resumed = len(done)
    for fold in folds:
        fid = int(fold.fold_id)
        if fid in done:
            print(f"[csrank] seed={seed} fold={fid} skip (already on disk)", flush=True)
            continue
        rec = train_fold(cache, fold, cfg, seed=int(seed), device="cpu")
        n_params = rec.n_params
        d_model = rec.d_model
        idx = date_mask(cache, fold.test_start, fold.test_end)
        part = scores_to_long(cache, idx, rec.scores, fold.fold_id, seed)
        shard = fold_pred_path(work, step, seed, fid)
        _write_pred(shard, part)
        parts.append(part)
        done.add(fid)
        print(
            f"[csrank] seed={seed} fold={fid} done val_ic={rec.best_val_ic:.4f} ep={rec.best_epoch}",
            flush=True,
        )
        if on_checkpoint is not None:
            on_checkpoint()

    pred = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if not pred_covers_folds(pred, n_folds):
        have = sorted({int(x) for x in pred["fold_id"].unique()}) if len(pred) and "fold_id" in pred.columns else []
        raise RuntimeError(f"seed={seed} missing folds have={have} need={n_folds}")
    _write_pred(pred_path, pred)
    if on_checkpoint is not None:
        on_checkpoint()
    for fold in folds:
        shard = fold_pred_path(work, step, seed, int(fold.fold_id))
        if shard.exists():
            shard.unlink()
    if on_checkpoint is not None:
        on_checkpoint()
    return _finish(pred, int(n_params or 0), int(d_model or 0), resumed=n_resumed > 0)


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


def _book_equity(pred: pd.DataFrame, cfg: dict) -> tuple[pd.Series, pd.Series, dict]:
    bcfg = cfg["backtest"]
    book = long_short_book(
        pred,
        n_side=int(bcfg["n_side"]),
        cost_bps=float(bcfg["cost_bps"]),
        target_vol=float(bcfg["target_vol"]),
        vol_span=int(bcfg["vol_span"]),
        max_leverage=float(bcfg["max_leverage"]),
        ann=int(bcfg["ann"]),
    )
    eq_g = (1.0 + book["gross"].fillna(0.0)).cumprod()
    eq_n = (1.0 + book["net"].fillna(0.0)).cumprod()
    return eq_g, eq_n, book


def plot_equity_from_pred_dir(
    pred_dir: Path,
    steps: list[str],
    seeds: list[int],
    chart_dir: Path,
    cfg: dict,
) -> dict:
    """Rebuild the 5/5 LS book from saved scores. No retrain. Same costs as the report."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chart_dir.mkdir(parents=True, exist_ok=True)
    colors = {"a1": "#4c78a8", "a0": "#f58518", "a2": "#54a24b", "a3": "#b279a2", "a4": "#e45756"}
    out: dict = {}
    mean_net: dict[str, pd.Series] = {}
    mean_gross: dict[str, pd.Series] = {}
    for step in steps:
        nets = []
        grosses = []
        for seed in seeds:
            p = Path(pred_dir) / f"{step}_seed{int(seed)}.parquet"
            if not p.exists():
                print(f"[csrank] equity skip missing {p}", flush=True)
                continue
            pred = pd.read_parquet(p)
            eq_g, eq_n, book = _book_equity(pred, cfg)
            nets.append(eq_n.rename(f"s{seed}"))
            grosses.append(eq_g.rename(f"s{seed}"))
            out[f"{step}_seed{seed}"] = {
                "sharpe_net": book["sharpe_net"],
                "sharpe_gross": book["sharpe_gross"],
                "maxdd_net": book["maxdd_net"],
                "eq_net_last": float(eq_n.iloc[-1]) if len(eq_n) else float("nan"),
                "eq_gross_last": float(eq_g.iloc[-1]) if len(eq_g) else float("nan"),
            }
        if not nets:
            continue
        net_df = pd.concat(nets, axis=1).sort_index()
        gr_df = pd.concat(grosses, axis=1).sort_index()
        mnet = net_df.mean(axis=1)
        mgr = gr_df.mean(axis=1)
        mean_net[step] = mnet
        mean_gross[step] = mgr
        fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
        ax, axd = axes
        col = colors.get(step, "#4c78a8")
        for c in net_df.columns:
            ax.plot(net_df.index, net_df[c], color=col, alpha=0.25, lw=0.8)
        ax.plot(mgr.index, mgr, color=col, ls="--", lw=1.2, label="mean gross")
        ax.plot(mnet.index, mnet, color=col, lw=2.0, label="mean net")
        ax.axhline(1.0, color="grey", lw=0.7)
        ax.set_ylabel("equity (start=1)")
        ax.set_title(
            f"CSRANK {step} LS 5/5 · 10 bps · Barroso–Santa-Clara 15% · lev cap 2 · 5 seeds"
        )
        ax.legend(loc="upper left")
        dd = mnet / mnet.cummax() - 1.0
        axd.fill_between(dd.index, dd.values, 0.0, color=col, alpha=0.35)
        axd.set_ylabel("mean-net DD")
        axd.set_xlabel("")
        fig.tight_layout()
        fig.savefig(chart_dir / f"csrank_{step}_equity.png", dpi=140)
        plt.close(fig)
        rec = pd.DataFrame({"eq_net_mean": mnet, "eq_gross_mean": mgr})
        rec.to_parquet(chart_dir / f"csrank_{step}_equity.parquet")
        out[step] = {
            "eq_net_last_mean": float(mnet.iloc[-1]),
            "eq_gross_last_mean": float(mgr.iloc[-1]),
            "maxdd_mean_net": float(dd.min()) if len(dd) else float("nan"),
            "n_seeds": int(net_df.shape[1]),
        }
        print(
            f"[csrank] equity {step} mean-net last={mnet.iloc[-1]:.3f} "
            f"mean-gross last={mgr.iloc[-1]:.3f} maxdd={float(dd.min()):.3f}",
            flush=True,
        )
    if len(mean_net) >= 2:
        fig, ax = plt.subplots(figsize=(9, 4.5))
        for step, s in mean_net.items():
            col = colors.get(step, "#4c78a8")
            ax.plot(
                mean_gross[step].index,
                mean_gross[step],
                color=col,
                ls="--",
                lw=1.1,
                alpha=0.85,
                label=f"{step} mean gross",
            )
            ax.plot(s.index, s, color=col, lw=2.0, label=f"{step} mean net")
        ax.axhline(1.0, color="grey", lw=0.7)
        ax.set_ylabel("equity (start=1)")
        ax.set_title("CSRANK A0 vs A1 mean equity · net solid, gross dashed · 10 bps")
        ax.legend(loc="upper left")
        fig.tight_layout()
        fig.savefig(chart_dir / "csrank_a0_vs_a1_equity.png", dpi=140)
        plt.close(fig)
    return out
