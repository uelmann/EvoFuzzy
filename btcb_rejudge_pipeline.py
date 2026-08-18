"""
BTC-BEATER — re-judgement of the cached NFN arms on the repaired metric.

ANALYSIS ONLY. No retraining of any arm. No threshold changed. Nothing adopted.
Answers three questions never computed:
  1. Is NFN v1's +0.0120 RankIC significant?  (paired per-date delta, Newey-West)
  2. Asymmetry = top-decile overlap - bottom-decile overlap, the powered tail leg.
  3. Both against a FITTED-NULL baseline per fold, not against E[k/n].
Usage: modal run btcb_rejudge_pipeline.py
"""
from __future__ import annotations
import json, os
from pathlib import Path
import modal

APP = "quant-btcb-rejudge"
vol = modal.Volume.from_name("quant-baseline", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy", "pandas==2.2.2", "pyarrow", "scipy", "lightgbm", "scikit-learn", "matplotlib", "httpx", "pyyaml")
    .env({"PYTHONUNBUFFERED": "1", "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "4"})
    .add_local_python_source("baseline", "btcb", "nfn")
)
app = modal.App(APP, image=image)


@app.function(timeout=60 * 60 * 6, volumes={"/data/quant": vol}, cpu=8, memory=32768)
def rejudge() -> dict:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import numpy as np, pandas as pd, lightgbm as lgb
    from btcb.constants import PHASE2C_PRED_SHA256, PHASE3C_REF_H
    from btcb.model import make_expanding_folds
    from btcb.phase4v2 import collapse_fold_preds, restrict_eval_frame
    from btcb.spread_ls import hash_pred_dir, load_twin_from_cache
    from nfn.data import load_pack

    W = Path("/data/quant/btcb")
    labeled = pd.read_parquet(W / "phase7e/labeled.parquet")
    close = pd.read_parquet(W / "phase7e/close.parquet")
    close.index = pd.DatetimeIndex(pd.to_datetime(close.index, utc=True)).tz_convert("UTC").normalize()
    close.columns = [int(c) for c in close.columns]
    btc_id = 1
    h = int(PHASE3C_REF_H)
    exc = f"excess_h{h}"

    pred2c = Path("/data/quant/btcb/phase2c/preds")
    ph = hash_pred_dir(pred2c)
    assert ph["sha256"] == PHASE2C_PRED_SHA256, f"2.c cache mutated {ph['sha256']}"
    twin = load_twin_from_cache(pred2c, h)
    frozen = collapse_fold_preds(twin.rename(columns={"spread": "p"}), "p").rename(columns={"p": "spread"})

    def ensemble(sub: str, seeds=(42, 43, 44), bags=5) -> pd.DataFrame:
        d = W / sub / "preds"
        per_seed = []
        for s in seeds:
            frames = []
            for b in range(bags):
                for f in sorted(d.glob(f"preds_seed{s}_bag{b}_fold*.parquet")):
                    try: frames.append(pd.read_parquet(f))
                    except Exception: pass
            if not frames: continue
            raw = pd.concat(frames, ignore_index=True)
            raw = raw.groupby(["date", "id", "fold_id"], as_index=False)["spread"].mean()
            per_seed.append(collapse_fold_preds(raw, "spread"))
        if not per_seed: return pd.DataFrame()
        acc = None
        for i, df in enumerate(per_seed):
            sl = df[["date", "id", "spread"]].rename(columns={"spread": f"s{i}"})
            acc = sl if acc is None else acc.merge(sl, on=["date", "id"], how="outer")
        cols = [c for c in acc.columns if c.startswith("s") and c[1:].isdigit()]
        acc["spread"] = acc[cols].mean(axis=1)
        return acc[["date", "id", "spread"]]

    arms = {"frozen_spread": frozen, "nfn_v1": ensemble("phase7c"), "nfn_v2": ensemble("phase7e")}
    print({k: len(v) for k, v in arms.items()}, flush=True)

    def per_date(df):
        """Per-date RankIC, top/bottom decile overlap, asymmetry. Returns a tidy frame."""
        ev = restrict_eval_frame(df, labeled, close, btc_id, "spread")
        ev = ev[["date", "id", "spread", exc]].dropna()
        rows = []
        for dt, g in ev.groupby("date", sort=True):
            if len(g) < 20: continue
            s = g["spread"].to_numpy(float); e = g[exc].to_numpy(float)
            k = max(1, len(g) // 10)
            rs = pd.Series(s).rank().to_numpy(); re_ = pd.Series(e).rank().to_numpy()
            ric = float(np.corrcoef(rs, re_)[0, 1]) if np.unique(s).size > 1 else np.nan
            top_s = set(np.argsort(-s)[:k]); top_e = set(np.argsort(-e)[:k])
            bot_s = set(np.argsort(s)[:k]);  bot_e = set(np.argsort(e)[:k])
            rows.append({"date": dt, "n": len(g), "rankic": ric,
                         "ov_top": len(top_s & top_e) / k, "ov_bot": len(bot_s & bot_e) / k,
                         "chance": k / len(g)})
        r = pd.DataFrame(rows)
        r["asym"] = r["ov_top"] - r["ov_bot"]
        return r

    def nw_t(x, lag=14):
        x = np.asarray([v for v in x if np.isfinite(v)], float)
        n = len(x); m = x.mean(); u = x - m
        g0 = (u @ u) / n; s = g0
        for L in range(1, lag + 1):
            g = (u[L:] @ u[:-L]) / n
            s += 2 * (1 - L / (lag + 1)) * g
        se = np.sqrt(max(s, 1e-30) / n)
        return float(m / se), float(se), int(n)

    P = {k: per_date(v) for k, v in arms.items() if v is not None and not v.empty}
    out = {"arms": {}, "paired_vs_frozen": {}}
    for k, r in P.items():
        d = {}
        for col in ("rankic", "ov_top", "ov_bot", "asym"):
            t, se, n = nw_t(r[col].to_numpy())
            d[col] = {"mean": float(np.nanmean(r[col])), "nw_t": t, "nw_se": se, "n_dates": n}
        d["chance_overlap"] = float(np.nanmean(r["chance"]))
        out["arms"][k] = d
        print(f"[arm] {k}: " + " ".join(f"{c}={d[c]['mean']:.4f}(t={d[c]['nw_t']:.2f})" for c in ("rankic","ov_top","asym")), flush=True)

    base = P["frozen_spread"].set_index("date")
    for k, r in P.items():
        if k == "frozen_spread": continue
        j = r.set_index("date").join(base, rsuffix="_f", how="inner")
        pd_ = {}
        for col in ("rankic", "ov_top", "ov_bot", "asym"):
            diff = (j[col] - j[f"{col}_f"]).to_numpy(float)
            t, se, n = nw_t(diff)
            pd_[col] = {"delta": float(np.nanmean(diff)), "nw_t": t, "nw_se": se, "n_dates": n}
        out["paired_vs_frozen"][k] = pd_
        print(f"[paired] {k}: " + " ".join(f"d{c}={pd_[c]['delta']:+.4f}(t={pd_[c]['nw_t']:+.2f})" for c in ("rankic","ov_top","asym")), flush=True)

    # ---- fitted-null baseline: LGBM on within-date shuffled labels, all 28 folds ----
    pack = load_pack(str(W / "phase7e/pack.npz"))
    dts = pd.DatetimeIndex(pd.to_datetime(pack.dates, utc=True))
    folds = make_expanding_folds(pd.DatetimeIndex(sorted(set(dts))), horizon=h)
    def rows_between(a, b):
        o = [np.arange(int(pack.starts[i]), int(pack.ends[i])) for i in range(len(pack.starts))
             if dts[i] >= pd.Timestamp(a) and dts[i] <= pd.Timestamp(b)]
        return np.concatenate(o) if o else np.array([], int)
    null_rows = []
    for f in folds:
        tr, va = rows_between(f.train_start, f.train_end), rows_between(f.val_start, f.val_end)
        if len(tr) < 500 or len(va) < 100: continue
        cut = pd.Timestamp(f.train_end) - pd.Timedelta(days=90)
        dtr = dts[pack.date_id[tr]]
        itr, iho = tr[dtr <= cut], tr[dtr > cut]
        if len(itr) < 200 or len(iho) < 50: continue
        for ss in (101, 102, 103):
            y = pack.y_top.astype(float).copy()
            rng = np.random.default_rng(ss + int(f.fold_id))
            for idx in (itr, iho):
                dd = pack.date_id[idx]
                for u in np.unique(dd):
                    loc = idx[dd == u]
                    if len(loc) > 1: y[loc] = y[loc][rng.permutation(len(loc))]
            ds = lgb.Dataset(pack.z[itr], label=y[itr], free_raw_data=False)
            dv = lgb.Dataset(pack.z[iho], label=y[iho], reference=ds, free_raw_data=False)
            bst = lgb.train(dict(objective="binary", metric="auc", num_leaves=31, learning_rate=0.03,
                                 min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8,
                                 bagging_freq=1, lambda_l2=1.0, verbosity=-1, seed=42 + int(f.fold_id),
                                 deterministic=True, force_row_wise=True, num_threads=8),
                            ds, num_boost_round=3000, valid_sets=[dv],
                            callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])
            p = bst.predict(pack.z[va], num_iteration=int(bst.best_iteration or 0) or 3000)
            df = pd.DataFrame({"date": dts[pack.date_id[va]], "id": pack.ids[va].astype(int), "spread": p})
            r = per_date(df)
            if r.empty: continue
            null_rows.append({"fold_id": int(f.fold_id), "seed": ss,
                              "ov_top": float(r["ov_top"].mean()), "ov_bot": float(r["ov_bot"].mean()),
                              "asym": float(r["asym"].mean()), "rankic": float(r["rankic"].mean()),
                              "chance": float(r["chance"].mean())})
        print(f"[null] fold {f.fold_id} done ({len(null_rows)} cells)", flush=True)
    nb = pd.DataFrame(null_rows)
    out["fitted_null"] = {
        "n_cells": int(len(nb)),
        "ov_top_mean": float(nb["ov_top"].mean()) if len(nb) else None,
        "ov_top_p95": float(nb["ov_top"].quantile(0.95)) if len(nb) else None,
        "asym_mean": float(nb["asym"].mean()) if len(nb) else None,
        "asym_p95": float(nb["asym"].quantile(0.95)) if len(nb) else None,
        "rankic_mean": float(nb["rankic"].mean()) if len(nb) else None,
        "rankic_p95": float(nb["rankic"].quantile(0.95)) if len(nb) else None,
        "chance_mean": float(nb["chance"].mean()) if len(nb) else None,
        "per_fold": nb.to_dict("records"),
    }
    print(f"[null] fitted-null overlap mean={out['fitted_null']['ov_top_mean']:.4f} "
          f"p95={out['fitted_null']['ov_top_p95']:.4f} asym mean={out['fitted_null']['asym_mean']:.4f}", flush=True)

    rep = Path("/data/quant/reports"); rep.mkdir(parents=True, exist_ok=True)
    (rep / "btcb_rejudge_nfn.json").write_text(json.dumps(out, indent=2, default=str))
    vol.commit()
    for k in ("nfn_v1", "nfn_v2"):
        if k in out["paired_vs_frozen"]:
            p = out["paired_vs_frozen"][k]
            print(f"RESULT {k}: dRankIC {p['rankic']['delta']:+.4f} t={p['rankic']['nw_t']:+.2f} | "
                  f"dOverlap {p['ov_top']['delta']:+.4f} t={p['ov_top']['nw_t']:+.2f} | "
                  f"dAsym {p['asym']['delta']:+.4f} t={p['asym']['nw_t']:+.2f}", flush=True)
    return out


@app.local_entrypoint()
def main():
    fc = rejudge.spawn()
    print(f"[local] spawned {fc.object_id}", flush=True)
    print(json.dumps(fc.get(), indent=2, default=str)[:3000])
