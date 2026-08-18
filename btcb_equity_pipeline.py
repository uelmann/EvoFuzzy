"""
BTC-BEATER — equity curves for the cached arms, long leg vs short leg.

ANALYSIS ONLY. Crude 14d full-rebalance books, house code (run_periodic_long),
Binance-priced, 10bps/side. Short legs are GROSS of funding and borrow.
Usage: modal run btcb_equity_pipeline.py
"""
from __future__ import annotations
import json, os
from pathlib import Path
import modal

vol = modal.Volume.from_name("quant-baseline", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy", "pandas==2.2.2", "pyarrow", "scipy", "lightgbm",
                 "scikit-learn", "matplotlib", "httpx", "pyyaml")
    .env({"PYTHONUNBUFFERED": "1", "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "4"})
    .add_local_python_source("baseline", "btcb", "nfn")
)
app = modal.App("quant-btcb-equity", image=image)


@app.function(timeout=60 * 60 * 4, volumes={"/data/quant": vol}, cpu=8, memory=32768)
def equity() -> dict:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import numpy as np, pandas as pd
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from btcb.academic_factor import pit_members
    from btcb.constants import ALT_BPS, PHASE2C_PRED_SHA256, PHASE3C_REF_H, PHASE3C_REF_START
    from btcb.oracle_ladder import ffill_members, formation_dates, run_periodic_long
    from btcb.phase4v2 import collapse_fold_preds, preds_to_score_at
    from btcb.spread_ls import hash_pred_dir, load_twin_from_cache

    W = Path("/data/quant/btcb")
    close = pd.read_parquet(W / "phase7e/close.parquet")
    close.index = pd.DatetimeIndex(pd.to_datetime(close.index, utc=True)).tz_convert("UTC").normalize()
    close.columns = [int(c) for c in close.columns]
    btc_id, h = 1, int(PHASE3C_REF_H)

    pit = pd.read_parquet("/data/quant/btcb/universe/btcb_top100_floor.parquet")
    pit["date"] = pd.to_datetime(pit["date"], utc=True).dt.tz_convert("UTC").dt.normalize()
    pit["id"] = pit["id"].astype(int)

    ph = hash_pred_dir(Path("/data/quant/btcb/phase2c/preds"))
    assert ph["sha256"] == PHASE2C_PRED_SHA256
    twin = load_twin_from_cache(Path("/data/quant/btcb/phase2c/preds"), h)
    frozen = collapse_fold_preds(twin.rename(columns={"spread": "p"}), "p").rename(columns={"p": "spread"})

    def ensemble(sub, seeds=(42, 43, 44), bags=5):
        d = W / sub / "preds"
        per = []
        for s in seeds:
            fr = []
            for b in range(bags):
                for f in sorted(d.glob(f"preds_seed{s}_bag{b}_fold*.parquet")):
                    try: fr.append(pd.read_parquet(f))
                    except Exception: pass
            if not fr: continue
            raw = pd.concat(fr, ignore_index=True).groupby(["date","id","fold_id"], as_index=False)["spread"].mean()
            per.append(collapse_fold_preds(raw, "spread"))
        if not per: return pd.DataFrame()
        acc = None
        for i, df in enumerate(per):
            sl = df[["date","id","spread"]].rename(columns={"spread": f"s{i}"})
            acc = sl if acc is None else acc.merge(sl, on=["date","id"], how="outer")
        cols = [c for c in acc.columns if c.startswith("s") and c[1:].isdigit()]
        acc["spread"] = acc[cols].mean(axis=1)
        return acc[["date","id","spread"]]

    arms = {"frozen spread": frozen, "NFN v1": ensemble("phase7c"), "NFN v2": ensemble("phase7e")}
    dates = list(close.index)
    members = ffill_members(pit_members(pit, btc_id), dates)
    oos = [d for d in dates if d >= pd.Timestamp(PHASE3C_REF_START, tz="UTC")]
    pairs = formation_dates(oos, h)
    form_ts = [t for t, _, _ in pairs]

    def book(df, negate, label):
        d2 = df.copy()
        if negate: d2["spread"] = -d2["spread"]
        sc = preds_to_score_at(d2, "spread", form_ts)
        pk = run_periodic_long(close, members, btc_id, sc, pairs,
                               cost_bps=float(ALT_BPS), label=label)
        dr = pk.get("daily_ret")
        if dr is None: return None
        r = pd.Series(dr, dtype=float).sort_index()
        r.index = pd.DatetimeIndex(pd.to_datetime(r.index, utc=True))
        return r if not r.empty else None

    def add(key, r):
        if r is None or r.empty: return
        # a levered/short book cannot lose more than the book: floor the daily
        # return at -95% and DISCLOSE how often that binds. Without this the
        # cumulative product crosses zero and every downstream stat is nonsense.
        n_clip = int((r < -0.95).sum())
        worst = float(r.min())
        r = r.clip(lower=-0.95)
        if n_clip:
            print(f"[WIPEOUT] {key}: {n_clip} day(s) beyond -95% (worst {worst*100:.0f}%) "
                  f"— floored, book is economically dead at the first such day", flush=True)
        eq = (1.0 + r).cumprod()
        yrs = max((eq.index[-1] - eq.index[0]).days / 365.25, 1e-9)
        curves[key] = eq
        stats[key] = {"total_x": float(eq.iloc[-1]),
                      "cagr": float(eq.iloc[-1] ** (1/yrs) - 1) if eq.iloc[-1] > 0 else float("nan"),
                      "sharpe": float(r.mean()/r.std()*np.sqrt(365)) if r.std() > 0 else float("nan"),
                      "maxdd": float((eq/eq.cummax()-1.0).min()), "n_days": int(len(r)),
                      "n_wipeout_days": n_clip, "worst_day": worst}
        s = stats[key]
        print(f"[book] {key}: x{s['total_x']:.2f} CAGR {s['cagr']*100:.1f}% "
              f"Sharpe {s['sharpe']:.2f} MaxDD {s['maxdd']*100:.1f}%", flush=True)

    curves, stats = {}, {}
    for name, df in arms.items():
        if df is None or df.empty: continue
        r_top = book(df, False, f"{name} top")
        r_bot = book(df, True,  f"{name} bottom")
        add(f"{name} — LONG top decile", r_top)
        if r_top is not None and r_bot is not None:
            j = pd.concat([r_top.rename("t"), r_bot.rename("b")], axis=1).dropna()
            add(f"{name} — LONG-SHORT decile spread", 0.5*j["t"] - 0.5*j["b"])

    btc = close[btc_id].reindex(sorted(set().union(*[set(c.index) for c in curves.values()]))).ffill()
    btc_eq = btc / btc.iloc[0]
    curves["BTC buy & hold"] = btc_eq
    yrs = max((btc_eq.index[-1] - btc_eq.index[0]).days / 365.25, 1e-9)
    stats["BTC buy & hold"] = {"total_x": float(btc_eq.iloc[-1]),
                               "cagr": float(btc_eq.iloc[-1] ** (1/yrs) - 1),
                               "sharpe": float("nan"),
                               "maxdd": float((btc_eq/btc_eq.cummax()-1).min()), "n_days": int(len(btc_eq))}

    COL = {"frozen spread — LONG top decile": ("#999", "-"),
           "NFN v1 — LONG top decile": ("#2a6", "-"),
           "NFN v2 — LONG top decile": ("#7bc", "-"),
           "frozen spread — LONG-SHORT decile spread": ("#c44", "--"),
           "NFN v1 — LONG-SHORT decile spread": ("#d90", "--"),
           "NFN v2 — LONG-SHORT decile spread": ("#a4c", "--"),
           "BTC buy & hold": ("#000", ":")}
    fig, ax = plt.subplots(figsize=(13, 7))
    for k, eq in curves.items():
        c, ls = COL.get(k, ("#999", "-"))
        s = stats[k]
        ax.plot(eq.index, eq.to_numpy(), color=c, ls=ls, lw=1.9 if "BTC" not in k else 1.4,
                label=f"{k}  ×{s['total_x']:.1f}  CAGR {s['cagr']*100:.0f}%  DD {s['maxdd']*100:.0f}%")
    ax.set_yscale("log"); ax.grid(alpha=0.25, which="both")
    ax.set_ylabel("cumulative equity (log)"); ax.set_xlabel("")
    ax.set_title("BTC-BEATER — crude 14d books, Binance prices, 10bps/side\n"
                 "solid = long top decile   ·   dashed = 50/50 long-short decile spread (GROSS of funding and borrow)",
                 fontsize=11)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    out = Path("/data/quant/charts"); out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "btcb_equity_long_vs_short.png", dpi=140); plt.close(fig)
    rep = Path("/data/quant/reports")
    (rep / "btcb_equity_curves.json").write_text(json.dumps(
        {"stats": stats, "curves": {k: {str(i.date()): float(v) for i, v in c.items()} for k, c in curves.items()}},
        indent=1, default=str))
    vol.commit()
    return stats


@app.local_entrypoint()
def main():
    fc = equity.spawn()
    print(f"[local] spawned {fc.object_id}", flush=True)
    print(json.dumps(fc.get(), indent=2, default=str))
