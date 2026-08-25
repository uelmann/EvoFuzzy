"""
CLAUDE CODE — frozen protocol + baseline bar for the rule-learning system.

This file does TWO things, and they must stay in the same file so they can never
drift apart:

  (A) It defines the PROTOCOL (universe, features, label, rebalance grid) and
      emits `dataset.parquet` — the ML-ready table the rule learner trains on.
  (B) It runs the hand-written MWG rule on that exact protocol, producing the
      performance bar the learner has to beat, plus reference bounds
      (oracle / random / equal-weight universe) that say how much room exists.

Protocol (PI-specified):
    universe   = top 50 by market cap, point-in-time, stablecoins/pegs removed
    features   = ret_14, ret_28, std_63   (daily closes, sampled at endpoints)
    membership = cross-sectional Gaussian CDF per date  (notebook `gauss`)
    baseline   = gauss(ret14) * gauss(ret28) * gauss(-std63), top 5%, equal weight
    rebalance  = weekly (W-THU)
    label      = forward return to the next rebalance date; top-5% flag

BACKTEST ONLY. CPU only.
Usage: modal run claude_code_baseline.py
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

APP_NAME = "claude-code"
VOL_Q = "quant-baseline"

quant_vol = modal.Volume.from_name(VOL_Q, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy", "pandas==2.2.2", "pyarrow", "scipy", "matplotlib")
    .env({"PYTHONUNBUFFERED": "1"})
)

app = modal.App(APP_NAME, image=image)

PANEL = "/data/quant/btcb/full/panel.parquet"
OUT_DIR = "/data/quant/claude_code"

# ---- protocol constants --------------------------------------------------
LAG_S, LAG_L, STD_WIN = 14, 28, 63
MCAP_TOP = 50                 # PI: top 50 by market cap
WINDOW = 200                  # notebook look-back frame for the NaN hygiene test
NAN_FRAC, NAN_RECENT = 0.10, 4
COST_BPS = 10.0
USABLE_FROM = "2017-09-30"    # btcb/constants.py:142

# Stablecoins / pegs / wrapped duplicates.
# This matters more than it looks: gauss(-std63) rewards the LOWEST volatility
# in the cross-section, and a stablecoin is by construction the lowest-volatility
# asset in any universe. The notebook excluded 4 names because its KuCoin
# universe was mostly alts; a CMC top-50 universe is full of pegs.
STABLES = [
    "USDT", "USDC", "USDE", "USDS", "DAI", "BUSD", "TUSD", "FDUSD", "USDD",
    "PYUSD", "USDP", "GUSD", "LUSD", "FRAX", "SUSD", "USDX", "EURT", "EURS",
    "STETH", "WBTC", "WETH", "WEETH", "WSTETH", "CBBTC", "RETH", "SOLVBTC",
    "BSC-USD", "USDT0", "USD1", "RLUSD", "BUIDL", "USDF", "USDG", "XAUT", "PAXG",
]
PEG_STD_FLOOR = 0.002   # daily std below 0.2% => a peg, not a tradable alt

ANN_DAYS = 365


@app.function(volumes={"/data/quant": quant_vol}, cpu=8.0, memory=32768, timeout=5400)
def build_and_run() -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from scipy.stats import norm as nmr

    out = Path(OUT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    # ---------------- load & pivot -------------------------------------
    print("[HB] reading panel", flush=True)
    panel = pd.read_parquet(PANEL)

    def pick(*names):
        for n in names:
            if n in panel.columns:
                return n
        raise KeyError(f"none of {names} in {list(panel.columns)}")

    c_id, c_date = pick("id", "cryptocurrency_id"), pick("date", "timestamp")
    c_close, c_mcap, c_sym = pick("close"), pick("mcap", "marketCap"), pick("symbol", "currency_symbol")

    panel[c_date] = pd.to_datetime(panel[c_date], utc=True).dt.normalize()
    panel[c_id] = panel[c_id].astype("int64")
    sym_map = panel.groupby(c_id)[c_sym].last().astype(str)

    close = panel.pivot_table(index=c_date, columns=c_id, values=c_close, aggfunc="last").sort_index()
    mcap = panel.pivot_table(index=c_date, columns=c_id, values=c_mcap, aggfunc="last")
    mcap = mcap.reindex(index=close.index, columns=close.columns)

    ids = np.asarray(close.columns)
    symbols = sym_map.reindex(ids).fillna("?").astype(str).to_numpy()
    T, N = close.shape
    print(f"[HB] T={T} N={N} | {close.index[0].date()} -> {close.index[-1].date()}", flush=True)

    mk = mcap.to_numpy(dtype=np.float64)
    ret_s = close.pct_change(LAG_S).to_numpy(dtype=np.float64)
    ret_l = close.pct_change(LAG_L).to_numpy(dtype=np.float64)
    ret_1 = close.pct_change(1)
    std_63 = ret_1.rolling(STD_WIN).std().to_numpy(dtype=np.float64)
    px = close.to_numpy(dtype=np.float64)

    isna = close.isna()
    nan_win = isna.rolling(WINDOW).sum().to_numpy(dtype=np.float64)
    nan_10 = isna.rolling(10).sum().to_numpy(dtype=np.float64)

    # ---- point-in-time top-N by market cap ----------------------------
    srt = np.sort(mk, axis=1)
    cnt = (~np.isnan(mk)).sum(axis=1)
    thr = np.full(T, np.nan)
    ok = cnt >= MCAP_TOP
    thr[ok] = srt[np.arange(T)[ok], cnt[ok] - MCAP_TOP]
    mkt_filter = mk > thr[:, None]

    is_stable_sym = np.isin(symbols, STABLES)
    is_peg = std_63 < PEG_STD_FLOOR            # time-varying: catches unlisted pegs

    tradable = (
        (nan_win < WINDOW * NAN_FRAC)
        & (nan_10 < NAN_RECENT)
        & mkt_filter
        & ~is_stable_sym[None, :]
        & ~is_peg
        & ~np.isnan(ret_s) & ~np.isnan(ret_l) & ~np.isnan(std_63)
    )
    n_peg_excl = int((mkt_filter & ~is_stable_sym[None, :] & is_peg).sum())
    print(f"[HB] peg-guard removed {n_peg_excl:,} asset-days beyond the symbol list", flush=True)

    def gauss(v: np.ndarray) -> np.ndarray:
        """Cross-sectional Gaussian CDF (notebook `gauss`, ddof=0)."""
        o = np.full_like(v, np.nan)
        m = ~np.isnan(v)
        if m.sum() < 2:
            return o
        x = v[m]
        sd = x.std()
        o[m] = nmr.cdf((x - x.mean()) / sd) if sd > 0 else 0.5
        return o

    # ---------------- rebalance grids ----------------------------------
    dates = close.index
    start = max(WINDOW, STD_WIN, LAG_L) + 1
    # Take the integer POSITION of the last trading day in each W-THU week.
    # Comparing dates directly fails silently here: `dates` is tz-aware UTC and
    # `.values` demotes to naive datetime64, so `isin` matches nothing.
    wk_pos = (pd.Series(np.arange(T), index=dates)
              .resample("W-THU").max().dropna().astype(int).to_numpy())
    GRIDS = {
        "weekly": wk_pos[wk_pos >= start],
        "daily": np.arange(start, T),
    }
    for k, v in GRIDS.items():
        print(f"[HB] grid {k}: {len(v)} rebalance points", flush=True)
        if len(v) < 10:
            raise RuntimeError(f"grid {k} has only {len(v)} points — check the rebalance calendar")

    # ---------------- book construction --------------------------------
    def run_book(grid, scorer, top_q=0.95, fixed_k=None, from_date=None):
        """Long-only equal-weight book over `grid`. `scorer(t, idx) -> score`."""
        g = grid if from_date is None else grid[dates[grid] >= pd.Timestamp(from_date, tz="UTC")]
        if len(g) < 10:
            print(f"[HB] WARN book skipped: only {len(g)} rebalance points", flush=True)
            return None
        w_prev = np.zeros(N)
        rets, turns, held, univ = [], [], [], []
        for a, b in zip(g[:-1], g[1:]):
            tr = tradable[a]
            idx = np.flatnonzero(tr)
            w = np.zeros(N)
            if idx.size >= 5:
                s = np.nan_to_num(scorer(a, b, idx), nan=0.0)
                if fixed_k is not None:
                    top = np.argsort(s)[-min(fixed_k, s.size):]
                else:
                    top = np.flatnonzero(s >= np.quantile(s, top_q))
                if top.size:
                    w[idx[top]] = 1.0 / top.size
            # w is formed from information available at `a` and earns the return
            # a -> b in THIS same step. Using w_prev here would silently lag the
            # whole book by one rebalance period.
            r = px[b, :] / px[a, :] - 1.0
            rets.append(float(np.nansum(w * np.nan_to_num(r, nan=0.0))))
            turns.append(float(np.abs(w - w_prev).sum()))
            held.append(int((w > 0).sum()))
            univ.append(int(idx.size))
            w_prev = w
        rets = np.asarray(rets)
        turns = np.asarray(turns)
        net = rets - turns * COST_BPS / 1e4
        d = dates[g[1:]]
        yrs = (d[-1] - d[0]).days / ANN_DAYS
        per_yr = len(rets) / yrs

        def st(r):
            eq = np.cumprod(1 + r)
            vol = r.std(ddof=1) * np.sqrt(per_yr)
            dd = 1 - eq / np.maximum.accumulate(eq)
            return {
                "cagr": float(eq[-1] ** (1 / yrs) - 1), "sharpe": float(r.mean() * per_yr / vol) if vol > 0 else float("nan"),
                "vol_ann": float(vol), "max_dd": float(dd.max()), "total_mult": float(eq[-1]),
                "hit_rate": float((r > 0).mean()),
            }

        return {
            "gross": st(rets), "net": st(net),
            "avg_holdings": float(np.mean(held)), "avg_universe": float(np.mean(univ)),
            "avg_turnover": float(turns.mean()), "n_rebal": int(len(rets)),
            "start": str(d[0].date()), "end": str(d[-1].date()), "years": float(yrs),
            "_eq_net": np.cumprod(1 + net), "_eq_gross": np.cumprod(1 + rets), "_dates": d,
        }

    def mwg(a, b, idx):
        return gauss(ret_s[a, idx]) * gauss(ret_l[a, idx]) * gauss(-std_63[a, idx])

    def oracle(a, b, idx):
        return px[b, idx] / px[a, idx] - 1.0          # perfect foresight

    def rand_score(a, b, idx):
        return rng.random(idx.size)

    def ew(a, b, idx):
        return np.ones(idx.size)                       # equal-weight whole universe

    # ---------------- baseline grid ------------------------------------
    VARIANTS = [
        ("BASELINE weekly top5%",       "weekly", dict(top_q=0.95), None),
        ("weekly top5% from2017-09",    "weekly", dict(top_q=0.95), USABLE_FROM),
        ("weekly top10%",               "weekly", dict(top_q=0.90), None),
        ("weekly top10% from2017-09",   "weekly", dict(top_q=0.90), USABLE_FROM),
        ("weekly fixed k=5",            "weekly", dict(fixed_k=5), None),
        ("weekly fixed k=10",           "weekly", dict(fixed_k=10), None),
        ("daily top5%",                 "daily",  dict(top_q=0.95), None),
    ]
    results = {}
    for name, gk, kw, fd in VARIANTS:
        r = run_book(GRIDS[gk], mwg, from_date=fd, **kw)
        if r:
            results[name] = r
            print(f"[HB] {name:<30} netSharpe {r['net']['sharpe']:.2f} "
                  f"CAGR {r['net']['cagr']:.1%} DD {r['net']['max_dd']:.1%} "
                  f"held {r['avg_holdings']:.1f}", flush=True)

    # ---------------- reference bounds on the BASELINE protocol --------
    bounds = {}
    bounds["ORACLE top5% (perfect foresight)"] = run_book(GRIDS["weekly"], oracle, top_q=0.95)
    bounds["EW universe (top50 equal weight)"] = run_book(GRIDS["weekly"], ew, top_q=0.0)
    rnd = [r for r in (run_book(GRIDS["weekly"], rand_score, top_q=0.95) for _ in range(20)) if r]
    if not rnd:
        raise RuntimeError("random-baseline books all empty — rebalance grid is broken")
    bounds["RANDOM top5% (20 seeds, mean)"] = {
        "net": {k: float(np.mean([r["net"][k] for r in rnd])) for k in rnd[0]["net"]},
        "gross": {k: float(np.mean([r["gross"][k] for r in rnd])) for k in rnd[0]["gross"]},
        "avg_holdings": float(np.mean([r["avg_holdings"] for r in rnd])),
        "avg_universe": float(np.mean([r["avg_universe"] for r in rnd])),
        "avg_turnover": float(np.mean([r["avg_turnover"] for r in rnd])),
        "n_rebal": rnd[0]["n_rebal"], "start": rnd[0]["start"], "end": rnd[0]["end"],
        "years": rnd[0]["years"],
        "_sharpe_sd": float(np.std([r["net"]["sharpe"] for r in rnd], ddof=1)),
    }
    for k, v in bounds.items():
        if v:
            print(f"[HB] {k:<36} netSharpe {v['net']['sharpe']:.2f} CAGR {v['net']['cagr']:.1%}", flush=True)

    # ---------------- ML-ready dataset (the frozen protocol) -----------
    print("[HB] building dataset.parquet", flush=True)
    grid = GRIDS["weekly"]
    rows = []
    for a, b in zip(grid[:-1], grid[1:]):
        idx = np.flatnonzero(tradable[a])
        if idx.size < 5:
            continue
        fwd = px[b, idx] / px[a, idx] - 1.0
        rk = pd.Series(fwd).rank(pct=True).to_numpy()
        rows.append(pd.DataFrame({
            "date": dates[a], "next_date": dates[b],
            "id": ids[idx], "symbol": symbols[idx], "mcap": mk[a, idx],
            "ret14": ret_s[a, idx], "ret28": ret_l[a, idx], "std63": std_63[a, idx],
            "mu_ret14": gauss(ret_s[a, idx]), "mu_ret28": gauss(ret_l[a, idx]),
            "mu_std63_inv": gauss(-std_63[a, idx]),
            "fwd_ret": fwd, "fwd_rank": rk,
            "is_top5": (rk >= 0.95).astype(np.int8), "is_top10": (rk >= 0.90).astype(np.int8),
        }))
    ds = pd.concat(rows, ignore_index=True)
    ds.to_parquet(out / "dataset.parquet", index=False)
    print(f"[HB] dataset rows={len(ds):,} dates={ds['date'].nunique():,} "
          f"assets={ds['id'].nunique():,} pos_rate={ds['is_top5'].mean():.3f}", flush=True)

    # ---------------- chart ---------------------------------------------
    fig, ax = plt.subplots(figsize=(13, 7))
    order = ["BASELINE weekly top5%", "weekly top10%", "weekly fixed k=10", "daily top5%"]
    colors = ["#dc2626", "#2563eb", "#059669", "#9333ea"]
    for nm, c in zip(order, colors):
        if nm in results:
            r = results[nm]
            ax.plot(r["_dates"], r["_eq_net"], lw=1.5, color=c,
                    label=f"{nm} — net Sharpe {r['net']['sharpe']:.2f}")
    ob = bounds["ORACLE top5% (perfect foresight)"]
    ew_b = bounds["EW universe (top50 equal weight)"]
    ax.plot(ob["_dates"], ob["_eq_net"], lw=1.2, color="#f59e0b", ls="--",
            label=f"ORACLE (ceiling) — Sharpe {ob['net']['sharpe']:.2f}")
    ax.plot(ew_b["_dates"], ew_b["_eq_net"], lw=1.2, color="#6b7280",
            label=f"EW universe (floor) — Sharpe {ew_b['net']['sharpe']:.2f}")
    ax.set_yscale("log")
    ax.set_ylabel("Equity, net of 10bps (log, start = 1)")
    ax.set_title("Frozen protocol — MWG baseline vs reference bounds\n"
                 "top-50 mcap PIT, pegs removed, weekly W-THU, long only", fontsize=12)
    ax.legend(loc="upper left", fontsize=8.5, framealpha=.9)
    ax.grid(alpha=.25, which="both")
    fig.tight_layout()
    png = out / "baseline_bar.png"
    fig.savefig(png, dpi=140)
    plt.close(fig)

    def clean(d):
        return {k: v for k, v in d.items() if not k.startswith("_")} if isinstance(d, dict) else d

    payload = {
        "protocol": {
            "mcap_top": MCAP_TOP, "lags": [LAG_S, LAG_L], "std_win": STD_WIN,
            "rebalance": "W-THU weekly", "cost_bps": COST_BPS,
            "peg_std_floor": PEG_STD_FLOOR, "n_stable_symbols": len(STABLES),
            "peg_guard_asset_days_removed": n_peg_excl,
        },
        "dataset": {
            "rows": int(len(ds)), "dates": int(ds["date"].nunique()),
            "assets": int(ds["id"].nunique()),
            "avg_universe_per_date": float(ds.groupby("date").size().mean()),
            "avg_positives_per_date": float(ds.groupby("date")["is_top5"].sum().mean()),
        },
        "variants": {k: clean(v) for k, v in results.items()},
        "bounds": {k: clean(v) for k, v in bounds.items() if v},
    }
    (out / "baseline_bar.json").write_text(json.dumps(payload, indent=2))
    quant_vol.commit()
    return {"payload": payload, "png": png.read_bytes()}


@app.local_entrypoint()
def main():
    r = build_and_run.remote()
    p = r["payload"]
    repo = Path(__file__).resolve().parent
    (repo / "charts").mkdir(exist_ok=True)
    (repo / "reports").mkdir(exist_ok=True)
    (repo / "charts" / "claude_code_baseline.png").write_bytes(r["png"])
    (repo / "reports" / "claude_code_baseline.json").write_text(json.dumps(p, indent=2))

    print(f"\n{'=' * 88}")
    print("FROZEN PROTOCOL — top-50 mcap PIT | pegs removed | weekly W-THU | long only | 10bps")
    d = p["dataset"]
    print(f"dataset: {d['rows']:,} rows | {d['dates']:,} weeks | {d['assets']:,} assets | "
          f"universe {d['avg_universe_per_date']:.1f}/wk | positives {d['avg_positives_per_date']:.1f}/wk")
    print(f"{'=' * 88}")
    print(f"{'':<38}{'netSharpe':>10}{'netCAGR':>10}{'MaxDD':>9}{'held':>7}{'turn':>7}")
    for k, v in p["variants"].items():
        print(f"{k:<38}{v['net']['sharpe']:>10.2f}{v['net']['cagr']:>10.1%}"
              f"{v['net']['max_dd']:>9.1%}{v['avg_holdings']:>7.1f}{v['avg_turnover']:>7.2f}")
    print("-" * 88)
    for k, v in p["bounds"].items():
        print(f"{k:<38}{v['net']['sharpe']:>10.2f}{v['net']['cagr']:>10.1%}"
              f"{v['net'].get('max_dd', float('nan')):>9.1%}{v['avg_holdings']:>7.1f}{v['avg_turnover']:>7.2f}")
    print(f"{'=' * 88}")
