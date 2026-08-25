"""
CLAUDE CODE — MWG replication on the CMC panel.

Replicates the "ROC 30 - Works Best" MWG rule from
`PY_R/Python BT/KuCoin BT - try.ipynb` (cell 16), with three deliberate deltas
requested by the PI:

  1. momentum lags 14 / 28 (notebook used 15 / 30)
  2. NO BTC trend filter (notebook gated the whole book on BTC 30d ROC > 0)
  3. DAILY rebalance (notebook used weekly W-THU endpoints)

Rule, unchanged otherwise:
    tradable  = <10% NaN over the 200d window AND <4 NaN in last 10d
                AND market cap in the top-60 that day AND not a stablecoin
    agg_score = gauss(ret_14) * gauss(ret_28) * gauss(-std_63)
    book      = top 5% of agg_score, equal weight, long only

BACKTEST ONLY. CPU only.
Usage: modal run claude_code_pipeline.py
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
    .pip_install(
        "numpy",
        "pandas==2.2.2",
        "pyarrow",
        "scipy",
        "matplotlib",
    )
    .env({"PYTHONUNBUFFERED": "1"})
)

app = modal.App(APP_NAME, image=image)

PANEL = "/data/quant/btcb/full/panel.parquet"
OUT_DIR = "/data/quant/claude_code"

# ---- strategy parameters (PI-specified) ----------------------------------
LAG_S = 14            # short return lag
LAG_L = 28            # long return lag
STD_WIN = 63          # realised-vol window (21*3, as in the notebook)
TOP_Q = 0.95          # top 5%
MCAP_TOP = 60         # notebook: np.sort(mcap)[-60] -> top-60 by market cap
WINDOW = 200          # notebook: .tail(200) look-back frame
NAN_FRAC = 0.10       # <10% NaN over the window
NAN_RECENT = 4        # <4 NaN in the last 10 days
STABLES = ["USDC", "USDE", "WBTC", "USDT"]
COST_BPS = 10.0       # house convention: ALT_BPS / 10 bps per side
ANN = 365             # crypto trades every day


@app.function(
    volumes={"/data/quant": quant_vol},
    cpu=8.0,
    memory=32768,
    timeout=3600,
)
def run_backtest() -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from scipy.stats import norm as nmr

    out = Path(OUT_DIR)
    out.mkdir(parents=True, exist_ok=True)

    # ---------------- load & pivot -------------------------------------
    print("[HB] reading panel", flush=True)
    panel = pd.read_parquet(PANEL)
    print(f"[HB] panel rows={len(panel):,} cols={list(panel.columns)}", flush=True)

    # the panel schema varies slightly across rebuilds; resolve defensively
    def pick(*names):
        for n in names:
            if n in panel.columns:
                return n
        raise KeyError(f"none of {names} in {list(panel.columns)}")

    c_id = pick("id", "cryptocurrency_id")
    c_date = pick("date", "timestamp")
    c_close = pick("close")
    c_mcap = pick("mcap", "marketCap")
    c_sym = pick("symbol", "currency_symbol")

    panel[c_date] = pd.to_datetime(panel[c_date], utc=True).dt.normalize()
    panel[c_id] = panel[c_id].astype("int64")

    # id -> symbol map (last non-null symbol per id)
    sym_map = panel.groupby(c_id)[c_sym].last().astype(str)

    close = panel.pivot_table(index=c_date, columns=c_id, values=c_close, aggfunc="last")
    mcap = panel.pivot_table(index=c_date, columns=c_id, values=c_mcap, aggfunc="last")
    close = close.sort_index()
    mcap = mcap.reindex(index=close.index, columns=close.columns)

    ids = np.asarray(close.columns)
    symbols = sym_map.reindex(ids).fillna("?").to_numpy()
    T, N = close.shape
    print(f"[HB] pivot T={T} days N={N} ids | {close.index[0].date()} -> {close.index[-1].date()}",
          flush=True)

    px = close.to_numpy(dtype=np.float64)
    mk = mcap.to_numpy(dtype=np.float64)

    # ---------------- vectorised factor inputs --------------------------
    # Identical to the notebook's per-window .tail() arithmetic, but computed
    # once over the whole matrix instead of re-sliced every rebalance date.
    ret_s = close.pct_change(LAG_S).to_numpy(dtype=np.float64)
    ret_l = close.pct_change(LAG_L).to_numpy(dtype=np.float64)
    ret_1 = close.pct_change(1)
    std_63 = ret_1.rolling(STD_WIN).std().to_numpy(dtype=np.float64)
    r1 = ret_1.to_numpy(dtype=np.float64)

    isna = close.isna()
    nan_win = isna.rolling(WINDOW).sum().to_numpy(dtype=np.float64)
    nan_10 = isna.rolling(10).sum().to_numpy(dtype=np.float64)

    # market-cap filter: strictly greater than the MCAP_TOP-th largest that day
    srt = np.sort(mk, axis=1)                      # NaN sort to the end
    cnt = (~np.isnan(mk)).sum(axis=1)
    thr = np.full(T, np.nan)
    ok = cnt >= MCAP_TOP
    thr[ok] = srt[np.arange(T)[ok], (cnt[ok] - MCAP_TOP)]
    mkt_filter = mk > thr[:, None]

    is_stable = np.isin(symbols, STABLES)
    tradable = (
        (nan_win < WINDOW * NAN_FRAC)
        & (nan_10 < NAN_RECENT)
        & mkt_filter
        & ~is_stable[None, :]
    )

    def gauss(v: np.ndarray) -> np.ndarray:
        """Cross-sectional Gaussian CDF transform; NaN-preserving (notebook `gauss`)."""
        out_ = np.full_like(v, np.nan)
        m = ~np.isnan(v)
        if m.sum() < 2:
            return out_
        x = v[m]
        sd = x.std()                     # np.std -> ddof=0, as in the notebook
        out_[m] = nmr.cdf((x - x.mean()) / sd) if sd > 0 else 0.5
        return out_

    # ---------------- daily loop ---------------------------------------
    W = np.zeros((T, N), dtype=np.float64)
    n_held = np.zeros(T, dtype=int)
    n_univ = np.zeros(T, dtype=int)
    start = max(WINDOW, STD_WIN, LAG_L) + 1

    for t in range(start, T):
        tr = tradable[t]
        n_univ[t] = tr.sum()
        if n_univ[t] < 5:
            continue

        idx = np.flatnonzero(tr)
        agg = gauss(ret_s[t, idx]) * gauss(ret_l[t, idx]) * gauss(-std_63[t, idx])
        agg = np.nan_to_num(agg, nan=0.0)   # notebook behaviour, kept verbatim

        q = np.quantile(agg, TOP_Q)
        top = np.flatnonzero(agg >= q)
        if top.size == 0:
            continue

        W[t, idx[top]] = 1.0 / top.size
        n_held[t] = top.size

        if t % 500 == 0:
            print(f"[HB] {close.index[t].date()} univ={n_univ[t]} held={n_held[t]}", flush=True)

    # ---------------- equity --------------------------------------------
    # weights set at t are earned over t -> t+1 (no look-ahead)
    w_prev = np.vstack([np.zeros((1, N)), W[:-1]])
    gross = np.nansum(w_prev * np.nan_to_num(r1, nan=0.0), axis=1)
    turnover = np.abs(W - w_prev).sum(axis=1)
    net = gross - turnover * COST_BPS / 1e4

    idx_dates = close.index
    live = np.zeros(T, dtype=bool)
    live[start + 1:] = True

    eq_g = np.cumprod(1.0 + np.where(live, gross, 0.0))
    eq_n = np.cumprod(1.0 + np.where(live, net, 0.0))

    # BTC buy & hold benchmark (CMC id 1)
    btc_col = int(np.flatnonzero(ids == 1)[0]) if (ids == 1).any() else int(np.flatnonzero(symbols == "BTC")[0])
    btc_r = np.nan_to_num(r1[:, btc_col], nan=0.0)
    eq_b = np.cumprod(1.0 + np.where(live, btc_r, 0.0))

    def stats(r: np.ndarray, eq: np.ndarray) -> dict:
        rr = r[live]
        yrs = live.sum() / ANN
        cagr = eq[-1] ** (1 / yrs) - 1
        vol = rr.std(ddof=1) * np.sqrt(ANN)
        sharpe = (rr.mean() * ANN) / vol if vol > 0 else float("nan")
        dd = 1 - eq / np.maximum.accumulate(eq)
        return {
            "total_return": float(eq[-1] - 1),
            "cagr": float(cagr),
            "vol_ann": float(vol),
            "sharpe": float(sharpe),
            "max_dd": float(dd.max()),
            "hit_rate": float((rr > 0).mean()),
            "years": float(yrs),
        }

    res = {
        "params": {
            "lag_s": LAG_S, "lag_l": LAG_L, "std_win": STD_WIN,
            "top_q": TOP_Q, "mcap_top": MCAP_TOP, "window": WINDOW,
            "cost_bps": COST_BPS, "rebalance": "daily",
            "btc_trend_filter": False, "stables_excluded": STABLES,
        },
        "coverage": {
            "start": str(idx_dates[start + 1].date()),
            "end": str(idx_dates[-1].date()),
            "n_days": int(live.sum()),
            "n_ids": int(N),
            "avg_universe": float(n_univ[live].mean()),
            "avg_holdings": float(n_held[live].mean()),
            "avg_daily_turnover": float(turnover[live].mean()),
        },
        "gross": stats(gross, eq_g),
        "net": stats(net, eq_n),
        "btc_hold": stats(btc_r, eq_b),
    }
    print(json.dumps(res, indent=2), flush=True)

    # ---------------- chart ---------------------------------------------
    d = idx_dates[live]
    fig, ax = plt.subplots(2, 1, figsize=(13, 9), sharex=True,
                           gridspec_kw={"height_ratios": [3, 1]})

    ax[0].plot(d, eq_g[live], lw=1.6, color="#2563eb", label=f"MWG gross (Sharpe {res['gross']['sharpe']:.2f})")
    ax[0].plot(d, eq_n[live], lw=1.6, color="#dc2626", label=f"MWG net {COST_BPS:.0f}bps (Sharpe {res['net']['sharpe']:.2f})")
    ax[0].plot(d, eq_b[live], lw=1.4, color="#6b7280", alpha=.85, label=f"BTC buy&hold (Sharpe {res['btc_hold']['sharpe']:.2f})")
    ax[0].set_yscale("log")
    ax[0].set_ylabel("Equity (log, start = 1)")
    ax[0].set_title(
        f"MWG top-5% long-only — daily rebalance, no BTC trend filter\n"
        f"gauss(ret{LAG_S}) x gauss(ret{LAG_L}) x gauss(-std{STD_WIN})  |  "
        f"{res['coverage']['start']} to {res['coverage']['end']}",
        fontsize=12,
    )
    ax[0].legend(loc="upper left", framealpha=.9)
    ax[0].grid(alpha=.25, which="both")

    dd_g = 1 - eq_g / np.maximum.accumulate(eq_g)
    dd_n = 1 - eq_n / np.maximum.accumulate(eq_n)
    dd_b = 1 - eq_b / np.maximum.accumulate(eq_b)
    ax[1].fill_between(d, -dd_g[live] * 100, 0, color="#2563eb", alpha=.35, label="gross")
    ax[1].plot(d, -dd_n[live] * 100, lw=1.0, color="#dc2626", label="net")
    ax[1].plot(d, -dd_b[live] * 100, lw=1.0, color="#6b7280", alpha=.8, label="BTC")
    ax[1].set_ylabel("Drawdown %")
    ax[1].grid(alpha=.25)
    ax[1].legend(loc="lower left", ncol=3, framealpha=.9)

    fig.tight_layout()
    png_path = out / "mwg_daily_equity.png"
    fig.savefig(png_path, dpi=140)
    plt.close(fig)

    # ---------------- persist -------------------------------------------
    eq_df = pd.DataFrame(
        {"gross": eq_g, "net": eq_n, "btc": eq_b,
         "ret_gross": gross, "ret_net": net,
         "turnover": turnover, "n_held": n_held, "n_univ": n_univ},
        index=idx_dates,
    ).loc[live]
    eq_df.to_parquet(out / "mwg_daily_equity.parquet")
    (out / "mwg_daily_stats.json").write_text(json.dumps(res, indent=2))

    quant_vol.commit()
    print(f"[HB] artifacts -> {OUT_DIR}", flush=True)

    return {"stats": res, "png": png_path.read_bytes()}


@app.local_entrypoint()
def main():
    r = run_backtest.remote()
    stats = r["stats"]

    repo = Path(__file__).resolve().parent
    (repo / "charts").mkdir(exist_ok=True)
    (repo / "reports").mkdir(exist_ok=True)

    png = repo / "charts" / "claude_code_mwg_daily.png"
    png.write_bytes(r["png"])
    js = repo / "reports" / "claude_code_mwg_daily.json"
    js.write_text(json.dumps(stats, indent=2))

    c = stats["coverage"]
    print(f"\n{'=' * 62}")
    print(f"MWG top-5% long-only | daily | no BTC trend filter")
    print(f"{c['start']} -> {c['end']}  ({c['n_days']} days, {stats['gross']['years']:.1f}y)")
    print(f"universe avg {c['avg_universe']:.0f} | holdings avg {c['avg_holdings']:.1f} | "
          f"turnover avg {c['avg_daily_turnover']:.2f}/day")
    print(f"{'=' * 62}")
    print(f"{'':<12}{'CAGR':>10}{'Sharpe':>9}{'Vol':>9}{'MaxDD':>9}{'TotRet':>13}")
    for k in ("gross", "net", "btc_hold"):
        s = stats[k]
        print(f"{k:<12}{s['cagr']:>9.1%}{s['sharpe']:>9.2f}{s['vol_ann']:>9.1%}"
              f"{s['max_dd']:>9.1%}{s['total_return']:>12.1f}x")
    print(f"{'=' * 62}")
    print(f"chart  -> {png}")
    print(f"stats  -> {js}")
