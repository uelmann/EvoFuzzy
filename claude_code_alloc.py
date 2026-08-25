"""
CLAUDE CODE — the allocation layer from the PI's SOTA spec, never tested until now.

The spec's section "Algoritmo di Allocazione e Gestione Operativa del Portafoglio"
defines three mechanisms that were NOT implemented in the ablation ladder — every arm
there used plain top-5 equal weight, because that constraint was carried over from
earlier work without noticing the spec says the opposite:

  IV    risk-adjusted weights   w0 = score / sigma_63, renormalised over the top-X
        (the spec explicitly says NOT equal weight)
  HYST  hysteresis buffer       an incumbent is replaced only if a challenger beats
        it by delta_rank, to stop churn from marginal rank flips
  OVL   risk-off overlay        exposure is cut as the realised drawdown approaches a
        guard level, capital moved to cash

They matter because they target exactly where every model arm is worst:
  MaxDD     F 88.9%, B 81.4%  vs MWG 71.1%   -> IV and OVL attack this
  turnover  F 0.66,  B 0.48   vs MWG 0.42    -> HYST attacks this

Applied to BOTH the model arms and the hand rule, on scores already trained and saved,
so nothing is refitted. If the layer improves MWG too, it is a portfolio-construction
win independent of who wins the selection contest — which is the more useful outcome
given that nineteen experiments have failed to beat MWG on selection.

CAUSALITY: the overlay reads the drawdown of the equity curve up to and including
YESTERDAY's close, never today's. Turnover is measured on the final weights, exposure
scaling included, so the cost of de-risking and re-risking is paid.

Data: sota_local_out/*.parquet (date, symbol, score, mwg, fwd1), 2756 OOS days,
sigma_63 recomputed from the canonical panel. 10bps/side.
"""
from __future__ import annotations
import numpy as np, pandas as pd, json, os
from pathlib import Path

REPO = Path(os.path.expanduser("~/Library/Mobile Documents/com~apple~CloudDocs/EvoFuzzy"))
TOP_K, COST, ANN = 5, 10/1e4, 365
ARMS = {"B_revfuz": "sota_ladder_rung_B_revfuz_scores.parquet",
        "F_vqmoe":  "sota_ladder_rung_F_vqmoe_scores.parquet"}

def load():
    base = pd.read_parquet(REPO/"sota_local_out"/ARMS["B_revfuz"])
    base["date"] = pd.to_datetime(base["date"], utc=True)
    d = base[["date","symbol","mwg","fwd1"]].copy()
    for tag, f in ARMS.items():
        s = pd.read_parquet(REPO/"sota_local_out"/f)
        s["date"] = pd.to_datetime(s["date"], utc=True)
        d = d.merge(s[["date","symbol","score"]].rename(columns={"score":tag}),
                    on=["date","symbol"], how="left")
    p = pd.read_parquet(REPO/"data/panel.parquet", columns=["symbol","date","close"])
    p["date"] = pd.to_datetime(p["date"], utc=True)
    cl = p.pivot_table(index="date", columns="symbol", values="close", aggfunc="last").sort_index()
    s63 = cl.pct_change(1).rolling(63).std().stack().rename("std63").reset_index()
    s63.columns = ["date","symbol","std63"]
    d = d.merge(s63, on=["date","symbol"], how="left")
    return d.dropna(subset=["std63"])

def run_book(df, col, iv=False, hyst=0.0, ovl=None):
    """One pass over the OOS grid. Returns net returns, turnover, exposure."""
    dates = np.array(sorted(df["date"].unique()))
    g = {k: v for k, v in df.groupby("date")}
    prev_w = {}                      # symbol -> weight
    held = []                        # incumbent symbols
    eq, peak = 1.0, 1.0
    rets, turns, exps = [], [], []
    for dt in dates:
        b = g[dt]
        sc = dict(zip(b["symbol"], b[col]))
        sd = dict(zip(b["symbol"], b["std63"]))
        fw = dict(zip(b["symbol"], b["fwd1"]))
        order = sorted(sc, key=lambda s: -sc[s])
        # --- HYST: an incumbent survives unless a challenger beats it by delta ---
        if hyst > 0 and held:
            keep = [s for s in held if s in sc]
            cand = [s for s in order if s not in keep]
            while len(keep) > TOP_K:                       # drop the worst incumbents
                keep.remove(min(keep, key=lambda s: sc[s]))
            for c in cand:
                if len(keep) >= TOP_K:
                    worst = min(keep, key=lambda s: sc[s])
                    if sc[c] > sc[worst] + hyst:
                        keep.remove(worst); keep.append(c)
                    else:
                        break
                else:
                    keep.append(c)
            sel = keep[:TOP_K]
        else:
            sel = order[:TOP_K]
        # --- IV: inverse-vol weighting, else equal ---
        if iv:
            raw = np.array([max(sc[s], 1e-6)/max(sd[s], 1e-6) for s in sel])
        else:
            raw = np.ones(len(sel))
        w = raw/raw.sum() if raw.sum() > 0 else np.ones(len(sel))/max(len(sel),1)
        # --- OVL: exposure from YESTERDAY's drawdown (strictly causal) ---
        e = 1.0
        if ovl is not None:
            dd = 1.0 - eq/peak
            lo, hi, floor = ovl
            if dd > lo:
                e = max(floor, 1.0 - (1.0-floor)*min(1.0, (dd-lo)/(hi-lo)))
        w = w*e
        cur = dict(zip(sel, w))
        syms = set(cur) | set(prev_w)
        turns.append(sum(abs(cur.get(s,0.0)-prev_w.get(s,0.0)) for s in syms))
        r = sum(cur[s]*fw.get(s,0.0) for s in cur)
        net = r - turns[-1]*COST
        eq *= (1+net); peak = max(peak, eq)
        rets.append(net); exps.append(e); prev_w = cur; held = sel
    rets = np.asarray(rets)
    yrs = (pd.Timestamp(dates[-1])-pd.Timestamp(dates[0])).days/365
    py = len(rets)/yrs
    eqc = np.cumprod(1+rets); dd = 1-eqc/np.maximum.accumulate(eqc)
    return {"net_sharpe": float(rets.mean()*py/(rets.std(ddof=1)*np.sqrt(py))),
            "cagr": float(eqc[-1]**(1/yrs)-1), "max_dd": float(dd.max()),
            "turnover": float(np.mean(turns)), "mult": float(eqc[-1]),
            "exposure": float(np.mean(exps)), "_r": rets, "_eq": eqc, "_d": dates}

if __name__ == "__main__":
    df = load()
    print(f"[HB] {len(df):,} righe | {df['date'].nunique():,} date "
          f"{df['date'].min().date()} -> {df['date'].max().date()}", flush=True)
    OVL = (0.35, 0.70, 0.30)          # start cutting at 35% DD, floor 30% at 70%
    CONF = [("EW  (attuale)",        dict()),
            ("IV  inv-vol",          dict(iv=True)),
            ("HYST d=0.05",          dict(hyst=0.05)),
            ("OVL risk-off",         dict(ovl=OVL)),
            ("IV+HYST",              dict(iv=True, hyst=0.05)),
            ("IV+HYST+OVL (spec)",   dict(iv=True, hyst=0.05, ovl=OVL))]
    OUT = {}
    for col, name in [("mwg","MWG"), ("B_revfuz","B_revfuz"), ("F_vqmoe","F_vqmoe")]:
        print(f"\n=== {name} ===")
        print(f"{'config':<22}{'netSh':>8}{'CAGR':>10}{'MaxDD':>9}{'turn':>7}{'expo':>7}{'mult':>10}")
        for cname, kw in CONF:
            r = run_book(df, col, **kw); OUT[(name,cname)] = r
            print(f"{cname:<22}{r['net_sharpe']:>8.3f}{r['cagr']:>10.1%}{r['max_dd']:>9.1%}"
                  f"{r['turnover']:>7.2f}{r['exposure']:>7.2f}{r['mult']:>9.1f}x", flush=True)

    # paired stationary block bootstrap, spec-vs-EW within each scorer
    rng = np.random.default_rng(0); n = len(OUT[("MWG","EW  (attuale)")]["_r"]); B, L = 5000, 40
    ix = []
    for _ in range(B):
        o = []
        while len(o) < n:
            st = rng.integers(0,n); ln = rng.geometric(1/L); o.extend(((st+np.arange(ln))%n).tolist())
        ix.append(np.array(o[:n]))
    yrs = (pd.Timestamp(OUT[("MWG","EW  (attuale)")]["_d"][-1])
           - pd.Timestamp(OUT[("MWG","EW  (attuale)")]["_d"][0])).days/365
    py = n/yrs
    sh = lambda x: x.mean()*py/(x.std(ddof=1)*np.sqrt(py))
    print(f"\n{'='*74}\nDELTA APPAIATI: spec completa vs EW, dentro ciascuno scorer")
    boot = {}
    for name in ("MWG","B_revfuz","F_vqmoe"):
        a = OUT[(name,"IV+HYST+OVL (spec)")]["_r"]; b = OUT[(name,"EW  (attuale)")]["_r"]
        dv = np.array([sh(a[i])-sh(b[i]) for i in ix]); lo,hi = np.percentile(dv,[2.5,97.5])
        boot[name] = {"obs": float(sh(a)-sh(b)), "lo": float(lo), "hi": float(hi),
                      "p": float((dv>0).mean())}
        print(f"  {name:<10} Δ={sh(a)-sh(b):+.3f}  CI[{lo:+.3f},{hi:+.3f}]  P(Δ>0)={float((dv>0).mean()):.3f}")
    json.dump({f"{k[0]}|{k[1]}": {a:b for a,b in v.items() if not a.startswith('_')}
               for k,v in OUT.items()} | {"bootstrap": boot},
              open(REPO/"reports/claude_code_alloc.json","w"), indent=2)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(15,6))
    for i,(name,ttl) in enumerate([("MWG","MWG — regola a mano"),("B_revfuz","B_revfuz — miglior modello")]):
        for cname,c in zip(["EW  (attuale)","IV  inv-vol","IV+HYST","IV+HYST+OVL (spec)"],
                           ["#111827","#0891b2","#f59e0b","#059669"]):
            r = OUT[(name,cname)]
            ax[i].plot(r["_d"], r["_eq"], lw=1.5, color=c,
                       label=f"{cname} — Sh {r['net_sharpe']:.2f} | DD {r['max_dd']:.0%} | {r['mult']:.0f}x")
        ax[i].set_yscale("log"); ax[i].set_title(ttl, fontsize=11.5)
        ax[i].legend(loc="upper left", fontsize=8.5); ax[i].grid(alpha=.25, which="both")
        ax[i].set_ylabel("Equity OOS, net 10bps (log)")
    fig.suptitle("Livello di allocazione della spec SOTA — mai testato prima\n"
                 "ponderazione inversa alla vol + isteresi + overlay di risk-off", fontsize=12.5, y=1.02)
    fig.tight_layout(); fig.savefig(REPO/"charts/claude_code_alloc.png", dpi=140, bbox_inches="tight")
    print("\nchart -> charts/claude_code_alloc.png")
