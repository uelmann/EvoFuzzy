"""
CLAUDE CODE — the PI's configuration: per-asset only, no cross-section anywhere.

Everything tried so far shared ONE assumption that was never questioned: inputs are
cross-sectionally z-scored per date. All thirteen experiments had it. This run removes it.

  gauss is applied as a TEMPORAL membership — each feature against ITS OWN trailing
  history, not against the other assets;
  attention runs over TIME within one asset, not across assets;
  there is NO cross-sectional normalisation anywhere in the model.

The ranking still works because it happens OUTSIDE the network: the model emits a score
per asset and argsort takes the top 5. The model never needs to see the cross-section.

What this buys: the ABSOLUTE state. "BTC's momentum is high" instead of "BTC's momentum
is high relative to a possibly weak field" — two different statements, and cross-sectional
z-scoring erases the first.

What it risks, stated up front: on a day when all 40 assets have high momentum, the model
scores them all high and the within-day ordering is decided by tiny differences. The
cross-sectional z guaranteed a clean spread every single day; this does not.

CRITICAL DIFFERENCE FROM THE FAILED AXIAL RUN: time HAS AN ORDER. Assets are exchangeable
and features are not ordered, so no positional encoding was correct there — and the axial
model additionally shared one embedding across feature tokens with no identity, so it
could not tell ret14 from std63. Here the time axis is genuinely sequential and gets a
LEARNED POSITIONAL EMBEDDING. That was the actual bug in the axial run, not the idea.

  mlp        control, the current best: pointwise, cross-sectional channels, 2,369 params
  tempattn   L=12 timesteps at 5-day spacing (0,5,...,55), temporal gaussian membership,
             attention over TIME with learned positions, mean-pool, head. No cross-section.

Tail control on the temporal stream: sign(a)*log1p(|a|) before the rolling statistics,
because raw crypto returns broke a mean by a factor of 20,000 in an earlier run.

BACKTEST ONLY. CPU only.
"""

from __future__ import annotations
import json
from pathlib import Path
import modal

APP_NAME, VOL_Q = "claude-code", "quant-baseline"
quant_vol = modal.Volume.from_name(VOL_Q, create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("numpy", "pandas==2.2.2", "pyarrow", "scipy", "matplotlib", "torch==2.4.1")
         .env({"PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "8"}))
app = modal.App(APP_NAME, image=image)

PANEL, OUT_DIR = "/data/quant/btcb/full/panel.parquet", "/data/quant/claude_code"
LAG_S, LAG_L, STD_WIN = 14, 28, 63
MCAP_TOP, WINDOW, NAN_FRAC, NAN_RECENT, PEG = 50, 200, 0.10, 4, 0.002
STABLES = ["USDT","USDC","USDE","USDS","DAI","BUSD","TUSD","FDUSD","USDD","PYUSD","USDP",
           "GUSD","LUSD","FRAX","SUSD","USDX","EURT","EURS","STETH","WBTC","WETH","WEETH",
           "WSTETH","CBBTC","RETH","SOLVBTC","BSC-USD","USDT0","USD1","RLUSD","BUIDL",
           "USDF","USDG","XAUT","PAXG"]
TOP_K, COST_BPS, LABEL_H = 5, 10.0, 3
BURN, RETRAIN, EMBARGO, HOLD = 1456, 182, 5, 260
D_MODEL, N_HEADS, N_BLOCKS, D_FF, DROPOUT = 16, 2, 2, 32, 0.20
EPOCHS, LR, WD, CLIP, BATCH = 50, 1e-3, 1e-4, 1.0, 128
SEEDS, PATIENCE = (42, 43, 44), 12
TWIN = 252
TSTEPS, TGAP = 12, 5              # 12 timesteps at 5-day spacing -> 55 days of history
ARMS = ("mlp", "tempattn")


@app.function(volumes={"/data/quant": quant_vol}, cpu=16.0, memory=65536, timeout=28800)
def run() -> dict:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np, pandas as pd, torch, time as _t
    import torch.nn as nn, torch.nn.functional as F
    from scipy.stats import norm as nmr
    torch.set_num_threads(8)
    out = Path(OUT_DIR); out.mkdir(parents=True, exist_ok=True)

    panel = pd.read_parquet(PANEL)
    pk = lambda *n: next(c for c in n if c in panel.columns)
    ci, cd, cc, cm, cs = pk("id"), pk("date"), pk("close"), pk("mcap","marketCap"), pk("symbol")
    panel[cd] = pd.to_datetime(panel[cd], utc=True).dt.normalize()
    panel[ci] = panel[ci].astype("int64")
    smap = panel.groupby(ci)[cs].last().astype(str)
    close = panel.pivot_table(index=cd, columns=ci, values=cc, aggfunc="last").sort_index()
    mcap = panel.pivot_table(index=cd, columns=ci, values=cm, aggfunc="last").reindex(
        index=close.index, columns=close.columns)
    ids = np.asarray(close.columns); symbols = smap.reindex(ids).fillna("?").astype(str).to_numpy()
    T, N = close.shape; px, mk = close.to_numpy(np.float64), mcap.to_numpy(np.float64)

    F14 = close.pct_change(LAG_S); F28 = close.pct_change(LAG_L)
    F63 = close.pct_change(1).rolling(STD_WIN).std()
    FEAT = [F14.to_numpy(np.float64), F28.to_numpy(np.float64), F63.to_numpy(np.float64)]
    NF = 3

    # ---- TEMPORAL GAUSSIAN MEMBERSHIP: each feature against its OWN history ----
    TG = []
    for Fdf in (F14, F28, F63):
        u = np.sign(Fdf) * np.log1p(np.abs(Fdf))
        m = u.rolling(TWIN, min_periods=63).mean().shift(1)
        s = u.rolling(TWIN, min_periods=63).std().shift(1)
        z = np.clip(((u - m) / s.replace(0, np.nan)).to_numpy(np.float64), -5, 5)
        TG.append((z, nmr.cdf(z)))          # (z temporale, membership gaussiana temporale)
    print(f"[HB] temporal gaussian memberships built, {TSTEPS} steps @ {TGAP}d "
          f"= {TSTEPS*TGAP-TGAP} days of history", flush=True)

    isna = close.isna()
    nw = isna.rolling(WINDOW).sum().to_numpy(np.float64); n10 = isna.rolling(10).sum().to_numpy(np.float64)
    srt = np.sort(mk, 1); cnt = (~np.isnan(mk)).sum(1); thr = np.full(T, np.nan); ok = cnt >= MCAP_TOP
    thr[ok] = srt[np.arange(T)[ok], cnt[ok]-MCAP_TOP]
    tr_ok = ((nw < WINDOW*NAN_FRAC) & (n10 < NAN_RECENT) & (mk > thr[:,None])
             & ~np.isin(symbols, STABLES)[None,:] & ~(FEAT[2] < PEG))
    for f in FEAT: tr_ok &= ~np.isnan(f)
    for z_, _h in TG: tr_ok &= ~np.isnan(z_)

    start = max(WINDOW, STD_WIN, LAG_L, TWIN) + TSTEPS*TGAP + 1
    grid = np.arange(start, T-LABEL_H); grid = grid[tr_ok[grid].sum(1) >= 10]
    D = len(grid); NMAX = int(tr_ok[grid].sum(1).max()); dates = close.index[grid]
    print(f"[HB] grid {D} dates {dates[0].date()} -> {dates[-1].date()} | Nmax={NMAX}", flush=True)

    XC = np.zeros((D, NMAX, NF*2), np.float32)              # cross-sectional (control arm)
    XT = np.zeros((D, NMAX, TSTEPS, NF*2), np.float32)      # per-asset temporal sequence
    VALID = np.zeros((D, NMAX), bool); FWD1 = np.zeros((D, NMAX), np.float32)
    REL = np.zeros((D, NMAX), np.int64); SYM = np.full((D, NMAX), "", dtype=object)
    MWG = np.full((D, NMAX), np.nan)
    for j, t in enumerate(grid):
        idx = np.flatnonzero(tr_ok[t]); n = len(idx); gm = []
        for k in range(NF):
            a = FEAT[k][t, idx]; sd = a.std()
            z = np.clip((a-a.mean())/sd, -5, 5) if sd > 0 else np.zeros_like(a)
            hi = nmr.cdf(z); XC[j,:n,2*k] = z; XC[j,:n,2*k+1] = hi; gm.append(hi)
            for li in range(TSTEPS):                        # newest first
                tt = t - li*TGAP
                XT[j,:n,li,2*k] = TG[k][0][tt, idx]
                XT[j,:n,li,2*k+1] = TG[k][1][tt, idx]
        VALID[j,:n] = True
        r = np.nan_to_num(px[t+LABEL_H, idx]/px[t, idx]-1.0, nan=0.0)
        FWD1[j,:n] = np.nan_to_num(px[t+1, idx]/px[t, idx]-1.0, nan=0.0).astype(np.float32)
        REL[j,:n] = np.clip(np.floor(pd.Series(r).rank(pct=True).to_numpy()*5), 0, 4).astype(np.int64)
        SYM[j,:n] = symbols[idx]; MWG[j,:n] = gm[0]*gm[1]*(1-gm[2])
        if j % 800 == 0: print(f"[HB] build {j}/{D}", flush=True)

    XCt, XTt = torch.from_numpy(XC), torch.from_numpy(XT)
    Vt = torch.from_numpy(VALID); Rt = torch.from_numpy(REL)
    Gt = torch.from_numpy(((2.0**REL-1.0)*VALID).astype(np.float32)); NEG = -1e9

    def ndcg(s, rel, v, k=TOP_K):
        s, r = s[v], rel[v]
        if s.size == 0: return 0.0
        g = 2.0**r-1.0; d = 1.0/np.log2(np.arange(2, s.size+2))
        i = (np.sort(g)[::-1][:k]*d[:k]).sum()
        return float((g[np.argsort(-s)][:k]*d[:k]).sum()/i) if i > 0 else 0.0

    class FFN(nn.Module):
        def __init__(s):
            super().__init__(); s.ln = nn.LayerNorm(D_MODEL)
            s.f = nn.Sequential(nn.Linear(D_MODEL, D_FF), nn.GELU(),
                                nn.Dropout(DROPOUT), nn.Linear(D_FF, D_MODEL))
            s.do = nn.Dropout(DROPOUT)
        def forward(s, h): return h + s.do(s.f(s.ln(h)))

    class TAttn(nn.Module):
        """Attention over TIME inside one asset. Time is ordered -> positions matter."""
        def __init__(s):
            super().__init__(); s.ln = nn.LayerNorm(D_MODEL)
            s.a = nn.MultiheadAttention(D_MODEL, N_HEADS, dropout=DROPOUT, batch_first=True)
            s.do = nn.Dropout(DROPOUT); s.ent = None
        def forward(s, h, collect=False):
            q = s.ln(h)
            o, w = s.a(q, q, q, need_weights=collect, average_attn_weights=True)
            if collect and w is not None:
                p = w.clamp_min(1e-9); s.ent = float((-(p*p.log()).sum(-1)).mean())
            return h + s.do(o)

    class MLP(nn.Module):
        def __init__(s):
            super().__init__(); s.inp = nn.Linear(NF*2, D_MODEL)
            s.bl = nn.ModuleList([FFN() for _ in range(N_BLOCKS)])
            s.ln = nn.LayerNorm(D_MODEL); s.head = nn.Linear(D_MODEL, 1)
        def forward(s, xc, xt, valid, collect=False):
            h = s.inp(xc)
            for b in s.bl: h = b(h)
            return s.head(s.ln(h)).squeeze(-1).masked_fill(~valid, NEG)

    class TempAttn(nn.Module):
        def __init__(s):
            super().__init__(); s.inp = nn.Linear(NF*2, D_MODEL)
            s.pos = nn.Parameter(torch.randn(1, TSTEPS, D_MODEL) * 0.02)   # TIME IS ORDERED
            s.at = nn.ModuleList([TAttn() for _ in range(N_BLOCKS)])
            s.ff = nn.ModuleList([FFN() for _ in range(N_BLOCKS)])
            s.ln = nn.LayerNorm(D_MODEL); s.head = nn.Linear(D_MODEL, 1)
        def forward(s, xc, xt, valid, collect=False):
            B, Na, L, C = xt.shape
            h = s.inp(xt).reshape(B*Na, L, D_MODEL) + s.pos
            for a_, f_ in zip(s.at, s.ff): h = f_(a_(h, collect))
            z = h.mean(1).reshape(B, Na, D_MODEL)          # pool over time
            return s.head(s.ln(z)).squeeze(-1).masked_fill(~valid, NEG)

    NET = {"mlp": MLP, "tempattn": TempAttn}
    for a in ARMS:
        print(f"[HB] params[{a}] = {sum(p.numel() for p in NET[a]().parameters()):,}", flush=True)

    def lam(s, gain, rel, v, k=TOP_K):
        B, Nn = s.shape; vf = v.float(); gain = gain*vf
        ide = torch.sort(gain, 1, descending=True).values
        da = 1.0/torch.log2(torch.arange(2, Nn+2, dtype=torch.float32))
        idcg = (ide[:,:k]*da[:k]).sum(1).clamp_min(1e-9)
        rk = torch.argsort(torch.argsort(-s, 1), 1).float()
        di = torch.where(rk < k, 1.0/torch.log2(rk+2.0), torch.zeros_like(rk))*vf
        dn = ((gain.unsqueeze(2)-gain.unsqueeze(1))*(di.unsqueeze(2)-di.unsqueeze(1))).abs()/idcg.view(B,1,1)
        pos = (rel.unsqueeze(2) > rel.unsqueeze(1)) & v.unsqueeze(2) & v.unsqueeze(1)
        npz = pos.sum()
        if npz == 0: return s.sum()*0.0
        return (F.softplus(-(s.unsqueeze(2)-s.unsqueeze(1)))*dn*pos.float()).sum()/npz

    @torch.no_grad()
    def sc_idx(m, idx, bs=64):
        m.eval()
        return (np.concatenate([m(XCt[idx[i:i+bs]], XTt[idx[i:i+bs]], Vt[idx[i:i+bs]]).numpy()
                                for i in range(0, len(idx), bs)])
                if len(idx) else np.zeros((0, NMAX), np.float32))

    def hlw(sc, idx):
        return float(np.mean([np.log1p(max(float(np.mean(
            FWD1[d][np.argsort(-np.where(VALID[d], sc[j], -1e9))[:TOP_K]])), -0.95))
            for j, d in enumerate(idx)]))

    def train(tr, ho, seed, arm):
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        m = NET[arm](); opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR/20)
        bs_ = BATCH if arm == "mlp" else 24
        best, bad = -1e9, 0
        bsd = {k: t.detach().clone() for k, t in m.state_dict().items()}
        for ep in range(EPOCHS):
            m.train(); perm = rng.permutation(tr)
            for i in range(0, len(perm), bs_):
                c = perm[i:i+bs_]; opt.zero_grad()
                l = lam(m(XCt[c], XTt[c], Vt[c]), Gt[c], Rt[c], Vt[c])
                if torch.isfinite(l) and l.requires_grad:
                    l.backward(); nn.utils.clip_grad_norm_(m.parameters(), CLIP); opt.step()
            sch.step()
            v = hlw(sc_idx(m, ho), ho)
            if v > best:
                best, bad = v, 0
                bsd = {k: t.detach().clone() for k, t in m.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE: break
        m.load_state_dict(bsd)
        e = float("nan")
        if arm == "tempattn":
            with torch.no_grad():
                m.eval(); m(XCt[ho[:16]], XTt[ho[:16]], Vt[ho[:16]], collect=True)
            es_ = [a_.ent for a_ in m.at if a_.ent is not None]
            e = float(np.mean(es_)) if es_ else float("nan")
        return m, best, e

    folds, t = [], BURN
    while t+EMBARGO < D:
        te = min(t+RETRAIN, D); folds.append((t, t+EMBARGO, te)); t = te
    S, ENT = {}, {}
    for arm in ARMS:
        print(f"[HB] === ARM {arm} ===", flush=True)
        sc, es = {}, []
        for fi, (a1, b0, b1) in enumerate(folds):
            t0 = _t.time(); ta = np.arange(0, a1)
            ho, tr = ta[-HOLD:], ta[:-HOLD-EMBARGO]; te = np.arange(b0, b1)
            if len(tr) < 300 or len(te) == 0: continue
            bs, rk = [], []
            for s in SEEDS:
                m, bv, e = train(tr, ho, s, arm); bs.append(bv)
                if e == e: es.append(e)
                o = sc_idx(m, te); r = np.full_like(o, np.nan, dtype=np.float64)
                for j, d in enumerate(te):
                    v = VALID[d]; r[j, v] = pd.Series(o[j, v]).rank(pct=True).to_numpy()
                rk.append(r)
            av = np.nanmean(np.stack(rk), 0)
            for j, d in enumerate(te): sc[d] = av[j]
            eh = f" H={np.mean(es[-len(SEEDS):]):.3f}/{np.log(TSTEPS):.3f}" if es else ""
            print(f"[HB] {arm} fold {fi:2d} hold={np.mean(bs):+.5f}{eh} {_t.time()-t0:.0f}s", flush=True)
        S[arm] = sc; ENT[arm] = float(np.mean(es)) if es else float("nan")
        rows = []
        for d in sorted(sc):
            v = VALID[d]
            rows.append(pd.DataFrame({"date": dates[d], "symbol": SYM[d][v], "score": sc[d][v],
                                      "mwg": MWG[d][v], "fwd1": FWD1[d][v]}))
        pd.concat(rows, ignore_index=True).to_parquet(out/f"temporal_{arm}_scores.parquet", index=False)
        quant_vol.commit(); print(f"[HB] CHECKPOINT {arm}", flush=True)

    oos = sorted(S["mlp"])
    yrs = (dates[oos[-1]]-dates[oos[0]]).days/365; py = len(oos)/yrs
    def book(get):
        gr, to = [], []; prev = set()
        for d in oos:
            v = VALID[d]; s = np.where(v, np.nan_to_num(get(d), nan=-1e9), -1e9)
            tp = np.argsort(-s)[:TOP_K]; gr.append(float(np.mean(FWD1[d][tp])))
            sy = set(SYM[d][tp]); to.append(len(sy ^ prev)/max(len(sy),1)); prev = sy
        gr = np.asarray(gr); net = gr - np.asarray(to)*COST_BPS/1e4
        eq = np.cumprod(1+net); dd = 1-eq/np.maximum.accumulate(eq)
        return {"net_sharpe": float(net.mean()*py/(net.std(ddof=1)*np.sqrt(py))),
                "gross_sharpe": float(gr.mean()*py/(gr.std(ddof=1)*np.sqrt(py))),
                "net_cagr": float(eq[-1]**(1/yrs)-1), "max_dd": float(dd.max()),
                "mult": float(eq[-1]), "_eq": eq, "_net": net}

    RES = {f"CSRT {a}": book(lambda d, a=a: S[a][d]) for a in ARMS}
    RES["MWG daily"] = book(lambda d: MWG[d])
    for k, v in RES.items():
        print(f"[HB] {k:<18} netSh {v['net_sharpe']:.3f} grossSh {v['gross_sharpe']:.3f} "
              f"CAGR {v['net_cagr']:.1%} DD {v['max_dd']:.1%} {v['mult']:.1f}x", flush=True)
    print(f"[HB] entropia attention TEMPORALE: {ENT.get('tempattn', float('nan')):.4f} "
          f"/ soffitto {np.log(TSTEPS):.4f}", flush=True)

    rng = np.random.default_rng(0); n, B, L = len(oos), 5000, 40
    ix = []
    for _ in range(B):
        o = []
        while len(o) < n:
            st = rng.integers(0, n); ln = rng.geometric(1/L); o.extend(((st+np.arange(ln)) % n).tolist())
        ix.append(np.array(o[:n]))
    sh = lambda x: x.mean()*py/(x.std(ddof=1)*np.sqrt(py))
    boot = {}
    for b in ("CSRT mlp", "MWG daily"):
        ra, rb = RES["CSRT tempattn"]["_net"], RES[b]["_net"]
        dv = np.array([sh(ra[i])-sh(rb[i]) for i in ix]); lo, hi = np.percentile(dv, [2.5, 97.5])
        boot[f"CSRT tempattn - {b}"] = {"obs": float(sh(ra)-sh(rb)), "lo": float(lo),
                                        "hi": float(hi), "p": float((dv > 0).mean())}
        print(f"[HB] CSRT tempattn - {b}: Δ={sh(ra)-sh(rb):+.3f} CI[{lo:+.3f},{hi:+.3f}] "
              f"P={float((dv>0).mean()):.3f}", flush=True)

    payload = {"results": {k: {a: b for a, b in v.items() if not a.startswith("_")}
                           for k, v in RES.items()},
               "attn_entropy_time": ENT.get("tempattn"), "entropy_ceiling": float(np.log(TSTEPS)),
               "bootstrap": boot, "oos_days": len(oos),
               "start": str(dates[oos[0]].date()), "end": str(dates[oos[-1]].date())}
    fig, ax = plt.subplots(figsize=(13, 7))
    for (nm, r), c in zip(RES.items(), ["#0891b2", "#7c3aed", "#111827"]):
        ax.plot([dates[d] for d in oos], r["_eq"], lw=1.6, color=c,
                label=f"{nm} — Sharpe {r['net_sharpe']:.2f} | {r['mult']:.0f}x")
    ax.set_yscale("log"); ax.set_ylabel("Equity OOS, net 10bps (log)")
    ax.set_title("Solo per-asset: gauss temporale, attention sul TEMPO, zero cross-section\n"
                 f"{payload['start']} → {payload['end']}", fontsize=12)
    ax.legend(loc="upper left", fontsize=9); ax.grid(alpha=.25, which="both")
    fig.tight_layout(); png = out/"temporal.png"; fig.savefig(png, dpi=140); plt.close(fig)
    (out/"temporal_result.json").write_text(json.dumps(payload, indent=2))
    quant_vol.commit()
    return {"payload": payload}
