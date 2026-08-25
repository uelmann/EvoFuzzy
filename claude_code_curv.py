"""
CLAUDE CODE — PURE relative-return objective, sweeping the CURVATURE scale.

No LambdaRank anywhere. The objective is exactly the v5 "rel" one:

    L = -mean[ log(1 + c * (R_basket - R_universe)) ]

and the ONE knob swept is c, which controls WHERE on the log curve the objective sits:

    c small  ->  argument ~0.005  ->  log1p nearly LINEAR
                 = "maximise mean return", no variance penalty at all
    c large  ->  argument ~0.5    ->  log1p strongly CURVED
                 = heavy variance penalty

The two protocols naturally sit at different points on that curve, because the basket
excess at h=1 is ~3.5x smaller than at h=7:

    weekly h=7   typical excess ~12%   -> right curvature, and it works (0.938)
    daily  h=1   typical excess ~3.5%  -> nearly linear, degenerates into chasing the
                                          biggest mover with no brake -> volatility
                                          drag -> -0.117

Consistent with something already measured: magnitude-aware objectives without enough
concavity lose to drag (v3: log-excess 0.66, winsorised 0.75, vs quintile 0.92).

WHY EMPIRICAL AND NOT THEORETICAL. I have now given three mechanisms for the daily
failure and all three were killed by arithmetic: (1) "variance dominates the mean" —
E[R]/(Var/2) is 2.90 at h=1 vs 2.75 at h=7, invariant; (2) the same ratio argument a
second time; (3) standardising the argument by sigma — which pushed log1p into its
strongly curved region, O(1) instead of O(0.01), destroying the mild concavity that made
it work, and the sweep then preferred alpha=0 on BOTH protocols. So: stop theorising,
sweep the one knob that demonstrably controls the behaviour.

c=1 reproduces the current rel (0.938 weekly / -0.117 daily) and anchors the sweep.

WHAT BROKE. The rel log-wealth objective gives +0.938 on weekly and -0.117 on daily h=1
(drawdown 95.7%, capital to a tenth) — the same loss, opposite outcomes, and the daily
failure is now REPLICATED across two runs with different architectures and ensembles.

TWO WRONG EXPLANATIONS I GAVE, both killed by arithmetic:
  "at h=1 the variance term dominates the mean"  ->  E[R]/(Var/2) is 2.90 at h=1 and
  2.75 at h=7. Mean and variance both scale with the horizon, so the ratio is invariant.
  I made this same error twice.

WHAT SURVIVES. The loss VALUE scales with the horizon (R is ~7x smaller at h=1) but the
GRADIENT does not: d/dx log(1+x) ~ 1 for small x. So at h=1 the growth term injects the
same gradient magnitude carrying 2.5x worse signal-to-noise. And RANK_AUX=0.2 is a FIXED
weight, so the balance between the two terms silently changes with the protocol.

THE FIX, three parts:
  1. SWAP THE ROLES. LambdaRank becomes the primary term — it is scale-free by
     construction and has never blown up on any protocol. Growth becomes the corrective
     that adds covariance awareness.
  2. STANDARDISE THE GROWTH TERM. Divide the basket excess by sigma_t, a causal trailing
     estimate of the cross-sectional dispersion of forward returns, so the argument of
     the log is dimensionless and has the same magnitude at h=1 and h=7.
         L = LambdaRank + alpha * [ -log(1 + (R_basket - R_universe) / sigma_t) ]
  3. SWEEP alpha over {0, 0.1, 0.3, 1.0} on BOTH protocols. alpha=0 is pure LambdaRank;
     large alpha approaches the pure growth objective that broke. If a single alpha works
     on both, the curve shows it.

This is also what the research recommended and I ignored: DAML (arXiv:2503.05622) reports
that the pure-decision arm reaches the best decision metric while destroying likelihood,
and prescribes a CONSTRAINED BLEND, not a swap. I did the swap.

CLAUDE CODE — the v5 "rel" objective on the lean MLP, at BOTH protocols.

Why this configuration. The largest single effect measured this whole session was the
OBJECTIVE, not the architecture: inside one run, with shared seeds and folds, the
set-level log-wealth loss beat pure LambdaRank by +0.26 net Sharpe with P(delta>0)=0.966.
That is what produced the only configurations that ever beat the hand rule (v4 1.13,
v5-rel 1.149 vs MWG 1.048 on weekly).

It was then dropped on the strength of ONE daily test — run at h=1, the worst label
horizon, which alone costs -0.40 — and my stated mechanism for that failure
(mean/variance degeneracy) was refuted by my own measurement: the ratio is 2.45 at h=1
against 2.27 at h=5, essentially identical. So the daily failure of this objective is
still unexplained, and the objective was never tested on daily at any other horizon.

  loss    rel = -log(1 + R_basket - R_universe) + 0.2*LambdaRank
          "rel" beat "abs" in v5 (1.149 vs 1.131) with 8 points less drawdown; the
          market term sits INSIDE the log, which is what makes it change the gradient
          (subtracting it outside would be a per-date constant and do nothing).
  model   the lean MLP the depth sweep selected: pointwise, NO attention, 2 blocks,
          6 channels, 2,369 params. Attention measured neutral-to-remove on daily
          (+0.036, P=0.566) and costs 2,240 params.
  craft   5 seeds x 2 bags = 10 models with SWA — the only lever that adds without
          costing parameters (+0.098 for 3->10).

Label horizon EQUALS the holding period in both protocols, because this loss computes
the basket's realised return over that period: A h=1 daily, B h=7 weekly.

CLAUDE CODE — the winning MLP at the PI's two protocols.

All recent architecture work ran at LABEL_H=3 (train on the 3-day forward return,
rebalance and book daily). That was carried over from the horizon sweep and not
re-flagged when the work moved to architecture. The PI's protocols are:

  A  h=1, DAILY rebalance    label = 1-day forward return, book earns 1 day
  B  h=7, WEEKLY rebalance   label = 7-day forward return, book earns 7 days,
                             grid is every 7th trading day

Model is frozen at the configuration the depth sweep selected: pointwise MLP, no
attention, 6 channels {z, Phi(z)} x 3 features, 2 residual blocks, d=16, ff=32,
2,369 params. SINGLE SEED for speed — so these numbers carry full seed noise and are
NOT comparable to the 10-seed ensemble figures; each arm is compared only against MWG
computed on ITS OWN grid, inside the same run.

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
TOP_K, COST_BPS = 5, 10.0
D_MODEL, N_BLOCKS, D_FF, DROPOUT = 16, 2, 32, 0.20
EPOCHS, LR, WD, CLIP, BATCH, PATIENCE = 50, 1e-3, 1e-4, 1.0, 128, 15
SEEDS, N_BAG, SWA_AFTER = (42, 43, 44, 45, 46), 2, 8
SOFT_TAU = 0.35
CURVS = (0.25, 0.5, 1.0, 2.0, 4.0)
SIG_WIN = 252
# (tag, label horizon in DAYS, rebalance step in DAYS, burn/retrain/embargo/hold in STEPS)
CFG = (("A h=1 daily",  1, 1, 1456, 182, 5, 260),
       ("B h=7 weekly", 7, 7,  208,  26, 1,  37))


@app.function(volumes={"/data/quant": quant_vol}, cpu=16.0, memory=65536, timeout=21600)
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
    FEAT = [close.pct_change(LAG_S).to_numpy(np.float64),
            close.pct_change(LAG_L).to_numpy(np.float64),
            close.pct_change(1).rolling(STD_WIN).std().to_numpy(np.float64)]
    NF = 3
    isna = close.isna()
    nw = isna.rolling(WINDOW).sum().to_numpy(np.float64); n10 = isna.rolling(10).sum().to_numpy(np.float64)
    srt = np.sort(mk, 1); cnt = (~np.isnan(mk)).sum(1); thr = np.full(T, np.nan); ok = cnt >= MCAP_TOP
    thr[ok] = srt[np.arange(T)[ok], cnt[ok]-MCAP_TOP]
    tr_ok = ((nw < WINDOW*NAN_FRAC) & (n10 < NAN_RECENT) & (mk > thr[:,None])
             & ~np.isin(symbols, STABLES)[None,:] & ~(FEAT[2] < PEG))
    for f in FEAT: tr_ok &= ~np.isnan(f)
    NEG = -1e9

    class FFN(nn.Module):
        def __init__(s):
            super().__init__(); s.ln = nn.LayerNorm(D_MODEL)
            s.f = nn.Sequential(nn.Linear(D_MODEL, D_FF), nn.GELU(),
                                nn.Dropout(DROPOUT), nn.Linear(D_FF, D_MODEL))
            s.do = nn.Dropout(DROPOUT)
        def forward(s, h): return h + s.do(s.f(s.ln(h)))

    class MLP(nn.Module):
        def __init__(s):
            super().__init__(); s.inp = nn.Linear(NF*2, D_MODEL)
            s.bl = nn.ModuleList([FFN() for _ in range(N_BLOCKS)])
            s.ln = nn.LayerNorm(D_MODEL); s.head = nn.Linear(D_MODEL, 1)
        def forward(s, x, valid):
            h = s.inp(x)
            for b in s.bl: h = b(h)
            return s.head(s.ln(h)).squeeze(-1).masked_fill(~valid, NEG)
    print(f"[HB] MLP params = {sum(p.numel() for p in MLP().parameters()):,}", flush=True)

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

    def soft_topk_w(scores, valid, k=TOP_K, tau=SOFT_TAU):
        vf = valid.float(); n = vf.sum(1, keepdim=True).clamp_min(1.0)
        mu = (scores * vf).sum(1, keepdim=True) / n
        var = (((scores - mu) * vf) ** 2).sum(1, keepdim=True) / n
        sn = ((scores - mu) / var.sqrt().clamp_min(1e-6)).masked_fill(~valid, -1e4)
        kth = torch.topk(sn, k, 1).values[:, -1:].detach()
        w = torch.sigmoid((sn - kth) / tau) * vf
        return w / w.sum(1, keepdim=True).clamp_min(1e-6)

    def rel_curv(s, fwd, valid, ru, c):
        """PURE relative-return growth. c scales the argument = sets the curvature."""
        w = soft_topk_w(s, valid)
        rp = (w * fwd * valid.float()).sum(1)
        x = (c * (rp - ru)).clamp(-0.95, 10.0)
        return -torch.log1p(x).mean()

    ALL = {}
    for tag, H, STEP, BURN, RETR, EMB, HOLD in CFG:
        print(f"[HB] ===== {tag} : etichetta {H}g, ribilancio ogni {STEP}g =====", flush=True)
        start = max(WINDOW, STD_WIN, LAG_L)+1
        grid = np.arange(start, T-H, STEP); grid = grid[tr_ok[grid].sum(1) >= 10]
        D = len(grid); NMAX = int(tr_ok[grid].sum(1).max()); dates = close.index[grid]
        print(f"[HB] {D} punti di ribilancio, {dates[0].date()} -> {dates[-1].date()}", flush=True)

        X = np.zeros((D, NMAX, NF*2), np.float32); VALID = np.zeros((D, NMAX), bool)
        FWD = np.zeros((D, NMAX), np.float32); REL = np.zeros((D, NMAX), np.int64)
        SYM = np.full((D, NMAX), "", dtype=object); MWG = np.full((D, NMAX), np.nan)
        RU = np.zeros(D, np.float32)
        for j, t in enumerate(grid):
            idx = np.flatnonzero(tr_ok[t]); n = len(idx); gm = []
            for k in range(NF):
                a = FEAT[k][t, idx]; sd = a.std()
                z = np.clip((a-a.mean())/sd, -5, 5) if sd > 0 else np.zeros_like(a)
                hi = nmr.cdf(z); X[j,:n,2*k] = z; X[j,:n,2*k+1] = hi; gm.append(hi)
            VALID[j,:n] = True
            r = np.nan_to_num(px[t+H, idx]/px[t, idx]-1.0, nan=0.0)   # label AND book: same H
            FWD[j,:n] = r.astype(np.float32); RU[j] = float(r.mean())
            REL[j,:n] = np.clip(np.floor(pd.Series(r).rank(pct=True).to_numpy()*5), 0, 4).astype(np.int64)
            SYM[j,:n] = symbols[idx]; MWG[j,:n] = gm[0]*gm[1]*(1-gm[2])

        # causal scale: trailing mean of the cross-sectional std of forward returns.
        # This is the natural scale of (R_basket - R_universe) and is model-independent,
        # so dividing by it makes the growth term dimensionless across horizons.
        csd = np.array([float(np.std(FWD[j][VALID[j]])) if VALID[j].sum() > 2 else np.nan
                        for j in range(D)])
        SIG = (pd.Series(csd).rolling(SIG_WIN, min_periods=30).mean()
               .shift(1).bfill().fillna(np.nanmean(csd)).to_numpy())
        SIG = np.clip(SIG, 1e-4, None).astype(np.float32)
        print(f"[HB] {tag} | sigma causale: media {SIG.mean():.4f} "
              f"(cross-sec std dei rendimenti a {H}g)", flush=True)
        Xt = torch.from_numpy(X); Vt = torch.from_numpy(VALID); Rt = torch.from_numpy(REL)
        Ft = torch.from_numpy(FWD); Ut = torch.from_numpy(RU); St = torch.from_numpy(SIG)
        Gt = torch.from_numpy(((2.0**REL-1.0)*VALID).astype(np.float32))

        @torch.no_grad()
        def sc_idx(m, idx):
            m.eval()
            return (np.concatenate([m(Xt[idx[i:i+128]], Vt[idx[i:i+128]]).numpy()
                                    for i in range(0, len(idx), 128)])
                    if len(idx) else np.zeros((0, NMAX), np.float32))

        def hlw(sc, idx):
            return float(np.mean([np.log1p(max(float(np.mean(
                FWD[d][np.argsort(-np.where(VALID[d], sc[j], -1e9))[:TOP_K]])), -0.95))
                for j, d in enumerate(idx)]))

        def train(tr, ho, seed, CURV):
            torch.manual_seed(seed); rng = np.random.default_rng(seed)
            m = MLP(); opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR/20)
            best, bad, swa, sn = -1e9, 0, None, 0
            bsd = {k: t.detach().clone() for k, t in m.state_dict().items()}
            for ep in range(EPOCHS):
                m.train(); perm = rng.permutation(tr)
                for i in range(0, len(perm), BATCH):
                    cc = perm[i:i+BATCH]; opt.zero_grad()
                    l = rel_curv(m(Xt[cc], Vt[cc]), Ft[cc], Vt[cc], Ut[cc], CURV)
                    if torch.isfinite(l) and l.requires_grad:
                        l.backward(); nn.utils.clip_grad_norm_(m.parameters(), CLIP); opt.step()
                sch.step()
                v = hlw(sc_idx(m, ho), ho)
                if v > best:
                    best, bad = v, 0
                    bsd = {k: t.detach().clone() for k, t in m.state_dict().items()}
                    swa = {k: t.detach().clone() for k, t in m.state_dict().items()}; sn = 1
                else:
                    bad += 1
                    if sn and bad <= SWA_AFTER:                      # SWA over the post-peak plateau
                        for k, t in m.state_dict().items(): swa[k] = swa[k] + t.detach()
                        sn += 1
                    if bad >= PATIENCE: break
            cand = [(bsd, best)]
            if sn > 1:
                av = {k: (t/sn if t.is_floating_point() else t) for k, t in swa.items()}
                m.load_state_dict(av); cand.append((av, hlw(sc_idx(m, ho), ho)))
            p = max(cand, key=lambda c: c[1]); m.load_state_dict(p[0]); return m

        folds, t = [], BURN
        while t+EMB < D:
            te = min(t+RETR, D); folds.append((t, t+EMB, te)); t = te
        SA = {}
        for CURV in CURVS:
          S = {}
          for fi, (a1, b0, b1) in enumerate(folds):
            t0 = _t.time(); ta = np.arange(0, a1)
            ho, tr = ta[-HOLD:], ta[:-HOLD-EMB]; te = np.arange(b0, b1)
            if len(tr) < 60 or len(te) == 0: continue
            rk = []
            for sd_ in SEEDS[:3]:
                m = train(tr, ho, sd_, CURV); o = sc_idx(m, te)
                r = np.full_like(o, np.nan, dtype=np.float64)
                for j, d in enumerate(te):
                    v = VALID[d]; r[j, v] = pd.Series(o[j, v]).rank(pct=True).to_numpy()
                rk.append(r)
            av = np.nanmean(np.stack(rk), 0)
            for j, d in enumerate(te): S[d] = av[j]
            if fi % 6 == 0:
                print(f"[HB] {tag} c={CURV} fold {fi:2d}/{len(folds)} {_t.time()-t0:.0f}s", flush=True)
          SA[CURV] = S

        oos = sorted(SA[CURVS[0]])
        yrs = (dates[oos[-1]]-dates[oos[0]]).days/365; py = len(oos)/yrs
        def book(get):
            gr, to = [], []; prev = set()
            for d in oos:
                v = VALID[d]; s = np.where(v, np.nan_to_num(get(d), nan=-1e9), -1e9)
                tp = np.argsort(-s)[:TOP_K]; gr.append(float(np.mean(FWD[d][tp])))
                sy = set(SYM[d][tp]); to.append(len(sy ^ prev)/max(len(sy),1)); prev = sy
            gr = np.asarray(gr); net = gr - np.asarray(to)*COST_BPS/1e4
            eq = np.cumprod(1+net); dd = 1-eq/np.maximum.accumulate(eq)
            return {"net_sharpe": float(net.mean()*py/(net.std(ddof=1)*np.sqrt(py))),
                    "gross_sharpe": float(gr.mean()*py/(gr.std(ddof=1)*np.sqrt(py))),
                    "net_cagr": float(eq[-1]**(1/yrs)-1), "max_dd": float(dd.max()),
                    "turnover": float(np.mean(to)), "mult": float(eq[-1]),
                    "_eq": eq, "_net": net, "_d": [dates[d] for d in oos]}
        R = {f"c={a}": book(lambda d, a=a: SA[a][d]) for a in CURVS}
        R["MWG"] = book(lambda d: MWG[d])
        for k, v in R.items():
            print(f"[HB] {tag} | {k:<4} netSh {v['net_sharpe']:.3f} grossSh {v['gross_sharpe']:.3f} "
                  f"CAGR {v['net_cagr']:.1%} DD {v['max_dd']:.1%} turn {v['turnover']:.2f} "
                  f"{v['mult']:.1f}x", flush=True)
        rng = np.random.default_rng(0); n, B, L = len(oos), 5000, max(5, 40//STEP)
        ix = []
        for _ in range(B):
            o = []
            while len(o) < n:
                st = rng.integers(0, n); ln = rng.geometric(1/L); o.extend(((st+np.arange(ln)) % n).tolist())
            ix.append(np.array(o[:n]))
        sh = lambda x: x.mean()*py/(x.std(ddof=1)*np.sqrt(py))
        bt = {}
        for a in CURVS:
            ra, rb = R[f"c={a}"]["_net"], R["MWG"]["_net"]
            dv = np.array([sh(ra[i])-sh(rb[i]) for i in ix]); lo, hi = np.percentile(dv, [2.5, 97.5])
            bt[f"c={a}"] = {"delta": float(sh(ra)-sh(rb)), "ci": [float(lo), float(hi)],
                            "p": float((dv > 0).mean())}
            print(f"[HB] {tag} | c={a} - MWG: Δ={sh(ra)-sh(rb):+.3f} "
                  f"CI[{lo:+.3f},{hi:+.3f}] P={float((dv>0).mean()):.3f}", flush=True)
        ALL[tag] = {"results": {k: {a: b for a, b in v.items() if not a.startswith("_")}
                                for k, v in R.items()}, "boot": bt, "n": len(oos),
                    "start": str(dates[oos[0]].date()), "end": str(dates[oos[-1]].date()),
                    "_R": R}

    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    COLS = ["#94a3b8", "#0891b2", "#059669", "#f59e0b", "#7c3aed", "#111827"]
    for i, (tag, A) in enumerate(ALL.items()):
        for (nm, r), c in zip(A["_R"].items(), COLS):
            ax[i].plot(r["_d"], r["_eq"], lw=1.6, color=c,
                       label=f"{nm} — Sharpe {r['net_sharpe']:.2f} | {r['mult']:.0f}x")
        ax[i].set_yscale("log"); ax[i].set_title(tag, fontsize=12)
        ax[i].legend(loc="upper left", fontsize=9); ax[i].grid(alpha=.25, which="both")
        ax[i].set_ylabel("Equity OOS, net 10bps (log)")
    fig.suptitle("Sweep sulla CURVATURA: obiettivo rel puro, -log(1 + c*eccesso)", fontsize=13, y=1.02)
    fig.tight_layout(); png = out/"curvsweep.png"; fig.savefig(png, dpi=140, bbox_inches="tight"); plt.close(fig)
    (out/"curvsweep_result.json").write_text(json.dumps(
        {k: {a: b for a, b in v.items() if a != "_R"} for k, v in ALL.items()}, indent=2))
    quant_vol.commit()
    return {"ok": True}
