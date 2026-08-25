"""
CLAUDE CODE — how far can the MLP be pushed? Depth and ensemble size.

The best model is a pointwise MLP, 2,369 params, no attention anywhere.

Two axes, and they are NOT the same kind of change:

  DEPTH (1/2/3/4 blocks) adds capacity. Every capacity increase measured this session
  has hurt: widening the same MLP to 4,613 params scored -0.298 against the 2,369-param
  version (P=0.039). Depth is nonetheless untested, so it gets measured not assumed.

  ENSEMBLE SIZE (3 vs 10 seeds) adds NO parameters. It averages away estimation
  variance, which every diagnostic this session says is the binding constraint. The
  rank-averaged ensemble of K models carries roughly 1/sqrt(K) of the seed noise, so
  3 -> 10 should cut it by ~45%. This is the one "stronger" move that does not fight
  the dose-response curve.

Prediction registered before running: depth does not help, ensemble size does.

CLAUDE CODE — remove the attention entirely.

Three independent measurements now say the cross-asset mixing layer does nothing:

  1. Attention entropy 3.659-3.683 against a log(46)=3.8286 ceiling, i.e. 95.6-96.2%,
     in EVERY arm tried. Decisively including "preattn", where the attention was fed a
     temporally-normalised stream whose cross-sectional mean genuinely varies
     (sd 0.7075 across days) — real set structure was available and the weights came
     out uniform anyway. That kills the theory that per-date z-scoring caused it.
     Uniform attention is the CORRECT answer here, not a pathology.
  2. A free per-branch LayerScale, initialised at 1e-4, converges to ~0.008 and stays:
     the optimiser switches the branch off by itself.
  3. Segol & Lipman (arXiv:1910.02421): DeepSets is equivariant-UNIVERSAL, so attention
     adds zero expressive power over sum/mean pooling for permutation-equivariant set
     functions. Set Transformer's own Table 1 has zero-parameter max pooling beating the
     attention model on order-statistic regression (MAE 0.1355 vs 0.2085) — and our
     top-5 IS an order statistic, computed for free outside the network by argsort.

NOTE what is NOT removed: the cross-asset INFORMATION stays, because the inputs are
still cross-sectionally z-scored per date. What goes is the cross-asset MIXING layer.

  ffn1st    attention + FFN, FFN first  (current best, 1.134)   4,609 params
  mlp       FFN blocks only, no attention anywhere              ~2,369 params
  mlpwide   FFN blocks only, widened to match ffn1st's budget   ~4,600 params

Two questions in one run: does the attention earn its parameters, and if not, is the
freed budget better spent on width?

CLAUDE CODE — two attempts at making the attention non-degenerate.

MEASURED PROBLEM. Attention entropy sits at 3.68 against the log(40)=3.689 ceiling
(99.7%) and a free LayerScale converges to 0.008. The reason is exact, not empirical:
the attention pools a LINEAR map of the input, and mean(Linear(x)) = Linear(mean(x)).
Per-date cross-sectional z-scoring forces mean_i(z_i) = 0 EXACTLY, every day, so the
pooled summary is the same constant vector every day. The set information was removed
before the set layer ever saw it.

But it is not ALL removed: z-scoring fixes only the first two moments. Skewness and
kurtosis vary — a day where one coin runs away and 39 huddle looks nothing like a day
where they spread out evenly, and both have mean 0, std 1. Seeing those moments
requires a NONLINEARITY BEFORE the pooling, because mean(f(x)) != f(mean(x)).

  ARM base      current order: attention -> FFN. The first block's attention pools a
                linear map of the raw input and therefore sees zero.

  ARM ffn1st    swap the order inside the block: FFN -> attention. Same parameters,
                same channels, same inputs. The attention now pools a NONLINEAR
                function whose cross-sectional mean depends on the SHAPE of the day's
                distribution, not just its (fixed) centre.

  ARM preattn   the PI's design, and the better-motivated one: put the attention where
                the set information still EXISTS, instead of trying to recover it after
                destroying it.
                    raw -> TEMPORAL normalisation (each asset against its own trailing
                           history; cross-sectional mean is NOT zero — it is the market
                           move, and the spread is the dispersion)
                        -> ATTENTION over assets here
                        -> concatenate with the cross-sectionally z-scored + membership
                           channels (the clean ranking signal, preserved untouched)
                        -> head
                Tail control: raw crypto returns are monstrous (a single coin at
                +10,000% dominated a mean by a factor of 20,000 in an earlier run), and
                feeding them raw makes softmax saturate onto that one outlier — swapping
                a useless uniform attention for a harmful degenerate one. So the temporal
                stream is squashed by sign(a)*log1p(|a|) before rolling standardisation:
                +10,000% -> 4.6, +50% -> 0.4. Tails tamed, ordering preserved.

PRE-REGISTERED, and deliberately NOT Sharpe: mean attention entropy against the log(N)
ceiling. If a fix works the entropy must FALL. Currently 3.68 / 3.689. Sharpe is
reported second, with a paired block bootstrap.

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
TWIN = 252                       # trailing window for the temporal normalisation
ARMS = (("d1",1,3), ("d2",2,3), ("d3",3,3), ("d4",4,3), ("d2x10",2,10))
ALL_SEEDS = (42,43,44,45,46,47,48,49,50,51)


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

    # ---- TEMPORAL stream: squash the tails, then rolling standardise, causally ----
    TEMP = []
    for Fdf in (F14, F28, F63):
        u = np.sign(Fdf) * np.log1p(np.abs(Fdf))       # +10000% -> 4.6, +50% -> 0.4
        m = u.rolling(TWIN, min_periods=63).mean().shift(1)
        s = u.rolling(TWIN, min_periods=63).std().shift(1)
        TEMP.append(np.clip(((u - m) / s.replace(0, np.nan)).to_numpy(np.float64), -5, 5))
    print("[HB] temporal stream built (log1p squash + rolling z, shifted 1)", flush=True)

    isna = close.isna()
    nw = isna.rolling(WINDOW).sum().to_numpy(np.float64); n10 = isna.rolling(10).sum().to_numpy(np.float64)
    srt = np.sort(mk, 1); cnt = (~np.isnan(mk)).sum(1); thr = np.full(T, np.nan); ok = cnt >= MCAP_TOP
    thr[ok] = srt[np.arange(T)[ok], cnt[ok]-MCAP_TOP]
    tr_ok = ((nw < WINDOW*NAN_FRAC) & (n10 < NAN_RECENT) & (mk > thr[:,None])
             & ~np.isin(symbols, STABLES)[None,:] & ~(FEAT[2] < PEG))
    for f in FEAT: tr_ok &= ~np.isnan(f)
    for t_ in TEMP: tr_ok &= ~np.isnan(t_)

    start = max(WINDOW, STD_WIN, LAG_L, TWIN)+1
    grid = np.arange(start, T-LABEL_H); grid = grid[tr_ok[grid].sum(1) >= 10]
    D = len(grid); NMAX = int(tr_ok[grid].sum(1).max()); dates = close.index[grid]
    print(f"[HB] grid {D} dates {dates[0].date()} -> {dates[-1].date()} | Nmax={NMAX}", flush=True)

    XC = np.zeros((D, NMAX, NF*2), np.float32)     # cross-sectional: z, Phi(z)
    XT = np.zeros((D, NMAX, NF), np.float32)       # temporal
    VALID = np.zeros((D, NMAX), bool); FWD = np.zeros((D, NMAX), np.float32)
    FWD1 = np.zeros((D, NMAX), np.float32); REL = np.zeros((D, NMAX), np.int64)
    SYM = np.full((D, NMAX), "", dtype=object); MWG = np.full((D, NMAX), np.nan)
    for j, t in enumerate(grid):
        idx = np.flatnonzero(tr_ok[t]); n = len(idx); gm = []
        for k in range(NF):
            a = FEAT[k][t, idx]; sd = a.std()
            z = np.clip((a-a.mean())/sd, -5, 5) if sd > 0 else np.zeros_like(a)
            hi = nmr.cdf(z)
            XC[j,:n,2*k] = z; XC[j,:n,2*k+1] = hi; gm.append(hi)
            XT[j,:n,k] = TEMP[k][t, idx]
        VALID[j,:n] = True
        r = np.nan_to_num(px[t+LABEL_H, idx]/px[t, idx]-1.0, nan=0.0)
        FWD[j,:n] = r.astype(np.float32)
        FWD1[j,:n] = np.nan_to_num(px[t+1, idx]/px[t, idx]-1.0, nan=0.0).astype(np.float32)
        REL[j,:n] = np.clip(np.floor(pd.Series(r).rank(pct=True).to_numpy()*5), 0, 4).astype(np.int64)
        SYM[j,:n] = symbols[idx]; MWG[j,:n] = gm[0]*gm[1]*(1-gm[2])
        if j % 800 == 0: print(f"[HB] build {j}/{D}", flush=True)

    xc_mean = float(np.abs(XC[:,:,0][VALID]).mean()); 
    tm = np.array([XT[j][VALID[j],0].mean() for j in range(D)])
    print(f"[HB] media cross-sez. del canale z:        0 per costruzione", flush=True)
    print(f"[HB] media cross-sez. del canale temporale: varia, sd fra i giorni = {tm.std():.4f}",
          flush=True)

    XCt, XTt = torch.from_numpy(XC), torch.from_numpy(XT)
    Vt = torch.from_numpy(VALID); Rt = torch.from_numpy(REL)
    Gt = torch.from_numpy(((2.0**REL-1.0)*VALID).astype(np.float32)); NEG = -1e9

    def ndcg(s, rel, v, k=TOP_K):
        s, r = s[v], rel[v]
        if s.size == 0: return 0.0
        g = 2.0**r-1.0; d = 1.0/np.log2(np.arange(2, s.size+2))
        i = (np.sort(g)[::-1][:k]*d[:k]).sum()
        return float((g[np.argsort(-s)][:k]*d[:k]).sum()/i) if i > 0 else 0.0

    def ent(w):
        p = w.clamp_min(1e-9); return float((-(p*p.log()).sum(-1)).mean())

    class Attn(nn.Module):
        def __init__(s):
            super().__init__(); s.ln = nn.LayerNorm(D_MODEL)
            s.a = nn.MultiheadAttention(D_MODEL, N_HEADS, dropout=DROPOUT, batch_first=True)
            s.do = nn.Dropout(DROPOUT); s.ent = None
        def forward(s, h, pad, collect=False):
            q = s.ln(h)
            o, w = s.a(q, q, q, key_padding_mask=pad, need_weights=collect,
                       average_attn_weights=True)
            if collect and w is not None: s.ent = ent(w)
            return h + s.do(o)

    class FFN(nn.Module):
        def __init__(s, dff=D_FF):
            super().__init__(); s.ln = nn.LayerNorm(D_MODEL)
            s.f = nn.Sequential(nn.Linear(D_MODEL, dff), nn.GELU(),
                                nn.Dropout(DROPOUT), nn.Linear(dff, D_MODEL))
            s.do = nn.Dropout(DROPOUT)
        def forward(s, h): return h + s.do(s.f(s.ln(h)))

    class Blk(nn.Module):
        def __init__(s, ffn_first, use_attn=True, dff=D_FF):
            super().__init__()
            s.at = Attn() if use_attn else None
            s.ff, s.first = FFN(dff), ffn_first
        def forward(s, h, pad, collect=False):
            if s.at is None: return s.ff(h)                     # NO cross-asset mixing
            if s.first: return s.at(s.ff(h), pad, collect)      # FFN -> ATTENTION
            return s.ff(s.at(h, pad, collect))                  # ATTENTION -> FFN

    class Net(nn.Module):
        def __init__(s, arm):
            super().__init__(); s.arm = arm
            s.inp_c = nn.Linear(NF*2, D_MODEL)
            s.blocks = nn.ModuleList([Blk(True, False, D_FF) for _ in range(arm)])
            s.ln = nn.LayerNorm(D_MODEL); s.head = nn.Linear(D_MODEL, 1)
        def forward(s, xc, xt, valid, collect=False):
            pad = ~valid
            h = s.inp_c(xc)
            for b in s.blocks: h = b(h, pad, collect)
            return s.head(s.ln(h)).squeeze(-1).masked_fill(pad, NEG)

    for tag, nb, ns in ARMS:
        print(f"[HB] params[{tag}] = {sum(p.numel() for p in Net(nb).parameters()):,} "
              f"({nb} blocchi, {ns} seed)", flush=True)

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
    def sc_idx(m, idx):
        m.eval()
        return (np.concatenate([m(XCt[idx[i:i+128]], XTt[idx[i:i+128]], Vt[idx[i:i+128]]).numpy()
                                for i in range(0, len(idx), 128)])
                if len(idx) else np.zeros((0, NMAX), np.float32))

    def hlw(sc, idx):
        return float(np.mean([np.log1p(max(float(np.mean(
            FWD1[d][np.argsort(-np.where(VALID[d], sc[j], -1e9))[:TOP_K]])), -0.95))
            for j, d in enumerate(idx)]))

    def train(tr, ho, seed, arm):
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        m = Net(arm); opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR/20)
        best, bad = -1e9, 0
        bsd = {k: t.detach().clone() for k, t in m.state_dict().items()}
        for ep in range(EPOCHS):
            m.train(); perm = rng.permutation(tr)
            for i in range(0, len(perm), BATCH):
                c = perm[i:i+BATCH]; opt.zero_grad()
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
        with torch.no_grad():
            m.eval(); m(XCt[ho[:64]], XTt[ho[:64]], Vt[ho[:64]], collect=True)
        es_ = [b.at.ent for b in m.blocks if b.at is not None and b.at.ent is not None]
        e = float(np.mean(es_)) if es_ else float("nan")
        return m, best, e

    folds, t = [], BURN
    while t+EMBARGO < D:
        te = min(t+RETRAIN, D); folds.append((t, t+EMBARGO, te)); t = te
    S, ENT = {}, {}
    for tag, nb, ns in ARMS:
        arm = nb; seeds = ALL_SEEDS[:ns]
        print(f"[HB] === ARM {tag}: {nb} blocchi, {ns} seed ===", flush=True)
        sc, es = {}, []
        for fi, (a1, b0, b1) in enumerate(folds):
            t0 = _t.time(); ta = np.arange(0, a1)
            ho, tr = ta[-HOLD:], ta[:-HOLD-EMBARGO]; te = np.arange(b0, b1)
            if len(tr) < 300 or len(te) == 0: continue
            bs, rk = [], []
            for s in seeds:
                m, bv, e = train(tr, ho, s, arm); bs.append(bv); es.append(e)
                o = sc_idx(m, te); r = np.full_like(o, np.nan, dtype=np.float64)
                for j, d in enumerate(te):
                    v = VALID[d]; r[j, v] = pd.Series(o[j, v]).rank(pct=True).to_numpy()
                rk.append(r)
            av = np.nanmean(np.stack(rk), 0)
            for j, d in enumerate(te): sc[d] = av[j]
            print(f"[HB] {tag} fold {fi:2d} hold={np.mean(bs):+.5f} "
                  f"sd={np.std(bs, ddof=1):.5f} {_t.time()-t0:.0f}s", flush=True)
        S[tag] = sc
        rows = []
        for d in sorted(sc):
            v = VALID[d]
            rows.append(pd.DataFrame({"date": dates[d], "symbol": SYM[d][v], "score": sc[d][v],
                                      "mwg": MWG[d][v], "fwd1": FWD1[d][v]}))
        pd.concat(rows, ignore_index=True).to_parquet(out/f"depth_{tag}_scores.parquet", index=False)
        quant_vol.commit()
        print(f"[HB] CHECKPOINT {tag}", flush=True)

    oos = sorted(S["d2"])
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

    RES = {f"CSRT {t}": book(lambda d, t=t: S[t][d]) for t, _, _ in ARMS}
    RES["MWG daily"] = book(lambda d: MWG[d])
    for k, v in RES.items():
        e = float("nan")
        print(f"[HB] {k:<16} netSh {v['net_sharpe']:.3f} grossSh {v['gross_sharpe']:.3f} "
              f"CAGR {v['net_cagr']:.1%} DD {v['max_dd']:.1%} {v['mult']:.1f}x  "
              f"H={e:.4f}" if e == e else
              f"[HB] {k:<16} netSh {v['net_sharpe']:.3f} grossSh {v['gross_sharpe']:.3f} "
              f"CAGR {v['net_cagr']:.1%} DD {v['max_dd']:.1%} {v['mult']:.1f}x", flush=True)

    rng = np.random.default_rng(0); n, B, L = len(oos), 5000, 40
    ix = []
    for _ in range(B):
        o = []
        while len(o) < n:
            st = rng.integers(0, n); ln = rng.geometric(1/L); o.extend(((st+np.arange(ln)) % n).tolist())
        ix.append(np.array(o[:n]))
    sh = lambda x: x.mean()*py/(x.std(ddof=1)*np.sqrt(py))
    boot = {}
    for a in ("CSRT d1", "CSRT d3", "CSRT d4", "CSRT d2x10"):
        for b in ("CSRT d2", "MWG daily"):
            ra, rb = RES[a]["_net"], RES[b]["_net"]
            dv = np.array([sh(ra[i])-sh(rb[i]) for i in ix]); lo, hi = np.percentile(dv, [2.5, 97.5])
            boot[f"{a} - {b}"] = {"obs": float(sh(ra)-sh(rb)), "lo": float(lo), "hi": float(hi),
                                  "p": float((dv > 0).mean())}
            print(f"[HB] {a} - {b}: Δ={sh(ra)-sh(rb):+.3f} CI[{lo:+.3f},{hi:+.3f}] "
                  f"P={float((dv>0).mean()):.3f}", flush=True)

    payload = {"arms": [list(a) for a in ARMS],
               "results": {k: {a: b for a, b in v.items() if not a.startswith("_")}
                           for k, v in RES.items()},
               "bootstrap": boot, "oos_days": len(oos),
               "start": str(dates[oos[0]].date()), "end": str(dates[oos[-1]].date())}
    fig, ax = plt.subplots(figsize=(13, 7))
    for (nm, r), c in zip(RES.items(), ["#94a3b8", "#059669", "#0891b2", "#7c3aed", "#f59e0b", "#111827"]):
        lab = f"{nm} — Sharpe {r['net_sharpe']:.2f} | {r['mult']:.0f}x"
        ax.plot([dates[d] for d in oos], r["_eq"], lw=1.6, color=c, label=lab)
    ax.set_yscale("log"); ax.set_ylabel("Equity OOS, net 10bps (log)")
    ax.set_title("Profondita e dimensione dell ensemble\n"
                 f"H = entropia dell'attention, soffitto {np.log(NMAX):.3f} | "
                 f"{payload['start']} → {payload['end']}", fontsize=12)
    ax.legend(loc="upper left", fontsize=9); ax.grid(alpha=.25, which="both")
    fig.tight_layout(); png = out/"depth.png"; fig.savefig(png, dpi=140); plt.close(fig)
    (out/"depth_result.json").write_text(json.dumps(payload, indent=2))
    quant_vol.commit()
    return {"payload": payload}
