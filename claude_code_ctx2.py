"""
CLAUDE CODE — give the model back what the z-score threw away.

Per-date cross-sectional z-scoring forces mean_i(z_i) = 0 and std_i(z_i) = 1 EXACTLY,
every single day. That is required for the membership to work — Phi is calibrated for a
standard normal input, and on raw returns it compresses the whole cross-section to ~0.5
and the ranking signal vanishes. But the price is that the model becomes blind to the
DATE LEVEL: a week where everything moved between -1% and +1% and a week where everything
moved between -50% and +50% produce identical inputs.

This is also exactly why the attention branch is dead: the mean of the z channel is
identically zero, so the "summary of the other assets" a pooling layer returns is the
same constant vector every day.

So this run hands those statistics back as explicit DATE-LEVEL channels, computed from
the RAW (un-normalised) features across the universe and broadcast to every asset of
that date:

    disp14   cross-sectional std of raw ret14      how spread out the market is
    disp28   cross-sectional std of raw ret28
    vollev   median std63 across the universe      calm regime or violent one
    breadth  fraction of assets with ret14 > 0     broad rally or narrow one
    mkt14    cross-sectional mean of raw ret14     where everything is going
    mkt28    cross-sectional mean of raw ret28

Each is standardised against ITS OWN trailing history (expanding, shifted by one day, so
strictly causal) rather than cross-sectionally — otherwise we would destroy them the same
way we destroyed the originals.

NOT new data: every one of these is computed from the same ret14/ret28/std63 of the same
~40 assets. What is new is that MWG's functional form cannot use them — it collapses each
asset to three percentiles and multiplies, and that collapse discards the cross-section's
shape. This is the first thing tested all session that gives the model information the
rule structurally cannot hold, while staying inside the three permitted inputs.

HONEST CAVEAT, stated before the result: these channels are IDENTICAL across assets within
a date, so they cannot revive the attention — attention needs assets to differ. They give
the HEAD regime information, not the set layer. Expect the attention to stay dead.

  base   6 asset channels                        (control, 1.080)
  ctx    6 asset channels + 6 date-level channels

PRE-REGISTERED: if the context is real, rho(model, MWG) must FALL (the model departs from
the rule using information the rule cannot hold) AND the disagreement gap must NARROW.
Current base: rho 0.663, model-only +0.00139/day vs mwg-only +0.00206/day, gap -24.6%/yr.

CLAUDE CODE — the sweep winner on full OOS.

A 10-variant sweep screened on the INNER HOLDOUT (6 folds x 2 seeds, zero OOS spent)
ranked internal knobs. Only one moved: DROPOUT 0.0, holdout +0.002470 vs the 0.2
baseline's +0.001678, paired t = 1.90 over 6 folds. Every other knob was inside noise:
swiglu +0.000207 (t=0.61), tanh -0.000080 (t=-1.04), relu -0.000350 (t=-1.05),
ff 1x -0.000107, ff 4x -0.000194, dropout 0.1 -0.000023, dropout 0.3 -0.000205.

Dropout response is monotone and inverted from expectation: 0.0 > 0.1 ~ 0.2 > 0.3.
Plausible reading — early stopping, SWA and the 5-seed ensemble already supply the
regularisation, so dropout only injects gradient noise. Supporting evidence: the
dropout-0 arm trained 254s against ~99s for the rest, i.e. it kept improving long
after the others had stalled.

Three arms on full OOS, everything else identical to the 6-channel configuration:
  base      gelu, dropout 0.2   (control, ~1.08)
  gelu0     gelu, dropout 0.0   (the sweep winner)
  swiglu0   swiglu, dropout 0.0 (the untested combination of the two best knobs)

CLAUDE CODE — SHRINKAGE. Every measurement says: less is more.

The pattern across our own runs is monotone and was not what we expected:

    channels   rho vs MWG   disagreement gap/yr   net Sharpe
        6         0.678          -21.9%              1.160     <- best model of the session
       12         0.554         -122.0%              0.766
       18         0.528          -72.2%              0.775
       36         0.639          -93.7%              0.866

Fewer channels -> closer to the rule -> smaller penalty on the names where the two
disagree -> better book. Every capacity we added pushed the model away from the rule,
and every departure cost money. This is textbook estimation variance at ~630 effective
listwise examples, and it is the regime Dawes (1979, Am. Psychologist 34:571-582)
described: unit-weighted improper linear models beat optimally-estimated weights out of
sample when predictors are correlated and same-signed at small n. MWG is exactly a
unit-weighted improper model — exponents (1,1,1) on three correlated channels.

So this run walks DOWN the ladder instead of up, on two axes at once:

  now6      6 channels {z, Phi(z)} x 3 features, d=16, 2 blocks   (control, ~1.160)
  phi3      3 channels {Phi(z)}    x 3 features, d=16, 2 blocks   channel shrinkage
  phi3tiny  3 channels {Phi(z)}    x 3 features, d=8,  1 block    channel + capacity

phi3 gives the network EXACTLY the three quantities MWG multiplies, and nothing else.
If shrinkage is the right axis, phi3 should beat now6 and phi3tiny should beat phi3.

PRE-REGISTERED, same instruments as before: rho(score, MWG) should RISE and the
disagreement gap should NARROW as capacity falls. If instead rho rises while the book
does not improve, shrinkage has bottomed out and the honest conclusion is that the rule
is the optimum of this family.

CLAUDE CODE — does the model gain from SEEING THE PAST? Single-variable test.

The finding that motivates this: every model built so far reads FEAT[k][t, idx] — a
SINGLE time index. It sees one snapshot: ret14, ret28, std63 as of today. It does not
know whether ret14 has been rising or falling, whether std63 just spiked or has been
flat for months, whether momentum is accelerating or decaying.

So it holds EXACTLY the information the hand rule holds, and no more. With identical
information it cannot have a structural edge — it can only reconstruct the rule (it
does, at rho = 0.53) and add noise on top. Measured: on the names where the two
disagree the model earns +0.00048/day against the rule's +0.00211/day.

A trajectory is the one thing we can add that (a) uses ONLY the three permitted inputs
and (b) the hand rule structurally cannot express, since it is a function of today's
cross-section alone.

  arm "now"   3 features x  1 lag  = today only          (control, reproduces ~0.77)
  arm "traj"  3 features x  6 lags = {0, 5, 10, 21, 42, 63} days back

Each (feature, lag) is z-scored against the cross-section OF ITS OWN DATE — so a lagged
value says "where this asset stood relative to its peers back then", never leaking
anything forward. Two channels each, z and Phi(z): 6 vs 36 input channels.

Deliberately the CHEAPEST possible temporal encoder — lagged values as extra channels,
no new architecture — so the result attributes cleanly to information, not to a new
model. Note the caveat measured earlier: day-over-day autocorrelation is 0.743 / 0.802 /
0.992, so adjacent lags are near-duplicates; the lag grid is spaced to be roughly
non-overlapping (ret14 at t and t-14 use disjoint windows).

PRE-REGISTERED: rho(score, MWG) must FALL and the disagreement gap must narrow. If the
model has genuinely new information it must depart from the rule and be RIGHT to depart.
Current: rho 0.554, model-only -0.00024/day vs mwg-only +0.00310/day.

CLAUDE CODE — do LOG-MEMBERSHIP channels help? Single-variable test.

Every model so far received only BOUNDED channels: z, Phi(z), Phi(-z), tent(z),
all inside [0,1] (z aside). The first op is Linear(12 -> 16), a weighted SUM, so
the product Phi(z14)*Phi(z28) is never computed anywhere in the network — only
approximated through GELUs, at a cost in parameters and data. That is why the
model reconstructs the hand rule at only rho = 0.551, and the forensic showed the
missing 45% costs -59.5%/yr on the names where the two disagree.

Adding log(Phi) channels makes products FREE, because in log space a weighted sum
IS a weighted product:

    w1*log(mu_a) + w2*log(mu_b)  =  log( mu_a**w1 * mu_b**w2 )

and nn.Linear weights are unconstrained in sign, so DIVISION comes along with it
(negative exponents). The hand rule stops being a function to approximate and
becomes a point the first layer can reach with weights (1,1,1).

These channels were previously present ONLY inside the axial runs, confounded with
an architecture that (a) shared one embedding across all three feature tokens and
(b) gave them no identity, so the model could not tell ret14 from std63. They have
never been tested on their own. This run does exactly that and nothing else.

  arm "base"  12 channels: z, Phi(z), Phi(-z), tent(z)          per feature
  arm "log"   18 channels: the same + logPhi(z), logPhi(-z)     per feature

Same architecture in both (asset self-attention kept, per PI), same seeds, same
folds, same loss, same book. Daily rebalance, 3-day label. Reference: base should
reproduce net Sharpe 0.938; MWG daily is 1.344.

PRE-REGISTERED METRICS (not Sharpe, whose SE ~0.45 cannot resolve this):
  rho(score, MWG)         now 0.551 -> must RISE if the representation gap was real
  disagreement returns    now CSRT-only +0.00048/day vs MWG-only +0.00211 -> must narrow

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
N_HEADS, DROPOUT = 2, 0.20
EPOCHS, LR, WD, CLIP, BATCH = 50, 1e-3, 1e-4, 1.0, 128
SEEDS, SWA_AFTER, PATIENCE = (42, 43, 44, 45, 46), 8, 12
LAGS = (0,)
CHANS, D_MODEL, N_BLOCKS = (0, 1), 16, 2
# (tag, activation, dropout)
NCTX = 6
ARMS = (("base", False), ("ctx", True))     # (tag, use date-level context channels)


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

    start = max(WINDOW, STD_WIN, LAG_L)+1+max(LAGS)
    grid = np.arange(start, T-LABEL_H); grid = grid[tr_ok[grid].sum(1) >= 10]
    D = len(grid); NMAX = int(tr_ok[grid].sum(1).max()); dates = close.index[grid]
    print(f"[HB] grid {D} dates {dates[0].date()} -> {dates[-1].date()} | Nmax={NMAX}", flush=True)

    NL, CPL = len(LAGS), 2                    # lags, channels per (feature, lag)
    XA = np.zeros((D, NMAX, NF, NL, CPL), np.float32)
    VALID = np.zeros((D, NMAX), bool); FWD = np.zeros((D, NMAX), np.float32)
    FWD1 = np.zeros((D, NMAX), np.float32)
    REL = np.zeros((D, NMAX), np.int64); SYM = np.full((D, NMAX), "", dtype=object)
    MWG = np.full((D, NMAX), np.nan)
    for j, t in enumerate(grid):
        idx = np.flatnonzero(tr_ok[t]); n = len(idx); gm = []
        for k, f in enumerate(FEAT):
            for li, lag in enumerate(LAGS):
                tt = t - lag
                a = f[tt, idx]                       # same asset set, value as of t-lag
                ok_ = np.isfinite(a)
                sd = a[ok_].std() if ok_.sum() > 1 else 0.0
                z = np.zeros_like(a)
                if sd > 0:
                    z[ok_] = np.clip((a[ok_]-a[ok_].mean())/sd, -5, 5)
                hi = nmr.cdf(z)
                XA[j,:n,k,li,0] = z; XA[j,:n,k,li,1] = hi
                if li == 0: gm.append(hi)
        VALID[j,:n] = True
        r = np.nan_to_num(px[t+LABEL_H, idx]/px[t, idx]-1.0, nan=0.0)
        FWD[j,:n] = r.astype(np.float32)
        FWD1[j,:n] = np.nan_to_num(px[t+1, idx]/px[t, idx]-1.0, nan=0.0).astype(np.float32)
        REL[j,:n] = np.clip(np.floor(pd.Series(r).rank(pct=True).to_numpy()*5), 0, 4).astype(np.int64)
        SYM[j,:n] = symbols[idx]; MWG[j,:n] = gm[0]*gm[1]*(1-gm[2])
        if j % 800 == 0: print(f"[HB] build {j}/{D}", flush=True)

    # ---- date-level statistics from the RAW features, causally standardised ----
    RAW = np.zeros((D, NCTX))
    for j, t in enumerate(grid):
        idx = np.flatnonzero(tr_ok[t])
        a14, a28, a63 = FEAT[0][t, idx], FEAT[1][t, idx], FEAT[2][t, idx]
        # ROBUST statistics: raw crypto returns have monstrous tails — a single coin
        # doing +10,000% in 14 days dominates any mean or std, turning the channel into
        # spiky garbage that causal z-scoring cannot rescue. First attempt measured
        # disp14 mean +32.4 sd 1256.5 (a 3240% dispersion) and mkt14 mean +5.14 sd 196.7.
        # MAD and median are bounded by construction against exactly that.
        def mad(v):
            m = np.nanmedian(v)
            return float(np.nanmedian(np.abs(v - m)))
        RAW[j] = [mad(a14), mad(a28), np.nanmedian(a63),
                  float(np.nanmean(a14 > 0)), np.nanmedian(a14), np.nanmedian(a28)]
    Rdf = pd.DataFrame(RAW)
    mu = Rdf.expanding(min_periods=252).mean().shift(1)      # shift(1) => strictly causal
    sd = Rdf.expanding(min_periods=252).std().shift(1)
    CTX = np.clip(((Rdf - mu) / sd.replace(0, np.nan)).fillna(0.0).to_numpy(), -5, 5)
    print(f"[HB] context channels: {NCTX}, causally z-scored, "
          f"first usable date {grid[252] if len(grid)>252 else '?'}", flush=True)
    for i, nm in enumerate(["disp14","disp28","vollev","breadth","mkt14","mkt28"]):
        print(f"[HB]   {nm:<8} grezzo mean {RAW[:,i].mean():+.5f} sd {RAW[:,i].std():.5f}", flush=True)

    Vt = torch.from_numpy(VALID); Rt = torch.from_numpy(REL)
    Gt = torch.from_numpy(((2.0**REL-1.0)*VALID).astype(np.float32)); NEG = -1e9

    def ndcg(s, rel, v, k=TOP_K):
        s, r = s[v], rel[v]
        if s.size == 0: return 0.0
        g = 2.0**r-1.0; d = 1.0/np.log2(np.arange(2, s.size+2))
        i = (np.sort(g)[::-1][:k]*d[:k]).sum()
        return float((g[np.argsort(-s)][:k]*d[:k]).sum()/i) if i > 0 else 0.0

    def make_model(n_in, D_MODEL, N_BLOCKS, act, DROPOUT):
        D_FF = D_MODEL * 2
        class SwiGLU(nn.Module):
            def __init__(s, d, h):
                super().__init__(); s.w = nn.Linear(d, h); s.v = nn.Linear(d, h)
            def forward(s, x):
                return F.silu(s.w(x)) * s.v(x)
        def ffn(d, h, p):
            if act == "swiglu":
                return nn.Sequential(SwiGLU(d, h), nn.Dropout(p), nn.Linear(h, d))
            return nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, d))
        class Blk(nn.Module):
            def __init__(s):
                super().__init__()
                s.l1, s.l2 = nn.LayerNorm(D_MODEL), nn.LayerNorm(D_MODEL)
                s.at = nn.MultiheadAttention(D_MODEL, N_HEADS, dropout=DROPOUT, batch_first=True)
                s.ff = ffn(D_MODEL, D_FF, DROPOUT)
                s.do = nn.Dropout(DROPOUT)
            def forward(s, h, pad):
                a = s.l1(h)
                h = h + s.do(s.at(a, a, a, key_padding_mask=pad, need_weights=False)[0])
                return h + s.do(s.ff(s.l2(h)))
        class M(nn.Module):
            def __init__(s):
                super().__init__()
                s.inp = nn.Linear(n_in, D_MODEL)
                s.bl = nn.ModuleList([Blk() for _ in range(N_BLOCKS)])
                s.ln = nn.LayerNorm(D_MODEL); s.head = nn.Linear(D_MODEL, 1)
            def forward(s, x, valid):
                pad = ~valid; h = s.inp(x)
                for b in s.bl: h = b(h, pad)
                return s.head(s.ln(h)).squeeze(-1).masked_fill(pad, NEG)
        return M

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

    S, DG = {}, {}
    for tag, use_ctx in ARMS:
        sel = np.array(CHANS)
        base_x = XA[:,:,:,0,:][:,:,:,sel].reshape(D, NMAX, NF*len(sel))
        if use_ctx:
            ctx = np.repeat(CTX[:, None, :], NMAX, axis=1)      # same value for every asset
            base_x = np.concatenate([base_x, ctx.astype(np.float32)], axis=2)
        Xt = torch.from_numpy(np.ascontiguousarray(base_x.astype(np.float32)))
        n_in = base_x.shape[2]
        Model = make_model(n_in, D_MODEL, N_BLOCKS, "gelu", 0.2)
        print(f"[HB] === ARM {tag}: {n_in} channels "
              f"({'6 asset + 6 date' if use_ctx else '6 asset'}), "
              f"{sum(p.numel() for p in Model().parameters()):,} params ===", flush=True)

        @torch.no_grad()
        def sc_idx(m, idx):
            m.eval()
            return (np.concatenate([m(Xt[idx[i:i+128]], Vt[idx[i:i+128]]).numpy()
                                    for i in range(0, len(idx), 128)])
                    if len(idx) else np.zeros((0, NMAX), np.float32))

        def hlw(sc, idx):
            return float(np.mean([np.log1p(max(float(np.mean(
                FWD1[d][np.argsort(-np.where(VALID[d], sc[j], -1e9))[:TOP_K]])), -0.95))
                for j, d in enumerate(idx)]))

        def train(tr, ho, seed):
            torch.manual_seed(seed); rng = np.random.default_rng(seed)
            m = Model(); opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR/20)
            best, bep, bad, swa, sn = -1e9, 0, 0, None, 0
            bsd = {k: t.detach().clone() for k, t in m.state_dict().items()}
            for ep in range(EPOCHS):
                m.train(); perm = rng.permutation(tr)
                for i in range(0, len(perm), BATCH):
                    c = perm[i:i+BATCH]; opt.zero_grad()
                    l = lam(m(Xt[c], Vt[c]), Gt[c], Rt[c], Vt[c])
                    if torch.isfinite(l) and l.requires_grad:
                        l.backward(); nn.utils.clip_grad_norm_(m.parameters(), CLIP); opt.step()
                sch.step()
                v = hlw(sc_idx(m, ho), ho)
                if v > best:
                    best, bep, bad = v, ep, 0
                    bsd = {k: t.detach().clone() for k, t in m.state_dict().items()}
                    swa = {k: t.detach().clone() for k, t in m.state_dict().items()}; sn = 1
                else:
                    bad += 1
                    if sn and bad <= SWA_AFTER:
                        for k, t in m.state_dict().items(): swa[k] = swa[k]+t.detach()
                        sn += 1
                    if bad >= PATIENCE: break
            cand = [(bsd, best)]
            if sn > 1:
                av = {k: (t/sn if t.is_floating_point() else t) for k, t in swa.items()}
                m.load_state_dict(av); cand.append((av, hlw(sc_idx(m, ho), ho)))
            p = max(cand, key=lambda c: c[1]); m.load_state_dict(p[0])
            return m, p[1], bep

        folds, t = [], BURN
        while t+EMBARGO < D:
            te = min(t+RETRAIN, D); folds.append((t, t+EMBARGO, te)); t = te
        sc, dg = {}, []
        for fi, (a1, b0, b1) in enumerate(folds):
            t0 = _t.time(); ta = np.arange(0, a1)
            ho, tr = ta[-HOLD:], ta[:-HOLD-EMBARGO]; te = np.arange(b0, b1)
            if len(tr) < 300 or len(te) == 0: continue
            bs, es, rk = [], [], []
            for s in SEEDS:
                m, bv, be = train(tr, ho, s); bs.append(bv); es.append(be)
                o = sc_idx(m, te); r = np.full_like(o, np.nan, dtype=np.float64)
                for j, d in enumerate(te):
                    v = VALID[d]; r[j, v] = pd.Series(o[j, v]).rank(pct=True).to_numpy()
                rk.append(r)
            av = np.nanmean(np.stack(rk), 0)
            for j, d in enumerate(te): sc[d] = av[j]
            dg.append({"fold": fi, "hold": float(np.mean(bs)),
                       "sd": float(np.std(bs, ddof=1)), "ep": float(np.mean(es))})
            print(f"[HB] {tag} fold {fi:2d} tr={len(tr)} hold={np.mean(bs):+.5f} "
                  f"sd={np.std(bs, ddof=1):.5f} ep={np.mean(es):.1f} {_t.time()-t0:.0f}s", flush=True)
        S[tag], DG[tag] = sc, dg
        rows = []
        for d in sorted(sc):
            v = VALID[d]
            rows.append(pd.DataFrame({"date": dates[d], "symbol": SYM[d][v], "score": sc[d][v],
                                      "mwg": MWG[d][v], "fwd1": FWD1[d][v]}))
        pd.concat(rows, ignore_index=True).to_parquet(out/f"ctx2_{tag}_scores.parquet", index=False)
        quant_vol.commit(); print(f"[HB] CHECKPOINTED {tag}", flush=True)

    oos = sorted(S[ARMS[0][0]])
    yrs = (dates[oos[-1]]-dates[oos[0]]).days/365; py = len(oos)/yrs
    def book(get, bps=COST_BPS):
        gr, to = [], []; prev = set()
        for d in oos:
            v = VALID[d]; s = np.where(v, np.nan_to_num(get(d), nan=-1e9), -1e9)
            tp = np.argsort(-s)[:TOP_K]; gr.append(float(np.mean(FWD1[d][tp])))
            sy = set(SYM[d][tp]); to.append(len(sy ^ prev)/max(len(sy),1)); prev = sy
        gr = np.asarray(gr); to = np.asarray(to); net = gr-to*bps/1e4
        eq = np.cumprod(1+net); vol = net.std(ddof=1)*np.sqrt(py)
        dd = 1-eq/np.maximum.accumulate(eq)
        return {"net_sharpe": float(net.mean()*py/vol),
                "gross_sharpe": float(gr.mean()*py/(gr.std(ddof=1)*np.sqrt(py))),
                "net_cagr": float(eq[-1]**(1/yrs)-1), "max_dd": float(dd.max()),
                "turnover": float(to.mean()), "mult": float(eq[-1]), "_eq": eq, "_net": net}

    RES = {"CSRT + contesto data": book(lambda d: S["ctx"][d]),
           "CSRT base": book(lambda d: S["base"][d]),
           "MWG daily": book(lambda d: MWG[d])}
    for k, v in RES.items():
        print(f"[HB] {k:<18} netSh {v['net_sharpe']:.3f} grossSh {v['gross_sharpe']:.3f} "
              f"CAGR {v['net_cagr']:.1%} DD {v['max_dd']:.1%} {v['mult']:.1f}x", flush=True)

    # ---- pre-registered instruments -------------------------------------
    FOR = {}
    for tag in [a[0] for a in ARMS]:
        rh, cs_, ms_ = [], [], []
        for d in oos:
            v = VALID[d]
            s = pd.Series(S[tag][d][v]); m_ = pd.Series(MWG[d][v])
            rh.append(float(s.corr(m_, method="spearman")))
            ct = set(np.array(SYM[d][v])[np.argsort(-S[tag][d][v])[:TOP_K]])
            mt = set(np.array(SYM[d][v])[np.argsort(-MWG[d][v])[:TOP_K]])
            sy = np.array(SYM[d][v]); fw = FWD1[d][v]
            oc = [i for i, x in enumerate(sy) if x in ct-mt]
            om = [i for i, x in enumerate(sy) if x in mt-ct]
            if oc: cs_.append(float(fw[oc].mean()))
            if om: ms_.append(float(fw[om].mean()))
        FOR[tag] = {"rho_vs_mwg": float(np.mean(rh)),
                    "ret_model_only": float(np.mean(cs_)), "ret_mwg_only": float(np.mean(ms_)),
                    "gap_per_yr": float((np.mean(cs_)-np.mean(ms_))*365)}
        print(f"[HB] FORENSIC {tag}: rho={FOR[tag]['rho_vs_mwg']:.3f} "
              f"model-only {FOR[tag]['ret_model_only']:+.5f} mwg-only {FOR[tag]['ret_mwg_only']:+.5f} "
              f"gap {FOR[tag]['gap_per_yr']:+.1%}/yr", flush=True)

    rng = np.random.default_rng(0); n, B, L = len(oos), 5000, 40
    ix = []
    for _ in range(B):
        o = []
        while len(o) < n:
            st = rng.integers(0, n); ln = rng.geometric(1/L); o.extend(((st+np.arange(ln)) % n).tolist())
        ix.append(np.array(o[:n]))
    sh = lambda x: x.mean()*py/(x.std(ddof=1)*np.sqrt(py))
    boot = {}
    for a, b in [("CSRT + contesto data", "CSRT base"),
                 ("CSRT + contesto data", "MWG daily"),
                 ("CSRT base", "MWG daily")]:
        ra, rb = RES[a]["_net"], RES[b]["_net"]
        dv = np.array([sh(ra[i])-sh(rb[i]) for i in ix]); lo, hi = np.percentile(dv, [2.5, 97.5])
        boot[f"{a} - {b}"] = {"obs": float(sh(ra)-sh(rb)), "lo": float(lo), "hi": float(hi),
                              "p": float((dv > 0).mean())}
        print(f"[HB] {a} - {b}: Δ={sh(ra)-sh(rb):+.3f} CI[{lo:+.3f},{hi:+.3f}] "
              f"P={float((dv>0).mean()):.3f}", flush=True)

    payload = {"arms": [list(a) for a in ARMS], "label_h": LABEL_H, "oos_days": len(oos),
               "start": str(dates[oos[0]].date()), "end": str(dates[oos[-1]].date()),
               "results": {k: {a: b for a, b in v.items() if not a.startswith("_")}
                           for k, v in RES.items()},
               "forensic": FOR, "bootstrap": boot, "diag": DG}
    fig, ax = plt.subplots(figsize=(13, 7))
    for (nm, r), c in zip(RES.items(), ["#7c3aed", "#f59e0b", "#111827"]):
        ax.plot([dates[d] for d in oos], r["_eq"], lw=1.6, color=c,
                label=f"{nm} — Sharpe {r['net_sharpe']:.2f} | {r['mult']:.0f}x")
    ax.set_yscale("log"); ax.set_ylabel("Equity OOS, net 10bps (log)")
    ax.set_title("Statistiche di data restituite al modello\n"
                 f"daily rebalance, h=3 label, top-{TOP_K} equal weight | "
                 f"{payload['start']} → {payload['end']}", fontsize=12)
    ax.legend(loc="upper left", fontsize=9); ax.grid(alpha=.25, which="both")
    fig.tight_layout(); png = out/"ctx2.png"; fig.savefig(png, dpi=140); plt.close(fig)
    (out/"ctx2_result.json").write_text(json.dumps(payload, indent=2))
    quant_vol.commit()
    return {"payload": payload}
