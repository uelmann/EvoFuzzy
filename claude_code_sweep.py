"""
CLAUDE CODE — INTERNALS SWEEP, screened on the sensitive instrument.

Seven hypotheses have now been tested one at a time against OOS net Sharpe, whose
paired SE here is ~0.16 (detection threshold +0.32). Any knob worth 0.02-0.05 is
invisible to that test, so testing knobs one at a time against it is guaranteed to be
inconclusive — which is exactly what kept happening.

This run changes the INSTRUMENT. The inner-holdout book log-wealth is computed every
epoch of every fold already, and its measured seed dispersion is 0.0001-0.0006 —
two to three orders of magnitude more sensitive than OOS Sharpe. So: screen many
internal variants on HOLDOUT, spend no OOS at all, and only the winner goes to OOS
afterwards for confirmation.

What is actually inside the model today: ONE nn.GELU per block, two blocks. Two
nonlinearities in the whole network, plus attention softmaxes and three LayerNorms.

Variants swept (screened on 6 folds x 2 seeds, holdout only):
  activation  gelu / swiglu / tanh / relu
              swiglu is the one that is structurally different, not just a different
              curve: (Swish(xW) * xV)W2 contains an ELEMENTWISE PRODUCT of two
              projections, i.e. a genuine multiplicative interaction — the capability
              we identified as missing and never actually gave the network.
  dropout     0.0 / 0.1 / 0.2 / 0.3   (at ~630 effective examples this is the single
              biggest regularisation lever, and 0.2 was never tuned, only assumed)
  d_ff        1x / 2x / 4x of d_model

Reported per variant: mean holdout log-wealth across folds, its seed sd, and the
paired difference against the baseline (gelu / 0.2 / 2x) on the SAME folds and seeds.

BACKTEST ONLY. CPU only.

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
CHANS, D_MODEL, N_BLOCKS = (0, 1), 16, 2        # frozen: the best config so far (6ch)
SCREEN_FOLDS, SCREEN_SEEDS = 6, (42, 43)
# (tag, activation, dropout, ff_mult)
VARIANTS = (
    ("base   gelu/0.2/2x", "gelu",   0.2, 2),
    ("swiglu/0.2/2x",      "swiglu", 0.2, 2),
    ("tanh  /0.2/2x",      "tanh",   0.2, 2),
    ("relu  /0.2/2x",      "relu",   0.2, 2),
    ("gelu  /0.0/2x",      "gelu",   0.0, 2),
    ("gelu  /0.1/2x",      "gelu",   0.1, 2),
    ("gelu  /0.3/2x",      "gelu",   0.3, 2),
    ("gelu  /0.2/1x",      "gelu",   0.2, 1),
    ("gelu  /0.2/4x",      "gelu",   0.2, 4),
    ("swiglu/0.1/2x",      "swiglu", 0.1, 2),
)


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

    Vt = torch.from_numpy(VALID); Rt = torch.from_numpy(REL)
    Gt = torch.from_numpy(((2.0**REL-1.0)*VALID).astype(np.float32)); NEG = -1e9

    def ndcg(s, rel, v, k=TOP_K):
        s, r = s[v], rel[v]
        if s.size == 0: return 0.0
        g = 2.0**r-1.0; d = 1.0/np.log2(np.arange(2, s.size+2))
        i = (np.sort(g)[::-1][:k]*d[:k]).sum()
        return float((g[np.argsort(-s)][:k]*d[:k]).sum()/i) if i > 0 else 0.0

    def train(tr, ho, seed, Model, DROPOUT):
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
            with torch.no_grad():
                m.eval()
                sc = np.concatenate([m(Xt[ho[i:i+128]], Vt[ho[i:i+128]]).numpy()
                                     for i in range(0, len(ho), 128)])
            v = float(np.mean([np.log1p(max(float(np.mean(
                FWD1[dd][np.argsort(-np.where(VALID[dd], sc[jj], -1e9))[:TOP_K]])), -0.95))
                for jj, dd in enumerate(ho)]))
            if v > best:
                best, bep, bad = v, ep, 0
                bsd = {k: t.detach().clone() for k, t in m.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE: break
        m.load_state_dict(bsd)
        return m, best, bep

    def make_model(n_in, D_MODEL, N_BLOCKS, act="gelu", DROPOUT=0.2, ffm=2):
        D_FF = D_MODEL * ffm
        class SwiGLU(nn.Module):
            def __init__(s, d, h):
                super().__init__(); s.w = nn.Linear(d, h); s.v = nn.Linear(d, h)
            def forward(s, x):
                return F.silu(s.w(x)) * s.v(x)          # elementwise PRODUCT
        def ffn(d, h, p):
            if act == "swiglu":
                return nn.Sequential(SwiGLU(d, h), nn.Dropout(p), nn.Linear(h, d))
            a = {"gelu": nn.GELU, "tanh": nn.Tanh, "relu": nn.ReLU}[act]()
            return nn.Sequential(nn.Linear(d, h), a, nn.Dropout(p), nn.Linear(h, d))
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

    sel = np.array(CHANS)
    Xt = torch.from_numpy(np.ascontiguousarray(
        XA[:,:,:,0,:][:,:,:,sel].reshape(D, NMAX, NF*len(sel))))
    n_in = NF*len(sel)

    folds, t = [], BURN
    while t+EMBARGO < D:
        te = min(t+RETRAIN, D); folds.append((t, t+EMBARGO, te)); t = te
    step = max(1, len(folds)//SCREEN_FOLDS)
    screen = folds[::step][:SCREEN_FOLDS]
    print(f"[HB] screening on {len(screen)} of {len(folds)} folds x {len(SCREEN_SEEDS)} seeds, "
          f"HOLDOUT ONLY — no OOS spent", flush=True)

    RESULTS = {}
    for tag, act, dp, ffm in VARIANTS:
        Model = make_model(n_in, D_MODEL, N_BLOCKS, act, dp, ffm)
        npar = sum(p.numel() for p in Model().parameters())
        t0 = _t.time(); per_fold = []
        for fi, (a1, b0, b1) in enumerate(screen):
            ta = np.arange(0, a1); ho, tr = ta[-HOLD:], ta[:-HOLD-EMBARGO]
            if len(tr) < 300: continue
            vals = []
            for s in SCREEN_SEEDS:
                m, bv, be = train(tr, ho, s, Model, dp)
                vals.append(bv)
            per_fold.append((float(np.mean(vals)), float(np.std(vals, ddof=1))))
        hv = np.array([p[0] for p in per_fold])
        RESULTS[tag] = {"holdout": float(hv.mean()), "per_fold": hv.tolist(),
                        "seed_sd": float(np.mean([p[1] for p in per_fold])), "params": int(npar)}
        print(f"[HB] {tag:<20} holdout={hv.mean():+.6f} seed_sd={RESULTS[tag]['seed_sd']:.6f} "
              f"params={npar:,} {_t.time()-t0:.0f}s", flush=True)

    base = np.array(RESULTS["base   gelu/0.2/2x"]["per_fold"])
    print(f"\n[HB] {'variante':<20}{'holdout':>11}{'vs base':>11}{'t appaiato':>12}", flush=True)
    rank = []
    for tag, r in RESULTS.items():
        v = np.array(r["per_fold"]); d_ = v - base
        t_ = float(d_.mean()/(d_.std(ddof=1)/np.sqrt(len(d_)))) if len(d_) > 1 and d_.std() > 0 else 0.0
        r["delta_vs_base"] = float(d_.mean()); r["t_paired"] = t_
        rank.append((r["holdout"], tag))
        print(f"[HB] {tag:<20}{r['holdout']:>11.6f}{d_.mean():>+11.6f}{t_:>12.2f}", flush=True)
    rank.sort(reverse=True)
    print(f"\n[HB] VINCITORE: {rank[0][1]}  (holdout {rank[0][0]:+.6f})", flush=True)
    (out/"sweep_result.json").write_text(json.dumps(
        {"variants": RESULTS, "winner": rank[0][1], "screen_folds": len(screen),
         "seeds": list(SCREEN_SEEDS)}, indent=2))
    quant_vol.commit()
    return {"payload": {"variants": RESULTS, "winner": rank[0][1]}}


def _unused():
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

    RES = {"CSRT phi3tiny (3ch, 660p)": book(lambda d: S["phi3tiny"][d]),
           "CSRT phi3 (3ch)": book(lambda d: S["phi3"][d]),
           "CSRT now6 (6ch)": book(lambda d: S["now6"][d]),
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
    for a, b in [("CSRT phi3 (3ch)", "CSRT now6 (6ch)"),
                 ("CSRT phi3tiny (3ch, 660p)", "CSRT phi3 (3ch)"),
                 ("CSRT phi3tiny (3ch, 660p)", "MWG daily"),
                 ("CSRT phi3 (3ch)", "MWG daily")]:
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
    for (nm, r), c in zip(RES.items(), ["#7c3aed", "#0891b2", "#f59e0b", "#111827"]):
        ax.plot([dates[d] for d in oos], r["_eq"], lw=1.6, color=c,
                label=f"{nm} — Sharpe {r['net_sharpe']:.2f} | {r['mult']:.0f}x")
    ax.set_yscale("log"); ax.set_ylabel("Equity OOS, net 10bps (log)")
    ax.set_title("SHRINKAGE — fewer channels, fewer parameters\n"
                 f"daily rebalance, h=3 label, top-{TOP_K} equal weight | "
                 f"{payload['start']} → {payload['end']}", fontsize=12)
    ax.legend(loc="upper left", fontsize=9); ax.grid(alpha=.25, which="both")
    fig.tight_layout(); png = out/"shrink.png"; fig.savefig(png, dpi=140); plt.close(fig)
    (out/"shrink_result.json").write_text(json.dumps(payload, indent=2))
    quant_vol.commit()
    return {"payload": payload}
