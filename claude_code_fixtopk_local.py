"""
CLAUDE CODE — WHY does the v5 objective die on daily? Instrumented, EXACT v5 model.

This is the first time the ACTUAL weekly winner runs on daily. The alpha and curvature
sweeps used the lean MLP, not this: here it is CSRT WITH attention and 12 channels, the
configuration that scored 1.149 against MWG's 1.048 on weekly.

FIVE EXPLANATIONS FOR THE DAILY FAILURE, ALL REFUTED BY MEASUREMENT:
  1/2  "the variance term dominates the mean at h=1" — E[R]/(Var/2) = 2.90 at h=1 vs
       2.75 at h=7. Invariant. (I made this argument twice.)
  3    "standardise the argument by sigma" — made BOTH protocols worse; the alpha sweep
       then preferred alpha=0 on both.
  4    "sweep the curvature" — c varied 16x (0.25 to 4.0); daily negative at every value,
       gross Sharpe 0.04-0.16.
  5    "daily returns are more leptokurtic" — excess kurtosis 6.2 vs 6.2, |z|>5 0.32% vs
       0.34%, max-mover share 38.9% vs 39.1%. All invariant.

Every distributional property of the labels is horizon-invariant, so the cause is not a
mathematical property of the objective. What remains is TRAINING DYNAMICS. The soft-top-k
objective has a degenerate fixed point:

    scores collapse -> soft_topk_w ~ uniform -> the basket BECOMES the universe
    -> R_basket - R_universe -> 0 -> loss flat -> gradient vanishes -> stays collapsed

LambdaRank has no such trap (pairwise comparisons stay informative at close scores), and
daily takes ~7x more gradient steps per epoch, i.e. seven times the chance to fall in.
Gross Sharpe 0.04 is the signature of a COLLAPSED model, not a mis-optimised one.

TWO INSTRUMENTS, logged per fold:
  score_sd   cross-sectional std of the RAW scores, before any rank transform
  eff_k      effective basket size 1/sum(w^2) of the soft top-k weights.
             ~5 = selecting properly;  -> ~40 = the basket IS the universe, collapsed.

PRE-REGISTERED: if collapse is the mechanism, eff_k on daily must drift toward the
universe size while weekly stays near 5.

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

APP_NAME, VOL_Q = "claude-code", "quant-baseline"

import os as _os; _B = _os.path.dirname(_os.path.abspath(__file__))
PANEL = _os.path.join(_B, "data/panel.parquet")
OUT_DIR = _os.path.join(_B, "reports")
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
SOFT_TAU, RANK_AUX = 0.35, 0.2
PEN_W = 0.05                      # weight of the one-sided (eff_k/k - 1)^2 barrier
ARMS = ("base", "pen", "hard")
# (tag, label horizon in DAYS, rebalance step in DAYS, burn/retrain/embargo/hold in STEPS)
CFG = (("A h=1 daily",  1, 1, 1456, 182, 5, 260),
       ("B h=7 weekly", 7, 7,  208,  26, 1,  37))


def fixtopk() -> dict:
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

    class Block(nn.Module):
        def __init__(s):
            super().__init__()
            s.l1, s.l2 = nn.LayerNorm(D_MODEL), nn.LayerNorm(D_MODEL)
            s.at = nn.MultiheadAttention(D_MODEL, 2, dropout=DROPOUT, batch_first=True)
            s.ff = nn.Sequential(nn.Linear(D_MODEL, D_FF), nn.GELU(),
                                 nn.Dropout(DROPOUT), nn.Linear(D_FF, D_MODEL))
            s.do = nn.Dropout(DROPOUT)
        def forward(s, h, pad):
            a = s.l1(h)
            h = h + s.do(s.at(a, a, a, key_padding_mask=pad, need_weights=False)[0])
            return h + s.do(s.ff(s.l2(h)))

    class MLP(nn.Module):                     # name kept; this is the v5 CSRT
        def __init__(s):
            super().__init__(); s.inp = nn.Linear(NF*4, D_MODEL)
            s.bl = nn.ModuleList([Block() for _ in range(N_BLOCKS)])
            s.ln = nn.LayerNorm(D_MODEL); s.head = nn.Linear(D_MODEL, 1)
        def forward(s, x, valid):
            pad = ~valid; h = s.inp(x)
            for b in s.bl: h = b(h, pad)
            return s.head(s.ln(h)).squeeze(-1).masked_fill(pad, NEG)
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

    def hard_topk_w(scores, valid, k=TOP_K, tau=SOFT_TAU):
        """Straight-through top-k: the FORWARD pass holds exactly k names at 1/k, the
           BACKWARD pass borrows the soft gradient. Cardinality is k by construction, so
           the degenerate 'basket becomes the universe' fixed point cannot be reached.
           It also closes the train/deploy gap: today the loss sees a soft ~16-name basket
           while the book is run on 5 hard names."""
        ws = soft_topk_w(scores, valid, k, tau)
        sn = scores.masked_fill(~valid, -1e9)
        hardm = torch.zeros_like(ws).scatter_(1, torch.topk(sn, k, 1).indices, 1.0 / k)
        return hardm + (ws - ws.detach())        # value = hard, gradient = soft

    def diagnose(m, idx, Xt, Vt):
        """score_sd = cross-sectional std of RAW scores; eff_k = 1/sum(w^2) of soft weights."""
        m.eval(); sds, eks = [], []
        with torch.no_grad():
            for i in range(0, len(idx), 128):
                c = idx[i:i+128]
                s = m(Xt[c], Vt[c]); v = Vt[c]
                sm = s.masked_fill(~v, float("nan"))
                sds.append(float(np.nanmean(sm.numpy().std(axis=1, where=v.numpy()))))
                w = soft_topk_w(s, v)
                eks.append(float((1.0/(w**2).sum(1).clamp_min(1e-9)).mean()))
        return float(np.mean(sds)), float(np.mean(eks))

    def rel_growth(s, fwd, valid, ru, gain, rel, arm):
        """v5 'rel' loss: the market term sits INSIDE the log. `arm` picks how the basket
           is formed, which is the only thing that differs across the three arms."""
        w = hard_topk_w(s, valid) if arm == "hard" else soft_topk_w(s, valid)
        rp = (w * fwd * valid.float()).sum(1)
        L_ = -torch.log1p((rp - ru).clamp(-0.95, 10.0)).mean() + RANK_AUX * lam(s, gain, rel, valid)
        if arm == "pen":
            eff = 1.0 / (w ** 2).sum(1).clamp_min(1e-9)          # effective basket size
            L_ = L_ + PEN_W * torch.relu(eff / TOP_K - 1.0).pow(2).mean()   # one-sided barrier
        return L_

    ALL, DIAG = {}, []
    for tag, H, STEP, BURN, RETR, EMB, HOLD in CFG:
        print(f"[HB] ===== {tag} : etichetta {H}g, ribilancio ogni {STEP}g =====", flush=True)
        start = max(WINDOW, STD_WIN, LAG_L)+1
        grid = np.arange(start, T-H, STEP); grid = grid[tr_ok[grid].sum(1) >= 10]
        D = len(grid); NMAX = int(tr_ok[grid].sum(1).max()); dates = close.index[grid]
        print(f"[HB] {D} punti di ribilancio, {dates[0].date()} -> {dates[-1].date()}", flush=True)

        X = np.zeros((D, NMAX, NF*4), np.float32)      # v5 channels: z, Phi, 1-Phi, tent
        VALID = np.zeros((D, NMAX), bool)
        FWD = np.zeros((D, NMAX), np.float32); REL = np.zeros((D, NMAX), np.int64)
        SYM = np.full((D, NMAX), "", dtype=object); MWG = np.full((D, NMAX), np.nan)
        RU = np.zeros(D, np.float32)
        for j, t in enumerate(grid):
            idx = np.flatnonzero(tr_ok[t]); n = len(idx); gm = []
            for k in range(NF):
                a = FEAT[k][t, idx]; sd = a.std()
                z = np.clip((a-a.mean())/sd, -5, 5) if sd > 0 else np.zeros_like(a)
                hi = nmr.cdf(z)
                X[j,:n,4*k] = z; X[j,:n,4*k+1] = hi
                X[j,:n,4*k+2] = 1.0-hi; X[j,:n,4*k+3] = 1.0-np.abs(2*hi-1)
                gm.append(hi)
            VALID[j,:n] = True
            r = np.nan_to_num(px[t+H, idx]/px[t, idx]-1.0, nan=0.0)   # label AND book: same H
            FWD[j,:n] = r.astype(np.float32); RU[j] = float(r.mean())
            REL[j,:n] = np.clip(np.floor(pd.Series(r).rank(pct=True).to_numpy()*5), 0, 4).astype(np.int64)
            SYM[j,:n] = symbols[idx]; MWG[j,:n] = gm[0]*gm[1]*(1-gm[2])

        Xt = torch.from_numpy(X); Vt = torch.from_numpy(VALID); Rt = torch.from_numpy(REL)
        Ft = torch.from_numpy(FWD); Ut = torch.from_numpy(RU)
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

        def train(tr, ho, seed, arm):
            torch.manual_seed(seed); rng = np.random.default_rng(seed)
            m = MLP(); opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR/20)
            best, bad, swa, sn = -1e9, 0, None, 0
            bsd = {k: t.detach().clone() for k, t in m.state_dict().items()}
            for ep in range(EPOCHS):
                m.train(); perm = rng.permutation(tr)
                for i in range(0, len(perm), BATCH):
                    c = perm[i:i+BATCH]; opt.zero_grad()
                    l = rel_growth(m(Xt[c], Vt[c]), Ft[c], Vt[c], Ut[c], Gt[c], Rt[c], arm)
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
        for ARM in ARMS:
          import pickle as _pk
          _ck = Path(OUT_DIR) / f"ck_{tag.split()[0]}_{ARM}.pkl"
          if _ck.exists():
              S, _dg = _pk.loads(_ck.read_bytes())
              DIAG.extend(_dg); SA[ARM] = S
              print(f"[HB] {tag} [{ARM}] ripreso da checkpoint ({len(S)} date)", flush=True)
              continue
          S = {}
          _d0 = len(DIAG)
          for fi, (a1, b0, b1) in enumerate(folds):
              t0 = _t.time(); ta = np.arange(0, a1)
              ho, tr = ta[-HOLD:], ta[:-HOLD-EMB]; te = np.arange(b0, b1)
              if len(tr) < 60 or len(te) == 0: continue
              rk = []
              for sd_ in SEEDS:
                  for bag in range(N_BAG):
                      m = train(tr, ho, sd_*100+bag, ARM); o = sc_idx(m, te)
                      r = np.full_like(o, np.nan, dtype=np.float64)
                      for j, d in enumerate(te):
                          v = VALID[d]; r[j, v] = pd.Series(o[j, v]).rank(pct=True).to_numpy()
                      rk.append(r)
              av = np.nanmean(np.stack(rk), 0)
              for j, d in enumerate(te): S[d] = av[j]
              ssd, ek = diagnose(m, te, Xt, Vt)
              DIAG.append({"tag": tag, "arm": ARM, "fold": fi, "score_sd": ssd,
                           "eff_k": ek, "n_univ": float(VALID[te].sum(1).mean())})
              if fi % 3 == 0:
                  print(f"[HB] {tag} [{ARM}] fold {fi:2d} soft_eff_k={ek:.1f}/"
                        f"{VALID[te].sum(1).mean():.0f} sd={ssd:.4f} {_t.time()-t0:.0f}s", flush=True)

          SA[ARM] = S
          _ck.write_bytes(_pk.dumps((S, DIAG[_d0:])))
          print(f"[HB] {tag} [{ARM}] checkpoint salvato -> {_ck.name}", flush=True)
        oos = sorted(SA[ARMS[0]])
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
        R = {a: book(lambda d, a=a: SA[a][d]) for a in ARMS}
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
        for a_ in ARMS:
            ra, rb = R[a_]["_net"], R["MWG"]["_net"]
            dv = np.array([sh(ra[i_])-sh(rb[i_]) for i_ in ix]); lo, hi = np.percentile(dv, [2.5, 97.5])
            bt[a_] = {"delta": float(sh(ra)-sh(rb)), "ci": [float(lo), float(hi)],
                      "p": float((dv > 0).mean())}
            print(f"[HB] {tag} | {a_:<4} - MWG: Δ={sh(ra)-sh(rb):+.3f} "
                  f"CI[{lo:+.3f},{hi:+.3f}] P={float((dv>0).mean()):.3f}", flush=True)
        ALL[tag] = {"results": {k: {a: b for a, b in v.items() if not a.startswith("_")}
                                for k, v in R.items()},
                    "boot": bt, "n": len(oos),
                    "start": str(dates[oos[0]].date()), "end": str(dates[oos[-1]].date()),
                    "_R": R}

    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    for i, (tag, A) in enumerate(ALL.items()):
        for (nm, r), c in zip(A["_R"].items(), ["#94a3b8", "#0891b2", "#059669", "#111827"]):
            ax[i].plot(r["_d"], r["_eq"], lw=1.6, color=c,
                       label=f"{nm} — Sharpe {r['net_sharpe']:.2f} | {r['mult']:.0f}x")
        ax[i].set_yscale("log"); ax[i].set_title(tag, fontsize=12)
        ax[i].legend(loc="upper left", fontsize=9); ax[i].grid(alpha=.25, which="both")
        ax[i].set_ylabel("Equity OOS, net 10bps (log)")
    fig.suptitle("v5 CSRT + rel log-wealth — riparare il collasso del soft-top-k: base / penalita / hard straight-through", fontsize=13, y=1.02)
    fig.tight_layout(); png = out/"fixtopk.png"; fig.savefig(png, dpi=140, bbox_inches="tight"); plt.close(fig)
    (out/"fixtopk_diag.json").write_text(json.dumps(DIAG, indent=2))
    print("\n[HB] ========== DIAGNOSI COLLASSO ==========", flush=True)
    for tag in sorted(set(d["tag"] for d in DIAG)):
        for arm in ARMS:
            dd = [d for d in DIAG if d["tag"] == tag and d.get("arm") == arm]
            if not dd: continue
            print(f"[HB] {tag} [{arm:<4}]: soft_eff_k medio {np.mean([d['eff_k'] for d in dd]):5.1f} "
                  f"su {np.mean([d['n_univ'] for d in dd]):.0f} | deriva "
                  f"{dd[0]['eff_k']:.1f} -> {dd[-1]['eff_k']:.1f} | "
                  f"score_sd {np.mean([d['score_sd'] for d in dd]):.4f}", flush=True)
    (out/"fixtopk_result.json").write_text(json.dumps(
        {k: {a: b for a, b in v.items() if a != "_R"} for k, v in ALL.items()}, indent=2))
    return {"ok": True}


if __name__ == "__main__":
    fixtopk()
