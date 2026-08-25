"""
CLAUDE CODE — AXIAL v2: the v1 failure was optimisation, not architecture.

v1 result: net Sharpe -0.352, GROSS -0.148 — worse than the flat CSRT (+0.541) it
was meant to replace. The diagnostic said why: mean best_epoch across folds was
0.3 / 2.3 / 4.3 / 7.7 out of 50. The model peaked essentially AT INITIALISATION and
training made it worse. A gross Sharpe below zero is not "learned noise", it is
learned wrongness.

Three fixes, each aimed at a stated cause:

  1. DEPTH WITHOUT OPTIMISATION CARE. The axial block runs FOUR attention ops plus
     two FFNs per two layers, against the flat model's two plus two — I doubled the
     effective depth and left LR at 1e-3 with no warmup. Now: LR 2e-4, 5-epoch
     linear warmup, cosine after.

  2. RESIDUALS AT FULL SCALE. With every branch contributing at scale from step 0,
     the first few updates throw the net out of the good region and cosine decay
     never brings it back — exactly the "peak at init then degrade" signature.
     Now: LayerScale (CaiT, arXiv:2103.17239) — a per-channel learnable scalar on
     EVERY residual branch, initialised at 1e-4, so the network starts as a near
     identity map and grows its own depth only where that helps.

  3. UNTESTED ASSUMPTION: is the feature axis doing anything at all with only 3
     tokens? A softmax over 3 items has very little to select. This run MEASURES
     it: mean attention entropy on both axes, against their ceilings
     log(3) = 1.0986 and log(~40) = 3.689 nats. If feature entropy sits at the
     ceiling the axis is computing a plain average and the whole idea only starts
     paying once more features exist.

Label is h=3 (not v1's h=1): the flat model already showed h=3 beats h=1 by +0.40
net Sharpe, so testing an architecture at the worse label handicapped both sides.
Comparison targets: flat CSRT h=3 = 0.938, MWG daily = 1.344.

CLAUDE CODE — AXIAL: attention over FEATURES as well as over ASSETS.

The structural defect of every CSRT so far: the 12 channels were flattened by a
Linear(12->16) at the very first layer, so individual features stopped existing
and attention ran ONLY across assets. The model therefore had no axis on which to
ask "which combination of ret14 / ret28 / std63 matters for THIS asset" — that
question was answered once, by fixed first-layer weights. It is why it never found
rules: it had nowhere to look for them.

Here every (asset, feature) pair is a TOKEN on a 2-D grid, and attention alternates
over both axes:

    feature axis  -> inside one asset, features attend to each other.
                     THIS is where rules form, and because the attention weights
                     are computed from that asset's own memberships, EVERY ASSET
                     GETS ITS OWN RULE.
    asset axis    -> for one feature, assets attend to each other: cross-sectional
                     context, "high by this week's standards".

WHY LOG-MEMBERSHIP CHANNELS MATTER HERE. Attention computes sum_j alpha_ij * v_j.
If v carries log-memberships then

    sum_j alpha_ij * log(mu_j)  =  log( prod_j mu_j ** alpha_ij )

so a weighted SUM in log space IS a weighted PRODUCT of memberships — attention on
the feature axis is literally a learned, context-dependent fuzzy AND with learned
exponents. MWG is the single point alpha = (1,1,1) on three fixed memberships,
identical for every asset; this family contains it and extends in every direction.
Division comes free: the V projection is unconstrained, so negative exponents are
representable. Additive rules stay available on the non-log channels running in
parallel.

Adding a feature later (funding, OI, basis) adds ONE TOKEN on the feature axis.
The architecture does not change — which is the whole point of the step plan.

Channels per (asset, feature): z, Phi(z), Phi(-z), tent(z), logPhi(z), logPhi(-z).
Label h=1 so the comparison against the flat CSRT (net Sharpe 0.541) is
single-variable: same grid, same label, same loss, same book. Only the shape of
the model changes.

BACKTEST ONLY. CPU only.
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

APP_NAME = "claude-code"
VOL_Q = "quant-baseline"
quant_vol = modal.Volume.from_name(VOL_Q, create_if_missing=True)

image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("numpy", "pandas==2.2.2", "pyarrow", "scipy", "matplotlib", "torch==2.4.1")
         .env({"PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "8"}))
app = modal.App(APP_NAME, image=image)

PANEL = "/data/quant/btcb/full/panel.parquet"
OUT_DIR = "/data/quant/claude_code"

LAG_S, LAG_L, STD_WIN = 14, 28, 63
MCAP_TOP, WINDOW, NAN_FRAC, NAN_RECENT = 50, 200, 0.10, 4
PEG_STD_FLOOR = 0.002
STABLES = ["USDT", "USDC", "USDE", "USDS", "DAI", "BUSD", "TUSD", "FDUSD", "USDD",
           "PYUSD", "USDP", "GUSD", "LUSD", "FRAX", "SUSD", "USDX", "EURT", "EURS",
           "STETH", "WBTC", "WETH", "WEETH", "WSTETH", "CBBTC", "RETH", "SOLVBTC",
           "BSC-USD", "USDT0", "USD1", "RLUSD", "BUIDL", "USDF", "USDG", "XAUT", "PAXG"]

TOP_K, COST_BPS, ANN = 5, 10.0, 365
LABEL_H = 3
BURN_DAYS, RETRAIN_EVERY, EMBARGO, INNER_HOLDOUT = 1456, 182, 5, 260

D_MODEL, N_HEADS, N_LAYERS, D_FF, DROPOUT = 16, 2, 2, 32, 0.20
EPOCHS, LR, WD, GRAD_CLIP, BATCH = 60, 2e-4, 1e-4, 1.0, 96
WARMUP, LS_INIT = 5, 1e-4
SEEDS, SWA_AFTER_BEST, PATIENCE = (42, 43, 44), 8, 15
C_IN = 6            # channels per (asset, feature)


@app.function(volumes={"/data/quant": quant_vol}, cpu=16.0, memory=65536, timeout=28800)
def run() -> dict:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np, pandas as pd, torch, time as _t
    import torch.nn as nn, torch.nn.functional as F
    from scipy.stats import norm as nmr

    torch.set_num_threads(8)
    out = Path(OUT_DIR); out.mkdir(parents=True, exist_ok=True)

    print("[HB] reading panel", flush=True)
    panel = pd.read_parquet(PANEL)
    pk = lambda *n: next(c for c in n if c in panel.columns)
    c_id, c_date, c_close = pk("id"), pk("date"), pk("close")
    c_mcap, c_sym = pk("mcap", "marketCap"), pk("symbol")
    panel[c_date] = pd.to_datetime(panel[c_date], utc=True).dt.normalize()
    panel[c_id] = panel[c_id].astype("int64")
    sym_map = panel.groupby(c_id)[c_sym].last().astype(str)

    close = panel.pivot_table(index=c_date, columns=c_id, values=c_close, aggfunc="last").sort_index()
    mcap = panel.pivot_table(index=c_date, columns=c_id, values=c_mcap, aggfunc="last")
    mcap = mcap.reindex(index=close.index, columns=close.columns)
    ids = np.asarray(close.columns)
    symbols = sym_map.reindex(ids).fillna("?").astype(str).to_numpy()
    T, N = close.shape
    px, mk = close.to_numpy(np.float64), mcap.to_numpy(np.float64)

    FEAT = [close.pct_change(LAG_S).to_numpy(np.float64),
            close.pct_change(LAG_L).to_numpy(np.float64),
            close.pct_change(1).rolling(STD_WIN).std().to_numpy(np.float64)]
    SIGN = [+1.0, +1.0, +1.0]          # raw z; direction is for the model to learn
    NF = len(FEAT)

    isna = close.isna()
    nan_win = isna.rolling(WINDOW).sum().to_numpy(np.float64)
    nan_10 = isna.rolling(10).sum().to_numpy(np.float64)
    srt = np.sort(mk, axis=1); cnt = (~np.isnan(mk)).sum(axis=1)
    thr = np.full(T, np.nan); ok = cnt >= MCAP_TOP
    thr[ok] = srt[np.arange(T)[ok], cnt[ok] - MCAP_TOP]
    tradable = ((nan_win < WINDOW * NAN_FRAC) & (nan_10 < NAN_RECENT) & (mk > thr[:, None])
                & ~np.isin(symbols, STABLES)[None, :] & ~(FEAT[2] < PEG_STD_FLOOR))
    for f in FEAT:
        tradable &= ~np.isnan(f)

    start = max(WINDOW, STD_WIN, LAG_L) + 1
    grid = np.arange(start, T - LABEL_H)
    grid = grid[tradable[grid].sum(1) >= 10]
    D = len(grid); NMAX = int(tradable[grid].sum(1).max())
    dates = close.index[grid]
    print(f"[HB] grid {D} dates {dates[0].date()} -> {dates[-1].date()} | Nmax={NMAX} | NF={NF}",
          flush=True)

    X = np.zeros((D, NMAX, NF, C_IN), np.float32)
    VALID = np.zeros((D, NMAX), bool)
    FWD = np.zeros((D, NMAX), np.float32); REL = np.zeros((D, NMAX), np.int64)
    SYM = np.full((D, NMAX), "", dtype=object); MWG = np.full((D, NMAX), np.nan)

    for j, t in enumerate(grid):
        idx = np.flatnonzero(tradable[t]); n = len(idx)
        gm = []
        for k, f in enumerate(FEAT):
            a = f[t, idx] * SIGN[k]
            sd = a.std()
            z = np.clip((a - a.mean()) / sd, -5, 5) if sd > 0 else np.zeros_like(a)
            hi = nmr.cdf(z)
            X[j, :n, k, 0] = z
            X[j, :n, k, 1] = hi
            X[j, :n, k, 2] = 1.0 - hi
            X[j, :n, k, 3] = 1.0 - np.abs(2.0 * hi - 1.0)
            X[j, :n, k, 4] = np.clip(nmr.logcdf(z), -8, 0) / 8.0
            X[j, :n, k, 5] = np.clip(nmr.logcdf(-z), -8, 0) / 8.0
            gm.append(hi)
        VALID[j, :n] = True
        r = np.nan_to_num(px[t + LABEL_H, idx] / px[t, idx] - 1.0, nan=0.0)
        FWD[j, :n] = r.astype(np.float32)
        REL[j, :n] = np.clip(np.floor(pd.Series(r).rank(pct=True).to_numpy() * 5), 0, 4).astype(np.int64)
        SYM[j, :n] = symbols[idx]
        MWG[j, :n] = gm[0] * gm[1] * (1.0 - gm[2])          # Phi(z14)*Phi(z28)*Phi(-z63)
        if j % 800 == 0:
            print(f"[HB] build {j}/{D}", flush=True)

    Xt, Vt = torch.from_numpy(X), torch.from_numpy(VALID)
    Rt = torch.from_numpy(REL)
    Gt = torch.from_numpy(((2.0 ** REL - 1.0) * VALID).astype(np.float32))
    NEG = -1e9

    def ndcg_np(s, rel, valid, k=TOP_K):
        s, r = s[valid], rel[valid]
        if s.size == 0: return 0.0
        g = 2.0 ** r - 1.0; d = 1.0 / np.log2(np.arange(2, s.size + 2))
        i = (np.sort(g)[::-1][:k] * d[:k]).sum()
        return float((g[np.argsort(-s)][:k] * d[:k]).sum() / i) if i > 0 else 0.0

    # ---------------- axial model ---------------------------------------
    def _entropy(w):
        p = w.clamp_min(1e-9)
        return float((-(p * p.log()).sum(-1)).mean())

    class MHA(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln = nn.LayerNorm(D_MODEL)
            self.a = nn.MultiheadAttention(D_MODEL, N_HEADS, dropout=DROPOUT, batch_first=True)
            self.do = nn.Dropout(DROPOUT)
            self.ls = nn.Parameter(torch.full((D_MODEL,), LS_INIT))   # LayerScale
            self.ent = None
        def forward(self, h, pad=None, collect=False):
            q = self.ln(h)
            o, w = self.a(q, q, q, key_padding_mask=pad,
                          need_weights=collect, average_attn_weights=True)
            if collect and w is not None:
                self.ent = _entropy(w)
            return h + self.do(self.ls * o)

    class AxialBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.feat, self.asset = MHA(), MHA()
            self.ln = nn.LayerNorm(D_MODEL)
            self.ff = nn.Sequential(nn.Linear(D_MODEL, D_FF), nn.GELU(),
                                    nn.Dropout(DROPOUT), nn.Linear(D_FF, D_MODEL))
            self.do = nn.Dropout(DROPOUT)
            self.ls = nn.Parameter(torch.full((D_MODEL,), LS_INIT))   # LayerScale
        def forward(self, h, pad, collect=False):       # h: (B, Na, Nf, d)
            B, Na, Nf, d = h.shape
            h = self.feat(h.reshape(B * Na, Nf, d), None, collect).reshape(B, Na, Nf, d)
            hs = h.permute(0, 2, 1, 3).reshape(B * Nf, Na, d)
            pm = pad.repeat_interleave(Nf, dim=0)
            h = self.asset(hs, pm, collect).reshape(B, Nf, Na, d).permute(0, 2, 1, 3)
            return h + self.do(self.ls * self.ff(self.ln(h)))

    class Axial(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Linear(C_IN, D_MODEL)
            self.blocks = nn.ModuleList([AxialBlock() for _ in range(N_LAYERS)])
            self.q = nn.Parameter(torch.randn(1, 1, D_MODEL) * 0.02)
            self.pool = nn.MultiheadAttention(D_MODEL, N_HEADS, batch_first=True)
            self.ln = nn.LayerNorm(D_MODEL); self.head = nn.Linear(D_MODEL, 1)
        def forward(self, x, valid, collect=False):     # x: (B, Na, Nf, C)
            B, Na, Nf, _ = x.shape
            pad = ~valid
            h = self.emb(x)
            for b in self.blocks:
                h = b(h, pad, collect)
            hp = h.reshape(B * Na, Nf, D_MODEL)         # attention pooling over features
            q = self.q.expand(B * Na, 1, D_MODEL)
            z = self.pool(q, hp, hp, need_weights=False)[0].reshape(B, Na, D_MODEL)
            return self.head(self.ln(z)).squeeze(-1).masked_fill(pad, NEG)

    print(f"[HB] AXIAL params = {sum(p.numel() for p in Axial().parameters()):,}", flush=True)

    def lambda_loss(s, gain, rel, valid, k=TOP_K):
        B, Nn = s.shape
        vf = valid.float(); gain = gain * vf
        ideal = torch.sort(gain, 1, descending=True).values
        dall = 1.0 / torch.log2(torch.arange(2, Nn + 2, dtype=torch.float32))
        idcg = (ideal[:, :k] * dall[:k]).sum(1).clamp_min(1e-9)
        rank = torch.argsort(torch.argsort(-s, 1), 1).float()
        disc = torch.where(rank < k, 1.0 / torch.log2(rank + 2.0), torch.zeros_like(rank)) * vf
        dn = ((gain.unsqueeze(2) - gain.unsqueeze(1))
              * (disc.unsqueeze(2) - disc.unsqueeze(1))).abs() / idcg.view(B, 1, 1)
        pos = (rel.unsqueeze(2) > rel.unsqueeze(1)) & valid.unsqueeze(2) & valid.unsqueeze(1)
        np_ = pos.sum()
        if np_ == 0: return s.sum() * 0.0
        return (F.softplus(-(s.unsqueeze(2) - s.unsqueeze(1))) * dn * pos.float()).sum() / np_

    @torch.no_grad()
    def score_idx(m, idx):
        m.eval()
        return (np.concatenate([m(Xt[idx[i:i+128]], Vt[idx[i:i+128]]).numpy()
                                for i in range(0, len(idx), 128)])
                if len(idx) else np.zeros((0, NMAX), np.float32))

    def hold_lw(sc, idx):
        return float(np.mean([np.log1p(max(float(np.mean(FWD[d][np.argsort(-np.where(VALID[d], sc[j], -1e9))[:TOP_K]])), -0.95))
                              for j, d in enumerate(idx)]))

    def train_one(tr, ho, seed):
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        m = Axial()
        opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
        import math
        def _lr(ep):
            if ep < WARMUP:
                return (ep + 1) / WARMUP
            p = (ep - WARMUP) / max(1, EPOCHS - WARMUP)
            return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * p))
        sch = torch.optim.lr_scheduler.LambdaLR(opt, _lr)
        best, best_ep, bad, swa, swa_n = -1e9, 0, 0, None, 0
        best_sd = {k: t.detach().clone() for k, t in m.state_dict().items()}
        for ep in range(EPOCHS):
            m.train(); perm = rng.permutation(tr)
            for i in range(0, len(perm), BATCH):
                c = perm[i:i+BATCH]
                opt.zero_grad()
                loss = lambda_loss(m(Xt[c], Vt[c]), Gt[c], Rt[c], Vt[c])
                if torch.isfinite(loss) and loss.requires_grad:
                    loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), GRAD_CLIP); opt.step()
            sch.step()
            v = hold_lw(score_idx(m, ho), ho)
            if v > best:
                best, best_ep, bad = v, ep, 0
                best_sd = {k: t.detach().clone() for k, t in m.state_dict().items()}
                swa = {k: t.detach().clone() for k, t in m.state_dict().items()}; swa_n = 1
            else:
                bad += 1
                if swa_n and bad <= SWA_AFTER_BEST:
                    for k, t in m.state_dict().items(): swa[k] = swa[k] + t.detach()
                    swa_n += 1
                if bad >= PATIENCE: break
        ls_mag = float(np.mean([p.detach().abs().mean().item()
                                for n_, p in m.named_parameters() if n_.endswith(".ls")]))
        cand = [(best_sd, best)]
        if swa_n > 1:
            avg = {k: (t/swa_n if t.is_floating_point() else t) for k, t in swa.items()}
            m.load_state_dict(avg); cand.append((avg, hold_lw(score_idx(m, ho), ho)))
        pick = max(cand, key=lambda c: c[1]); m.load_state_dict(pick[0])
        with torch.no_grad():
            m.eval(); m(Xt[ho[:64]], Vt[ho[:64]], collect=True)
        ef = float(np.mean([b.feat.ent for b in m.blocks if b.feat.ent is not None]))
        ea = float(np.mean([b.asset.ent for b in m.blocks if b.asset.ent is not None]))
        return m, pick[1], best_ep, ls_mag, ef, ea

    folds, t = [], BURN_DAYS
    while t + EMBARGO < D:
        te = min(t + RETRAIN_EVERY, D); folds.append((t, t+EMBARGO, te)); t = te
    print(f"[HB] {len(folds)} folds | OOS days {D-BURN_DAYS-EMBARGO}", flush=True)

    S, diag = {}, []
    for fi, (a1, b0, b1) in enumerate(folds):
        t0 = _t.time()
        tr_all = np.arange(0, a1); ho, tr = tr_all[-INNER_HOLDOUT:], tr_all[:-INNER_HOLDOUT-EMBARGO]
        te = np.arange(b0, b1)
        if len(tr) < 300 or len(te) == 0: continue
        bests, eps, ranks, lss, efs, eas = [], [], [], [], [], []
        for s in SEEDS:
            m, bv, be, lsm, ef, ea = train_one(tr, ho, s)
            bests.append(bv); eps.append(be); lss.append(lsm); efs.append(ef); eas.append(ea)
            sc = score_idx(m, te)
            r = np.full_like(sc, np.nan, dtype=np.float64)
            for j, d in enumerate(te):
                v = VALID[d]; r[j, v] = pd.Series(sc[j, v]).rank(pct=True).to_numpy()
            ranks.append(r)
        avg = np.nanmean(np.stack(ranks), 0)
        for j, d in enumerate(te): S[d] = avg[j]
        diag.append({"fold": fi, "hold": float(np.mean(bests)),
                     "seed_sd": float(np.std(bests, ddof=1)), "ep": float(np.mean(eps)),
                     "layerscale": float(np.mean(lss)), "ent_feat": float(np.mean(efs)),
                     "ent_asset": float(np.mean(eas))})
        print(f"[HB] fold {fi:2d} tr={len(tr)} te={len(te)} hold={np.mean(bests):+.5f} "
              f"sd={np.std(bests, ddof=1):.5f} ep={np.mean(eps):.1f} "
              f"LS={np.mean(lss):.4f} Hfeat={np.mean(efs):.3f}/1.099 "
              f"Hasset={np.mean(eas):.3f}/3.689 {_t.time()-t0:.0f}s", flush=True)

    oos = sorted(S)
    rows = []
    for d in oos:
        v = VALID[d]
        rows.append(pd.DataFrame({"date": dates[d], "symbol": SYM[d][v], "score": S[d][v],
                                  "mwg": MWG[d][v], "fwd1": FWD[d][v]}))
    pd.concat(rows, ignore_index=True).to_parquet(out / "axial2_scores.parquet", index=False)
    quant_vol.commit(); print("[HB] CHECKPOINTED axial_scores.parquet", flush=True)

    yrs = (dates[oos[-1]] - dates[oos[0]]).days / 365; py = len(oos) / yrs
    def book(get, bps=COST_BPS):
        gr, to = [], []; prev = set()
        for d in oos:
            v = VALID[d]; s = np.where(v, np.nan_to_num(get(d), nan=-1e9), -1e9)
            top = np.argsort(-s)[:TOP_K]
            gr.append(float(np.mean(FWD[d][top])))
            sy = set(SYM[d][top]); to.append(len(sy ^ prev)/max(len(sy),1)); prev = sy
        gr = np.asarray(gr); to = np.asarray(to); net = gr - to*bps/1e4
        eq = np.cumprod(1+net); vol = net.std(ddof=1)*np.sqrt(py)
        dd = 1 - eq/np.maximum.accumulate(eq)
        return {"net_sharpe": float(net.mean()*py/vol), "gross_sharpe": float(gr.mean()*py/(gr.std(ddof=1)*np.sqrt(py))),
                "net_cagr": float(eq[-1]**(1/yrs)-1), "max_dd": float(dd.max()),
                "turnover": float(to.mean()), "mult": float(eq[-1]), "_eq": eq, "_net": net}

    RES = {"AXIAL v2 h=3d": book(lambda d: S[d]), "MWG daily": book(lambda d: MWG[d])}
    for k, v in RES.items():
        print(f"[HB] {k:<14} netSh {v['net_sharpe']:.3f} grossSh {v['gross_sharpe']:.3f} "
              f"CAGR {v['net_cagr']:.1%} DD {v['max_dd']:.1%} turn {v['turnover']:.3f} "
              f"{v['mult']:.1f}x", flush=True)

    rng = np.random.default_rng(0); n, B, L = len(oos), 5000, 40
    idxs = []
    for _ in range(B):
        o = []
        while len(o) < n:
            st = rng.integers(0, n); ln = rng.geometric(1/L); o.extend(((st+np.arange(ln)) % n).tolist())
        idxs.append(np.array(o[:n]))
    sh = lambda x: x.mean()*py/(x.std(ddof=1)*np.sqrt(py))
    ra, rb = RES["AXIAL v2 h=3d"]["_net"], RES["MWG daily"]["_net"]
    dv = np.array([sh(ra[i]) - sh(rb[i]) for i in idxs]); lo, hi = np.percentile(dv, [2.5, 97.5])
    boot = {"obs": float(sh(ra)-sh(rb)), "lo": float(lo), "hi": float(hi), "p": float((dv>0).mean())}
    print(f"[HB] AXIAL - MWG: Δ={boot['obs']:+.3f} CI[{lo:+.3f},{hi:+.3f}] P={boot['p']:.3f}", flush=True)

    dt = pd.DatetimeIndex([dates[d] for d in oos]); era = {}
    for e, (s0, s1) in {"2019-20": ("2018-01-01","2021-01-01"), "2021-22": ("2021-01-01","2023-01-01"),
                        "2023-24": ("2023-01-01","2025-01-01"), "2025-26": ("2025-01-01","2027-01-01")}.items():
        m_ = (dt >= pd.Timestamp(s0, tz="UTC")) & (dt < pd.Timestamp(s1, tz="UTC"))
        if m_.sum() < 60: continue
        era[e] = {k: float(v["_net"][m_].mean()*365/(v["_net"][m_].std(ddof=1)*np.sqrt(365))) for k, v in RES.items()}
        era[e]["n"] = int(m_.sum())
        print(f"[HB] era {e}: " + " ".join(f"{k.split()[0]}={era[e][k]:+.2f}" for k in RES), flush=True)

    payload = {"arch": "axial feature x asset", "label_h": LABEL_H,
               "params": int(sum(p.numel() for p in Axial().parameters())),
               "oos_days": len(oos), "start": str(dates[oos[0]].date()), "end": str(dates[oos[-1]].date()),
               "results": {k: {a: b for a, b in v.items() if not a.startswith("_")} for k, v in RES.items()},
               "bootstrap": boot, "eras": era, "diag": diag}
    fig, ax = plt.subplots(figsize=(13, 7))
    for (nm, r), c in zip(RES.items(), ["#7c3aed", "#111827"]):
        ax.plot([dates[d] for d in oos], r["_eq"], lw=1.6, color=c,
                label=f"{nm} — Sharpe {r['net_sharpe']:.2f} | {r['mult']:.0f}x")
    ax.set_yscale("log"); ax.set_ylabel("Equity OOS, net 10bps (log)")
    ax.set_title(f"AXIAL transformer (feature x asset attention) — h=3d label, LayerScale + warmup\n"
                 f"{payload['params']:,} params | {payload['start']} → {payload['end']}", fontsize=12)
    ax.legend(loc="upper left", fontsize=9); ax.grid(alpha=.25, which="both")
    fig.tight_layout(); png = out / "axial2.png"; fig.savefig(png, dpi=140); plt.close(fig)
    (out / "axial2_result.json").write_text(json.dumps(payload, indent=2))
    quant_vol.commit()
    return {"payload": payload}
