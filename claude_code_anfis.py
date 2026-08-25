"""
CLAUDE CODE — ANFIS at d=3: the smallest model yet, and the only one whose rules are readable.

PRECEDENT, stated first. This repo parked a neuro-fuzzy net THREE times (v0, v1 with
correct training craft, v2 with four textbook HTSK cures), with a vol-matched null
Stouffer z = -3.552, i.e. significantly WORSE than the null. That is real evidence and
it is not being ignored.

What makes this a different animal:

                     the parked NFN        this
  inputs                 33                 3
  rules                  24                 6
  parameters          5,488                ~78
  loss           twin-head BCE        LambdaRank |dNDCG@5|

Every cure in the ANFIS literature (HTSK softmax saturation, LayerNorm on firings,
DropRule, FCM init) targets a pathology that is DIMENSION-DRIVEN. At d=33 rules explode
and the firing softmax saturates. At d=3 those diseases do not exist, so neither the
cures nor the failures transfer automatically.

And the positive argument: at ~78 parameters this is 30x SMALLER than the current best
MLP (2,369). Every capacity increase measured this session hurt — width -0.298 (P=0.039),
depth 3 blocks -0.299 (P=0.039), extra channels, extra axes. This is the only candidate
that goes further DOWN, which is the direction the whole dose-response curve points.

THE DESIGN CHOICE THAT MATTERS. Classic ANFIS uses Gaussian memberships — bell shaped,
expressing "x is AROUND c". But the relationship we need is MONOTONE ("x is HIGH"), and
approximating a monotone ramp with bells wastes rules. MWG itself uses Phi, which is
sigmoidal. So each (rule, input) here gets a learnable SHAPE GATE and picks its own form:

    u     = s * (x - c)
    mu    = (1-g) * sigmoid(u)  +  g * exp(-u^2 / 2)
            g -> 0 : monotone sigmoid, "HIGH" if s>0, "LOW" if s<0
            g -> 1 : bell,             "AROUND c"

No direction is imposed anywhere. If the model decides high volatility is good in some
region, it can write that — which a monotone constraint would have forbidden.

  firing      log w_r = sum_j log(mu_r,j)      product T-norm, in log space
  normalise   w_bar   = softmax_r(log w_r)
  consequent  f_r     = a_r . x + b_r          first-order Sugeno
  score       sum_r w_bar_r * f_r

Both PI protocols: A h=1 daily, B h=7 weekly. MLP control and MWG on each grid.
THE LEARNED RULES ARE PRINTED IN PLAIN LANGUAGE at the end — that is the point.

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
N_RULES = 6
D_MODEL, D_FF = 16, 32                       # for the MLP control
EPOCHS, LR, WD, CLIP, BATCH, PATIENCE = 60, 3e-3, 1e-4, 1.0, 128, 15
SEEDS = (42, 43, 44)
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
    FNAME = ["ret14", "ret28", "std63"]; NF = 3
    isna = close.isna()
    nw = isna.rolling(WINDOW).sum().to_numpy(np.float64); n10 = isna.rolling(10).sum().to_numpy(np.float64)
    srt = np.sort(mk, 1); cnt = (~np.isnan(mk)).sum(1); thr = np.full(T, np.nan); ok = cnt >= MCAP_TOP
    thr[ok] = srt[np.arange(T)[ok], cnt[ok]-MCAP_TOP]
    tr_ok = ((nw < WINDOW*NAN_FRAC) & (n10 < NAN_RECENT) & (mk > thr[:,None])
             & ~np.isin(symbols, STABLES)[None,:] & ~(FEAT[2] < PEG))
    for f in FEAT: tr_ok &= ~np.isnan(f)
    NEG = -1e9

    class ANFIS(nn.Module):
        """Takagi-Sugeno. Every membership picks its own SHAPE via a learnable gate."""
        def __init__(s, R=N_RULES):
            super().__init__(); s.R = R
            s.c = nn.Parameter(torch.randn(R, NF) * 0.8)        # centre
            s.s = nn.Parameter(torch.randn(R, NF) * 0.5 + 0.5)  # scale/slope (sign = direction)
            s.g = nn.Parameter(torch.zeros(R, NF))              # shape gate: sigmoid vs bell
            s.a = nn.Parameter(torch.randn(R, NF) * 0.1)        # first-order consequent
            s.b = nn.Parameter(torch.zeros(R))
        def memb(s, x):                       # x (B,N,NF) -> (B,N,R,NF)
            u = s.s.view(1,1,s.R,NF) * (x.unsqueeze(2) - s.c.view(1,1,s.R,NF))
            g = torch.sigmoid(s.g).view(1,1,s.R,NF)
            return ((1-g)*torch.sigmoid(u) + g*torch.exp(-0.5*u*u)).clamp(1e-6, 1.0)
        def forward(s, x, valid):
            mu = s.memb(x)
            logw = torch.log(mu).sum(-1)                        # product T-norm in log space
            wbar = torch.softmax(logw, dim=-1)                  # normalised firing
            f = (x.unsqueeze(2) * s.a.view(1,1,s.R,NF)).sum(-1) + s.b.view(1,1,s.R)
            return (wbar * f).sum(-1).masked_fill(~valid, NEG)

    class MLP(nn.Module):
        def __init__(s):
            super().__init__(); s.inp = nn.Linear(NF*2, D_MODEL)
            s.l1, s.l2 = nn.LayerNorm(D_MODEL), nn.LayerNorm(D_MODEL)
            s.f1 = nn.Sequential(nn.Linear(D_MODEL, D_FF), nn.GELU(), nn.Dropout(0.2),
                                 nn.Linear(D_FF, D_MODEL))
            s.f2 = nn.Sequential(nn.Linear(D_MODEL, D_FF), nn.GELU(), nn.Dropout(0.2),
                                 nn.Linear(D_FF, D_MODEL))
            s.ln = nn.LayerNorm(D_MODEL); s.head = nn.Linear(D_MODEL, 1)
        def forward(s, x, valid):
            h = s.inp(x); h = h + s.f1(s.l1(h)); h = h + s.f2(s.l2(h))
            return s.head(s.ln(h)).squeeze(-1).masked_fill(~valid, NEG)

    print(f"[HB] ANFIS params = {sum(p.numel() for p in ANFIS().parameters()):,} "
          f"| MLP params = {sum(p.numel() for p in MLP().parameters()):,}", flush=True)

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

    ALL, LASTM = {}, {}
    for tag, H, STEP, BURN, RETR, EMB, HOLD in CFG:
        print(f"[HB] ===== {tag} =====", flush=True)
        start = max(WINDOW, STD_WIN, LAG_L)+1
        grid = np.arange(start, T-H, STEP); grid = grid[tr_ok[grid].sum(1) >= 10]
        D = len(grid); NMAX = int(tr_ok[grid].sum(1).max()); dates = close.index[grid]
        print(f"[HB] {D} punti, {dates[0].date()} -> {dates[-1].date()}", flush=True)

        XZ = np.zeros((D, NMAX, NF), np.float32)        # z only  -> ANFIS
        XM = np.zeros((D, NMAX, NF*2), np.float32)      # z + Phi -> MLP control
        VALID = np.zeros((D, NMAX), bool); FWD = np.zeros((D, NMAX), np.float32)
        REL = np.zeros((D, NMAX), np.int64); SYM = np.full((D, NMAX), "", dtype=object)
        MWG = np.full((D, NMAX), np.nan)
        for j, t in enumerate(grid):
            idx = np.flatnonzero(tr_ok[t]); n = len(idx); gm = []
            for k in range(NF):
                a = FEAT[k][t, idx]; sd = a.std()
                z = np.clip((a-a.mean())/sd, -5, 5) if sd > 0 else np.zeros_like(a)
                hi = nmr.cdf(z); XZ[j,:n,k] = z
                XM[j,:n,2*k] = z; XM[j,:n,2*k+1] = hi; gm.append(hi)
            VALID[j,:n] = True
            r = np.nan_to_num(px[t+H, idx]/px[t, idx]-1.0, nan=0.0)
            FWD[j,:n] = r.astype(np.float32)
            REL[j,:n] = np.clip(np.floor(pd.Series(r).rank(pct=True).to_numpy()*5), 0, 4).astype(np.int64)
            SYM[j,:n] = symbols[idx]; MWG[j,:n] = gm[0]*gm[1]*(1-gm[2])

        XZt, XMt = torch.from_numpy(XZ), torch.from_numpy(XM)
        Vt = torch.from_numpy(VALID); Rt = torch.from_numpy(REL)
        Gt = torch.from_numpy(((2.0**REL-1.0)*VALID).astype(np.float32))
        XS = {"anfis": XZt, "mlp": XMt}

        def sc_idx(m, idx, Xt):
            m.eval()
            with torch.no_grad():
                return (np.concatenate([m(Xt[idx[i:i+128]], Vt[idx[i:i+128]]).numpy()
                                        for i in range(0, len(idx), 128)])
                        if len(idx) else np.zeros((0, NMAX), np.float32))

        def hlw(sc, idx):
            return float(np.mean([np.log1p(max(float(np.mean(
                FWD[d][np.argsort(-np.where(VALID[d], sc[j], -1e9))[:TOP_K]])), -0.95))
                for j, d in enumerate(idx)]))

        def train(tr, ho, seed, kind):
            torch.manual_seed(seed); rng = np.random.default_rng(seed)
            m = ANFIS() if kind == "anfis" else MLP(); Xt = XS[kind]
            opt = torch.optim.AdamW(m.parameters(), lr=LR if kind=="anfis" else 1e-3, weight_decay=WD)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR/20)
            best, bad = -1e9, 0
            bsd = {k: t.detach().clone() for k, t in m.state_dict().items()}
            for ep in range(EPOCHS):
                m.train(); perm = rng.permutation(tr)
                for i in range(0, len(perm), BATCH):
                    c = perm[i:i+BATCH]; opt.zero_grad()
                    l = lam(m(Xt[c], Vt[c]), Gt[c], Rt[c], Vt[c])
                    if torch.isfinite(l) and l.requires_grad:
                        l.backward(); nn.utils.clip_grad_norm_(m.parameters(), CLIP); opt.step()
                sch.step()
                v = hlw(sc_idx(m, ho, Xt), ho)
                if v > best:
                    best, bad = v, 0
                    bsd = {k: t.detach().clone() for k, t in m.state_dict().items()}
                else:
                    bad += 1
                    if bad >= PATIENCE: break
            m.load_state_dict(bsd); return m

        folds, t = [], BURN
        while t+EMB < D:
            te = min(t+RETR, D); folds.append((t, t+EMB, te)); t = te
        S = {"anfis": {}, "mlp": {}}
        for kind in ("anfis", "mlp"):
            for fi, (a1, b0, b1) in enumerate(folds):
                t0 = _t.time(); ta = np.arange(0, a1)
                ho, tr = ta[-HOLD:], ta[:-HOLD-EMB]; te = np.arange(b0, b1)
                if len(tr) < 60 or len(te) == 0: continue
                rk = []
                for sd_ in SEEDS:
                    m = train(tr, ho, sd_, kind); o = sc_idx(m, te, XS[kind])
                    r = np.full_like(o, np.nan, dtype=np.float64)
                    for j, d in enumerate(te):
                        v = VALID[d]; r[j, v] = pd.Series(o[j, v]).rank(pct=True).to_numpy()
                    rk.append(r)
                    if kind == "anfis" and fi == len(folds)-1 and sd_ == SEEDS[0]:
                        LASTM[tag] = {k: v.detach().cpu().numpy() for k, v in m.state_dict().items()}
                av = np.nanmean(np.stack(rk), 0)
                for j, d in enumerate(te): S[kind][d] = av[j]
                if fi % 5 == 0:
                    print(f"[HB] {tag} {kind} fold {fi:2d}/{len(folds)} {_t.time()-t0:.0f}s", flush=True)

        oos = sorted(S["anfis"])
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
                    "net_cagr": float(eq[-1]**(1/yrs)-1), "max_dd": float(dd.max()),
                    "mult": float(eq[-1]), "_eq": eq, "_net": net, "_d": [dates[d] for d in oos]}
        R = {"ANFIS": book(lambda d: S["anfis"][d]), "MLP": book(lambda d: S["mlp"][d]),
             "MWG": book(lambda d: MWG[d])}
        for k, v in R.items():
            print(f"[HB] {tag} | {k:<6} netSh {v['net_sharpe']:.3f} CAGR {v['net_cagr']:.1%} "
                  f"DD {v['max_dd']:.1%} {v['mult']:.1f}x", flush=True)
        rng = np.random.default_rng(0); n, B, L = len(oos), 4000, max(5, 40//STEP)
        ix = []
        for _ in range(B):
            o = []
            while len(o) < n:
                st = rng.integers(0, n); ln = rng.geometric(1/L); o.extend(((st+np.arange(ln)) % n).tolist())
            ix.append(np.array(o[:n]))
        sh = lambda x: x.mean()*py/(x.std(ddof=1)*np.sqrt(py))
        bt = {}
        for a in ("ANFIS",):
            for b in ("MLP", "MWG"):
                ra, rb = R[a]["_net"], R[b]["_net"]
                dv = np.array([sh(ra[i])-sh(rb[i]) for i in ix]); lo, hi = np.percentile(dv, [2.5, 97.5])
                bt[f"{a}-{b}"] = {"obs": float(sh(ra)-sh(rb)), "lo": float(lo), "hi": float(hi),
                                  "p": float((dv > 0).mean())}
                print(f"[HB] {tag} | {a}-{b}: Δ={sh(ra)-sh(rb):+.3f} CI[{lo:+.3f},{hi:+.3f}] "
                      f"P={float((dv>0).mean()):.3f}", flush=True)
        ALL[tag] = {"results": {k: {a: b for a, b in v.items() if not a.startswith("_")}
                                for k, v in R.items()}, "boot": bt, "_R": R}

    # ---------------- REGOLE IMPARATE, in chiaro ----------------
    def spell(sd):
        c, s_, g, a, b = sd["c"], sd["s"], sd["g"], sd["a"], sd["b"]
        gg = 1/(1+np.exp(-g))
        L = []
        for r in range(c.shape[0]):
            parts = []
            for j in range(NF):
                if gg[r,j] >= 0.5:
                    parts.append(f"{FNAME[j]} INTORNO a {c[r,j]:+.2f}")
                else:
                    parts.append(f"{FNAME[j]} {'ALTO' if s_[r,j] > 0 else 'BASSO'} "
                                 f"(soglia {c[r,j]:+.2f}, nitidezza {abs(s_[r,j]):.2f})")
            L.append(f"  REGOLA {r+1}:  SE " + "  E  ".join(parts) +
                     f"\n              ALLORA  {b[r]:+.3f} " +
                     " ".join(f"{a[r,j]:+.3f}*{FNAME[j]}" for j in range(NF)))
        return "\n".join(L)

    txt = []
    for tag, sd in LASTM.items():
        txt.append(f"\n{'='*78}\nREGOLE IMPARATE — {tag} (ultimo fold, seed {SEEDS[0]})\n{'='*78}")
        txt.append(spell(sd))
    rules_txt = "\n".join(txt)
    print(rules_txt, flush=True)

    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    for i, (tag, A) in enumerate(ALL.items()):
        for (nm, r), c in zip(A["_R"].items(), ["#7c3aed", "#0891b2", "#111827"]):
            ax[i].plot(r["_d"], r["_eq"], lw=1.6, color=c,
                       label=f"{nm} — Sharpe {r['net_sharpe']:.2f} | {r['mult']:.0f}x")
        ax[i].set_yscale("log"); ax[i].set_title(tag, fontsize=12)
        ax[i].legend(loc="upper left", fontsize=9); ax[i].grid(alpha=.25, which="both")
        ax[i].set_ylabel("Equity OOS, net 10bps (log)")
    fig.suptitle(f"ANFIS a {N_RULES} regole (~78 param) contro MLP (2.369) e MWG (0)",
                 fontsize=13, y=1.02)
    fig.tight_layout(); png = out/"anfis.png"; fig.savefig(png, dpi=140, bbox_inches="tight"); plt.close(fig)
    (out/"anfis_rules.txt").write_text(rules_txt)
    (out/"anfis_result.json").write_text(json.dumps(
        {k: {a: b for a, b in v.items() if a != "_R"} for k, v in ALL.items()}, indent=2))
    quant_vol.commit()
    return {"ok": True}
