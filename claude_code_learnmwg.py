"""
CLAUDE CODE — can the machine learn a rule AT ALL, with the noise removed?

Every experiment so far measured the model THROUGH labels that are ~87% noise, so a
failure could mean either "the architecture cannot learn this class of rule" or "the
labels carry too little information". Those two call for opposite next actions and we
cannot currently tell them apart.

This removes the noise instead of simulating data. Same real assets, same real
features, same protocol — only the TARGET changes:

  ret6    label = forward return rank      (control; ~87% noise; known rho ~= 0.67)
  mwg6    label = MWG's OWN rank that day  (ZERO noise: deterministic in the inputs)
  mwg18   same, plus logPhi channels, in which MWG is an EXACTLY LINEAR function

MWG = Phi(z14)*Phi(z28)*Phi(-z63) is a deterministic function of the three features
the model already receives. A weight vector reproducing it therefore EXISTS with
mathematical certainty, and in the logPhi basis it is merely linear with weights
(1,1,1). There is no question of whether the target is reachable.

READING, pre-registered:
  rho -> 0.99   architecture, optimiser and capacity are adequate for this rule class.
                The failure on returns is 100% label noise. STOP architecture work;
                spend everything on information.
  rho stalls    the machine cannot learn a function inside its own reach. It is broken,
                all 18 prior experiments ran on a broken instrument, and no amount of
                new features will help until it is fixed.

The hint that makes this worth running: adding logPhi channels on RETURN labels moved
Sharpe by +0.009 (P=0.53) and rho went DOWN 0.554 -> 0.528. If the machine were healthy,
handing it the basis in which the target is linear should have helped. It did not.

PRIMARY METRIC IS rho, NOT SHARPE.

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
D_MODEL, N_BLOCKS, D_FF, DROPOUT = 16, 2, 32, 0.20
EPOCHS, LR, WD, CLIP, BATCH, PATIENCE = 60, 1e-3, 1e-4, 1.0, 128, 15
SEEDS = (42, 43, 44)
# (tag, target: "ret" or "mwg", n channels per feature: 2 = {z,Phi}, 4 = {z,Phi,logPhi+,logPhi-})
ARMS = (("ret6", "ret", 2), ("mwg6", "mwg", 2), ("mwg18", "mwg", 4))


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

    start = max(WINDOW, STD_WIN, LAG_L)+1
    grid = np.arange(start, T-LABEL_H); grid = grid[tr_ok[grid].sum(1) >= 10]
    D = len(grid); NMAX = int(tr_ok[grid].sum(1).max()); dates = close.index[grid]
    print(f"[HB] grid {D} date, Nmax={NMAX}", flush=True)

    CPF = 4
    XA = np.zeros((D, NMAX, NF, CPF), np.float32); VALID = np.zeros((D, NMAX), bool)
    FWD1 = np.zeros((D, NMAX), np.float32)
    REL_R = np.zeros((D, NMAX), np.int64); REL_M = np.zeros((D, NMAX), np.int64)
    MWG = np.full((D, NMAX), np.nan); SYM = np.full((D, NMAX), "", dtype=object)
    for j, t in enumerate(grid):
        idx = np.flatnonzero(tr_ok[t]); n = len(idx); gm = []
        for k in range(NF):
            a = FEAT[k][t, idx]; sd = a.std()
            z = np.clip((a-a.mean())/sd, -5, 5) if sd > 0 else np.zeros_like(a)
            hi = nmr.cdf(z)
            XA[j,:n,k,0] = z; XA[j,:n,k,1] = hi
            XA[j,:n,k,2] = np.clip(nmr.logcdf(z), -12, 0)/12.0     # MWG is LINEAR in these
            XA[j,:n,k,3] = np.clip(nmr.logcdf(-z), -12, 0)/12.0
            gm.append(hi)
        VALID[j,:n] = True
        m_ = gm[0]*gm[1]*(1-gm[2]); MWG[j,:n] = m_
        r = np.nan_to_num(px[t+LABEL_H, idx]/px[t, idx]-1.0, nan=0.0)
        FWD1[j,:n] = np.nan_to_num(px[t+1, idx]/px[t, idx]-1.0, nan=0.0).astype(np.float32)
        REL_R[j,:n] = np.clip(np.floor(pd.Series(r).rank(pct=True).to_numpy()*5), 0, 4)
        REL_M[j,:n] = np.clip(np.floor(pd.Series(m_).rank(pct=True).to_numpy()*5), 0, 4)
        SYM[j,:n] = symbols[idx]
        if j % 900 == 0: print(f"[HB] build {j}/{D}", flush=True)

    Vt = torch.from_numpy(VALID); NEG = -1e9

    class FFN(nn.Module):
        def __init__(s):
            super().__init__(); s.ln = nn.LayerNorm(D_MODEL)
            s.f = nn.Sequential(nn.Linear(D_MODEL, D_FF), nn.GELU(),
                                nn.Dropout(DROPOUT), nn.Linear(D_FF, D_MODEL))
            s.do = nn.Dropout(DROPOUT)
        def forward(s, h): return h + s.do(s.f(s.ln(h)))

    def make(n_in):
        class M(nn.Module):
            def __init__(s):
                super().__init__(); s.inp = nn.Linear(n_in, D_MODEL)
                s.bl = nn.ModuleList([FFN() for _ in range(N_BLOCKS)])
                s.ln = nn.LayerNorm(D_MODEL); s.head = nn.Linear(D_MODEL, 1)
            def forward(s, x, valid):
                h = s.inp(x)
                for b in s.bl: h = b(h)
                return s.head(s.ln(h)).squeeze(-1).masked_fill(~valid, NEG)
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

    folds, t = [], BURN
    while t+EMBARGO < D:
        te = min(t+RETRAIN, D); folds.append((t, t+EMBARGO, te)); t = te

    ALL = {}
    for tag, target, cpf in ARMS:
        sel = np.arange(cpf)
        Xt = torch.from_numpy(np.ascontiguousarray(
            XA[:,:,:,sel].reshape(D, NMAX, NF*cpf).astype(np.float32)))
        n_in = NF*cpf
        REL = REL_M if target == "mwg" else REL_R
        Rt = torch.from_numpy(REL)
        Gt = torch.from_numpy(((2.0**REL-1.0)*VALID).astype(np.float32))
        Model = make(n_in)
        print(f"[HB] === {tag}: bersaglio={target}, {n_in} canali, "
              f"{sum(p.numel() for p in Model().parameters()):,} params ===", flush=True)

        @torch.no_grad()
        def sc_idx(m, idx):
            m.eval()
            return (np.concatenate([m(Xt[idx[i:i+128]], Vt[idx[i:i+128]]).numpy()
                                    for i in range(0, len(idx), 128)])
                    if len(idx) else np.zeros((0, NMAX), np.float32))

        def hold_metric(sc, idx):
            """early stopping su cio' che il braccio sta imparando"""
            if target == "mwg":
                v = [float(pd.Series(sc[j][VALID[d]]).corr(
                     pd.Series(MWG[d][VALID[d]]), method="spearman"))
                     for j, d in enumerate(idx)]
                return float(np.nanmean(v))
            return float(np.mean([np.log1p(max(float(np.mean(
                FWD1[d][np.argsort(-np.where(VALID[d], sc[j], -1e9))[:TOP_K]])), -0.95))
                for j, d in enumerate(idx)]))

        def train(tr, ho, seed):
            torch.manual_seed(seed); rng = np.random.default_rng(seed)
            m = Model(); opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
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
                v = hold_metric(sc_idx(m, ho), ho)
                if v > best:
                    best, bad = v, 0
                    bsd = {k: t.detach().clone() for k, t in m.state_dict().items()}
                else:
                    bad += 1
                    if bad >= PATIENCE: break
            m.load_state_dict(bsd); return m

        S = {}
        for fi, (a1, b0, b1) in enumerate(folds):
            t0 = _t.time(); ta = np.arange(0, a1)
            ho, tr = ta[-HOLD:], ta[:-HOLD-EMBARGO]; te = np.arange(b0, b1)
            if len(tr) < 300 or len(te) == 0: continue
            rk = []
            for sd_ in SEEDS:
                m = train(tr, ho, sd_); o = sc_idx(m, te)
                r = np.full_like(o, np.nan, dtype=np.float64)
                for j, d in enumerate(te):
                    v = VALID[d]; r[j, v] = pd.Series(o[j, v]).rank(pct=True).to_numpy()
                rk.append(r)
            av = np.nanmean(np.stack(rk), 0)
            for j, d in enumerate(te): S[d] = av[j]
            if fi % 5 == 0: print(f"[HB] {tag} fold {fi:2d}/{len(folds)} {_t.time()-t0:.0f}s", flush=True)

        oos = sorted(S)
        rho = float(np.nanmean([pd.Series(S[d][VALID[d]]).corr(
            pd.Series(MWG[d][VALID[d]]), method="spearman") for d in oos]))
        ov = float(np.mean([len(set(np.argsort(-np.nan_to_num(S[d], nan=-1e9))[:TOP_K])
                              & set(np.argsort(-np.nan_to_num(MWG[d], nan=-1e9))[:TOP_K]))
                            for d in oos])) / TOP_K
        print(f"[HB] >>> {tag}: RHO vs MWG = {rho:.4f} | sovrapposizione top-5 = {ov:.1%}",
              flush=True)
        ALL[tag] = {"rho": rho, "overlap": ov, "n_oos": len(oos), "channels": n_in,
                    "target": target}

    print("\n[HB] ================= ESITO =================", flush=True)
    for t_, a in ALL.items():
        print(f"[HB] {t_:<7} bersaglio={a['target']:<4} {a['channels']:>2} canali  "
              f"rho={a['rho']:.4f}  top5 overlap={a['overlap']:.1%}", flush=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    ks = list(ALL); v = [ALL[k]["rho"] for k in ks]
    c = ["#9ca3af" if ALL[k]["target"] == "ret" else "#059669" for k in ks]
    b = ax.bar(ks, v, color=c, width=.55, zorder=3)
    for bb, vv in zip(b, v):
        ax.text(bb.get_x()+bb.get_width()/2, vv+.02, f"{vv:.3f}", ha="center",
                fontsize=12, weight="bold")
    ax.axhline(0.99, color="#dc2626", ls="--", lw=1.5, zorder=4)
    ax.text(len(ks)-.4, 1.005, "macchina sana", color="#dc2626", fontsize=10, ha="right")
    ax.set_ylim(0, 1.12); ax.set_ylabel("rho di Spearman contro MWG", fontsize=11)
    ax.set_title("La macchina sa imparare una regola quando il rumore non c'e'?\n"
                 "grigio = bersaglio rendimenti (87% rumore) | verde = bersaglio MWG (zero rumore)",
                 fontsize=12)
    ax.grid(axis="y", alpha=.25, zorder=0)
    fig.tight_layout(); png = out/"learnmwg.png"; fig.savefig(png, dpi=140); plt.close(fig)
    (out/"learnmwg_result.json").write_text(json.dumps(ALL, indent=2))
    quant_vol.commit()
    return {"payload": ALL}
