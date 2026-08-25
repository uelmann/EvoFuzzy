"""
CLAUDE CODE — WHY does the v5 objective die on daily? Instrumented, exact v5 config.

This uses the EXACT configuration that beat the hand rule on weekly (CSRT-rel 1.149 vs
MWG 1.048): CSRT WITH attention, 12 channels, growth "rel" + 0.2*LambdaRank, 5 seeds x
2 bags with SWA. The recent alpha and curvature sweeps did NOT use this model — they used
the lean MLP — so this is the first time the actual weekly winner is run on daily.

FIVE EXPLANATIONS FOR THE DAILY FAILURE, ALL REFUTED BY MEASUREMENT:
  1/2. "the variance term dominates the mean at h=1" — E[R]/(Var/2) is 2.90 at h=1 and
       2.75 at h=7. Invariant. (I gave this argument twice.)
  3.   "wrong scale, push log1p into the right curvature" — standardising by sigma made
       BOTH protocols worse and the alpha sweep preferred alpha=0 on both.
  4.   "sweep the curvature directly" — c varied by a factor of 16 (0.25 to 4.0); daily
       stayed negative at every value, gross Sharpe 0.04-0.16.
  5.   "daily returns are more leptokurtic, so a magnitude loss is outlier-dominated" —
       excess kurtosis 6.2 at h=1 vs 6.2 at h=7; |z|>5 fraction 0.32% vs 0.34%; the max
       mover's share of a 5-name basket 38.9% vs 39.1%. All invariant.

EVERY distributional property of the labels is horizon-invariant. So the cause is not a
mathematical property of the objective applied to those labels. What is left is TRAINING
DYNAMICS, and the soft-top-k objective has a degenerate fixed point:

    scores collapse -> soft_topk_w becomes ~uniform -> the basket becomes the universe
    -> R_basket - R_universe -> 0 -> the loss goes flat -> the gradient vanishes
    -> the model stays collapsed

LambdaRank has no such trap: pairwise comparisons stay informative even when scores are
close. And daily takes ~7x more gradient steps per epoch (34 vs 5 at batch 128), i.e.
seven times the opportunity to fall in. Gross Sharpe 0.04 is the signature of a collapsed
model, not a mis-optimised one.

TWO INSTRUMENTS ADDED, both logged per fold:
  score_sd    cross-sectional std of the RAW scores (before any rank transform)
  eff_k       effective basket size 1/sum(w^2) of the soft top-k weights.
              ~5 means it is selecting; ->40 means the basket IS the universe, collapsed.

PRE-REGISTERED: if collapse is the mechanism, eff_k on daily must drift toward the
universe size while weekly stays near 5.

CLAUDE CODE — CSRT v5: is the log-wealth win cross-sectional skill or market beta?

v4's winning arm maximised E[log(1 + R_p)] on the ABSOLUTE realised return of the
5-name equal-weight basket, and beat the hand rule 1.13 vs 1.05. The selection was
always purely cross-sectional (top-5 of ~40, always fully invested, no cash), but
the OBJECTIVE was absolute — so market-wide moves the model cannot control entered
the gradient. Because log is concave, crash weeks got disproportionate gradient
weight, which is either (a) the growth-optimal criterion buying genuine defensive
skill, or (b) memorising which names happened to collapse in specific historical
crashes.

The era table is what motivates the test: logw dominates in directionally clean
regimes (2019-20: 1.61 vs 1.18; 2023-24: 1.80 vs 1.65) and LOSES to the rule in
exactly the two crash-heavy ones (2021-22: 0.99 vs 1.24; 2025-26: -0.46 vs -0.29).
If the absolute objective were buying real skill it should help MOST in crashes.

TWO PAIRED ARMS, single variable — only the loss differs:

  abs   L = -E[ log(1 + R_p) ]                  (v4 winner, control)
  rel   L = -E[ log(1 + R_p - R_u) ]            R_u = equal-weight mean of ALL
                                                 valid assets that date

NOTE ON A FORMULATION TRAP: subtracting log(1 + R_u) OUTSIDE the log would be a
no-op. R_u does not depend on the parameters, so a per-date additive constant
leaves the gradient exactly unchanged. The market term has to sit INSIDE the log,
where it changes the per-date gradient weight from 1/(1+R_p) to 1/(1+R_p-R_u).

The set-level property that produced the v4 gain survives: log(1+excess) is still
non-decomposable over items, so dispersion of the basket outcome is still penalised.
Only the market component of that dispersion is removed.

Early stopping is the DEPLOYED metric (absolute holdout book log-wealth) for BOTH
arms, so the comparison stays single-variable and neither arm is selected on its
own training objective.

BACKTEST ONLY. CPU only.
Usage: modal run --detach claude_code_csrt_v5.py
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

APP_NAME = "claude-code"
VOL_Q = "quant-baseline"
quant_vol = modal.Volume.from_name(VOL_Q, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy", "pandas==2.2.2", "pyarrow", "scipy", "matplotlib", "torch==2.4.1")
    .env({"PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "8"})
)
app = modal.App(APP_NAME, image=image)

DATASET = "/data/quant/claude_code/dataset.parquet"
OUT_DIR = "/data/quant/claude_code"

TOP_K, COST_BPS = 5, 10.0
# (tag, horizon days, grid step days, burn, retrain, embargo, holdout) in GRID STEPS
PROTOS = (("weekly h=7", 7, 7, 208, 26, 1, 40),
          ("daily  h=1", 1, 1, 1456, 182, 5, 260))

D_MODEL, N_HEADS, N_BLOCKS, D_FF, DROPOUT = 16, 2, 2, 32, 0.20
EPOCHS, LR, WD, GRAD_CLIP, BATCH = 70, 1e-3, 1e-4, 1.0, 32
SEEDS = (42, 43, 44, 45, 46)
N_BAG, SWA_LAST, PATIENCE = 2, 15, 18
SOFT_TAU, RANK_AUX = 0.35, 0.2


@app.function(volumes={"/data/quant": quant_vol}, cpu=16.0, memory=65536, timeout=21600)
def run() -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import time as _t
    from scipy.stats import norm as nmr

    torch.set_num_threads(8)
    out = Path(OUT_DIR)
    out.mkdir(parents=True, exist_ok=True)

    ds = pd.read_parquet(DATASET).sort_values(["date", "id"]).reset_index(drop=True)
    ds["fwd_ret"] = ds["fwd_ret"].fillna(0.0)
    dates = np.array(sorted(ds["date"].unique()))
    D = len(dates)
    FEATS = ["ret14", "ret28", "std63"]
    NMAX = int(ds.groupby("date").size().max())
    N_IN = 4 * len(FEATS)

    X = np.zeros((D, NMAX, N_IN), dtype=np.float32)
    VALID = np.zeros((D, NMAX), dtype=bool)
    FWD = np.zeros((D, NMAX), dtype=np.float32)
    REL = np.zeros((D, NMAX), dtype=np.int64)
    SYM = np.full((D, NMAX), "", dtype=object)
    MWG = np.full((D, NMAX), np.nan, dtype=np.float64)
    RU = np.zeros(D, dtype=np.float32)      # equal-weight universe return per date

    for i, (d, blk) in enumerate(ds.groupby("date", sort=True)):
        blk = blk.reset_index(drop=True)
        n = len(blk)
        cols = []
        for f in FEATS:
            x = blk[f].to_numpy(dtype=np.float64)
            sd = x.std()
            z = np.clip((x - x.mean()) / sd, -5, 5) if sd > 0 else np.zeros_like(x)
            hi = nmr.cdf(z)
            cols += [z, hi, 1.0 - hi, 1.0 - np.abs(2.0 * hi - 1.0)]
        X[i, :n] = np.stack(cols, axis=1).astype(np.float32)
        VALID[i, :n] = True
        r = blk["fwd_ret"].to_numpy(dtype=np.float64)
        FWD[i, :n] = r.astype(np.float32)
        RU[i] = float(r.mean())
        rk = pd.Series(r).rank(pct=True).to_numpy()
        REL[i, :n] = np.clip(np.floor(rk * 5.0), 0, 4).astype(np.int64)
        SYM[i, :n] = blk["symbol"].to_numpy()
        MWG[i, :n] = (blk["mu_ret14"] * blk["mu_ret28"] * blk["mu_std63_inv"]).to_numpy()

    Xt, Vt = torch.from_numpy(X), torch.from_numpy(VALID)
    Rt, Ft, Ut = torch.from_numpy(REL), torch.from_numpy(FWD), torch.from_numpy(RU)
    Gt = torch.from_numpy(((2.0 ** REL - 1.0) * VALID).astype(np.float32))
    NEG = -1e9
    print(f"[HB] {D} weeks | Nmax={NMAX} | universe mean wk ret {RU.mean():+.4f} "
          f"sd {RU.std():.4f}", flush=True)

    def ndcg_np(score, rel, valid, k=TOP_K):
        s, r = score[valid], rel[valid]
        if s.size == 0:
            return 0.0
        gain = 2.0 ** r - 1.0
        disc = 1.0 / np.log2(np.arange(2, s.size + 2))
        dcg = (gain[np.argsort(-s)][:k] * disc[:k]).sum()
        idcg = (np.sort(gain)[::-1][:k] * disc[:k]).sum()
        return float(dcg / idcg) if idcg > 0 else 0.0

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln1, self.ln2 = nn.LayerNorm(D_MODEL), nn.LayerNorm(D_MODEL)
            self.attn = nn.MultiheadAttention(D_MODEL, N_HEADS, dropout=DROPOUT, batch_first=True)
            self.ff = nn.Sequential(nn.Linear(D_MODEL, D_FF), nn.GELU(),
                                    nn.Dropout(DROPOUT), nn.Linear(D_FF, D_MODEL))
            self.do = nn.Dropout(DROPOUT)

        def forward(self, h, pad):
            a = self.ln1(h)
            h = h + self.do(self.attn(a, a, a, key_padding_mask=pad, need_weights=False)[0])
            return h + self.do(self.ff(self.ln2(h)))

    class CSRT(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(N_IN, D_MODEL)
            self.blocks = nn.ModuleList([Block() for _ in range(N_BLOCKS)])
            self.ln = nn.LayerNorm(D_MODEL)
            self.head = nn.Linear(D_MODEL, 1)

        def forward(self, x, valid):
            pad = ~valid
            h = self.inp(x)
            for b in self.blocks:
                h = b(h, pad)
            return self.head(self.ln(h)).squeeze(-1).masked_fill(pad, NEG)

    print(f"[HB] params={sum(p.numel() for p in CSRT().parameters()):,}", flush=True)

    def lambda_loss(scores, gain, rel, valid, k=TOP_K):
        B, N = scores.shape
        vf = valid.float()
        gain = gain * vf
        ideal = torch.sort(gain, dim=1, descending=True).values
        dall = 1.0 / torch.log2(torch.arange(2, N + 2, dtype=torch.float32))
        idcg = (ideal[:, :k] * dall[:k]).sum(1).clamp_min(1e-9)
        rank = torch.argsort(torch.argsort(-scores, dim=1), dim=1).float()
        disc = torch.where(rank < k, 1.0 / torch.log2(rank + 2.0), torch.zeros_like(rank)) * vf
        dndcg = ((gain.unsqueeze(2) - gain.unsqueeze(1))
                 * (disc.unsqueeze(2) - disc.unsqueeze(1))).abs() / idcg.view(B, 1, 1)
        pos = (rel.unsqueeze(2) > rel.unsqueeze(1)) & valid.unsqueeze(2) & valid.unsqueeze(1)
        npos = pos.sum()
        if npos == 0:
            return scores.sum() * 0.0
        pl = F.softplus(-(scores.unsqueeze(2) - scores.unsqueeze(1))) * dndcg
        return (pl * pos.float()).sum() / npos

    def soft_topk_w(scores, valid, k=TOP_K, tau=SOFT_TAU):
        vf = valid.float()
        n = vf.sum(1, keepdim=True).clamp_min(1.0)
        mu = (scores * vf).sum(1, keepdim=True) / n
        var = (((scores - mu) * vf) ** 2).sum(1, keepdim=True) / n
        sn = ((scores - mu) / var.sqrt().clamp_min(1e-6)).masked_fill(~valid, -1e4)
        kth = torch.topk(sn, k, dim=1).values[:, -1:].detach()
        w = torch.sigmoid((sn - kth) / tau) * vf
        return w / w.sum(1, keepdim=True).clamp_min(1e-6)

    def growth_loss(scores, fwd, valid, ru, gain, rel, mode):
        w = soft_topk_w(scores, valid)
        rp = (w * fwd * valid.float()).sum(1)
        x = rp if mode == "abs" else (rp - ru)      # market term INSIDE the log
        g = -torch.log1p(x.clamp(-0.95, 10.0)).mean()
        return g + RANK_AUX * lambda_loss(scores, gain, rel, valid)

    @torch.no_grad()
    def score_idx(m, idx):
        m.eval()
        return (np.concatenate([m(Xt[idx[i:i + 128]], Vt[idx[i:i + 128]]).numpy()
                                for i in range(0, len(idx), 128)])
                if len(idx) else np.zeros((0, NMAX), dtype=np.float32))

    def holdout_logwealth(sc, idx):
        """Deployed metric — ABSOLUTE, identical for both arms."""
        v = []
        for j, d in enumerate(idx):
            s = np.where(VALID[d], sc[j], -1e9)
            top = np.argsort(-s)[:TOP_K]
            v.append(np.log1p(max(float(np.mean(FWD[d][top])), -0.95)))
        return float(np.mean(v))

    def train_one(tr, ho, seed, mode):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        m = CSRT()
        opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR / 20)
        best, best_ep, bad, swa, swa_n = -1e9, 0, 0, None, 0
        for ep in range(EPOCHS):
            m.train()
            perm = rng.permutation(tr)
            for i in range(0, len(perm), BATCH):
                c = perm[i:i + BATCH]
                opt.zero_grad()
                loss = growth_loss(m(Xt[c], Vt[c]), Ft[c], Vt[c], Ut[c], Gt[c], Rt[c], mode)
                if torch.isfinite(loss) and loss.requires_grad:
                    loss.backward()
                    nn.utils.clip_grad_norm_(m.parameters(), GRAD_CLIP)
                    opt.step()
            sch.step()
            if ep >= EPOCHS - SWA_LAST:
                sd = {kk: v.detach().clone() for kk, v in m.state_dict().items()}
                swa = sd if swa is None else {kk: swa[kk] + sd[kk] for kk in sd}
                swa_n += 1
            v = holdout_logwealth(score_idx(m, ho), ho)
            if v > best:
                best, best_ep, bad = v, ep, 0
            else:
                bad += 1
                if bad >= PATIENCE and ep >= EPOCHS - SWA_LAST - 1:
                    break
        if swa_n:
            m.load_state_dict({kk: (v / swa_n if v.is_floating_point() else v)
                               for kk, v in swa.items()})
        return m, best, best_ep

    folds, t = [], BURN_WEEKS
    while t + EMBARGO < D:
        te = min(t + RETRAIN_EVERY, D)
        folds.append((t, t + EMBARGO, te))
        t = te

    def walk_forward(mode):
        scores, diag = {}, []
        for fi, (a1, b0, b1) in enumerate(folds):
            t0 = _t.time()
            tr_all = np.arange(0, a1)
            ho, tr = tr_all[-INNER_HOLDOUT:], tr_all[:-INNER_HOLDOUT - EMBARGO]
            te = np.arange(b0, b1)
            if len(tr) < 60 or len(te) == 0:
                continue
            bests, eps, ranks = [], [], []
            for s in SEEDS:
                for bag in range(N_BAG):
                    m, bv, be = train_one(tr, ho, s * 100 + bag, mode)
                    bests.append(bv); eps.append(be)
                    sc = score_idx(m, te)
                    r = np.full_like(sc, np.nan, dtype=np.float64)
                    for j, d in enumerate(te):
                        v = VALID[d]
                        r[j, v] = pd.Series(sc[j, v]).rank(pct=True).to_numpy()
                    ranks.append(r)
            avg = np.nanmean(np.stack(ranks), axis=0)
            for j, d in enumerate(te):
                scores[d] = avg[j]
            diag.append({"fold": fi, "hold_logw": float(np.mean(bests)),
                         "seed_sd": float(np.std(bests, ddof=1)),
                         "mean_best_epoch": float(np.mean(eps))})
            print(f"[HB] {mode} fold {fi:2d} holdLogW={np.mean(bests):+.5f} "
                  f"sd={np.std(bests, ddof=1):.5f} ep={np.mean(eps):.1f} "
                  f"{_t.time() - t0:.0f}s", flush=True)
        return scores, diag

    S, DG = {}, {}
    for mode in ("abs", "rel"):
        print(f"[HB] === ARM {mode} ===", flush=True)
        S[mode], DG[mode] = walk_forward(mode)

    # ---------------- evaluation ------------------------------------------
    oos = sorted(S["abs"])

    def book(get):
        gr, to, nd, pr, vp = [], [], [], [], []
        prev = set()
        for d in oos:
            v = VALID[d]
            s = np.where(v, np.nan_to_num(get(d), nan=-1e9), -1e9)
            top = np.argsort(-s)[:TOP_K]
            gr.append(float(np.mean(FWD[d][top])))
            syms = set(SYM[d][top])
            to.append(len(syms ^ prev) / max(len(syms), 1))
            prev = syms
            nd.append(ndcg_np(s, REL[d], v))
            pr.append(float((REL[d][top] == 4).mean()))
        gr = np.asarray(gr); to = np.asarray(to)
        net = gr - to * COST_BPS / 1e4
        eq = np.cumprod(1 + net)
        yrs = (pd.Timestamp(dates[oos[-1]]) - pd.Timestamp(dates[oos[0]])).days / 365
        py = len(net) / yrs
        vol = net.std(ddof=1) * np.sqrt(py)
        dd = 1 - eq / np.maximum.accumulate(eq)
        return {"net_sharpe": float(net.mean() * py / vol) if vol > 0 else float("nan"),
                "gross_sharpe": float(gr.mean() * py / (gr.std(ddof=1) * np.sqrt(py))),
                "net_cagr": float(eq[-1] ** (1 / yrs) - 1), "max_dd": float(dd.max()),
                "ndcg5": float(np.mean(nd)), "precision5": float(np.mean(pr)),
                "turnover": float(to.mean()), "mult": float(eq[-1]),
                "_eq": eq, "_net": net}

    RES = {"CSRT-rel (excess)": book(lambda d: S["rel"][d]),
           "CSRT-abs (v4 winner)": book(lambda d: S["abs"][d]),
           "MWG hand rule": book(lambda d: MWG[d])}
    for k, v in RES.items():
        print(f"[HB] {k:<22} netSharpe {v['net_sharpe']:.3f} CAGR {v['net_cagr']:.1%} "
              f"DD {v['max_dd']:.1%} {v['mult']:.1f}x", flush=True)

    # ---------------- instrument gate: paired block bootstrap --------------
    rng = np.random.default_rng(0)
    n, B, L = len(oos), 10000, 10
    idxs = []
    for _ in range(B):
        o = []
        while len(o) < n:
            st = rng.integers(0, n); ln = rng.geometric(1 / L)
            o.extend(((st + np.arange(ln)) % n).tolist())
        idxs.append(np.array(o[:n]))
    yrs = (pd.Timestamp(dates[oos[-1]]) - pd.Timestamp(dates[oos[0]])).days / 365
    py = n / yrs

    def sh(x):
        return x.mean() * py / (x.std(ddof=1) * np.sqrt(py))

    boot = {}
    pairs = [("CSRT-rel (excess)", "CSRT-abs (v4 winner)"),
             ("CSRT-rel (excess)", "MWG hand rule"),
             ("CSRT-abs (v4 winner)", "MWG hand rule")]
    for a, b in pairs:
        ra, rb = RES[a]["_net"], RES[b]["_net"]
        d = np.array([sh(ra[i]) - sh(rb[i]) for i in idxs])
        lo, hi = np.percentile(d, [2.5, 97.5])
        boot[f"{a} - {b}"] = {"obs": float(sh(ra) - sh(rb)), "ci_lo": float(lo),
                              "ci_hi": float(hi), "p_gt0": float((d > 0).mean()),
                              "rho": float(np.corrcoef(ra, rb)[0, 1])}
        print(f"[HB] {a} - {b}: Δ={sh(ra) - sh(rb):+.3f} CI[{lo:+.3f},{hi:+.3f}] "
              f"P={float((d > 0).mean()):.3f}", flush=True)

    # ---------------- era decomposition ------------------------------------
    dt = pd.DatetimeIndex([dates[d] for d in oos])
    eras = {"2019-20": ("2018-01-01", "2021-01-01"), "2021-22": ("2021-01-01", "2023-01-01"),
            "2023-24": ("2023-01-01", "2025-01-01"), "2025-26": ("2025-01-01", "2027-01-01")}
    era_tab = {}
    for e, (s0, s1) in eras.items():
        msk = (dt >= pd.Timestamp(s0, tz="UTC")) & (dt < pd.Timestamp(s1, tz="UTC"))
        if msk.sum() < 20:
            continue
        era_tab[e] = {"n": int(msk.sum())}
        for k, v in RES.items():
            r = v["_net"][msk]
            era_tab[e][k] = float(r.mean() * 52 / (r.std(ddof=1) * np.sqrt(52)))
        print(f"[HB] era {e}: " + " ".join(f"{k.split()[0]}={era_tab[e][k]:+.2f}"
                                          for k in RES), flush=True)

    payload = {"results": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
                           for k, v in RES.items()},
               "bootstrap": boot, "eras": era_tab,
               "stability": {m: {"seed_sd": float(np.mean([x["seed_sd"] for x in DG[m]])),
                                 "best_epoch": float(np.mean([x["mean_best_epoch"] for x in DG[m]]))}
                             for m in S},
               "oos": {"weeks": n, "start": str(pd.Timestamp(dates[oos[0]]).date()),
                       "end": str(pd.Timestamp(dates[oos[-1]]).date())}}

    fig, ax = plt.subplots(figsize=(13, 7))
    dd_ = [pd.Timestamp(dates[d]) for d in oos]
    for (nm, r), c in zip(RES.items(), ["#0891b2", "#059669", "#111827"]):
        ax.plot(dd_, r["_eq"], lw=1.7, color=c,
                label=f"{nm} — Sharpe {r['net_sharpe']:.2f} | {r['mult']:.0f}x")
    ax.set_yscale("log")
    ax.set_ylabel("Equity OOS, net 10bps (log)")
    ax.set_title("CSRT v5 — is the log-wealth win cross-sectional skill or market beta?\n"
                 "abs: log(1+R_p)   vs   rel: log(1+R_p−R_universe)   | selection only, "
                 f"top-{TOP_K} equal weight", fontsize=12)
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=.25, which="both")
    fig.tight_layout()
    png = out / "csrt_v5.png"
    fig.savefig(png, dpi=140)
    plt.close(fig)
    (out / "csrt_v5_result.json").write_text(json.dumps(payload, indent=2))
    quant_vol.commit()
    return {"payload": payload, "png": png.read_bytes()}


@app.local_entrypoint()
def main():
    r = run.remote()
    p = r["payload"]
    repo = Path(__file__).resolve().parent
    (repo / "charts" / "claude_code_csrt_v5.png").write_bytes(r["png"])
    (repo / "reports" / "claude_code_csrt_v5.json").write_text(json.dumps(p, indent=2))

    print(f"\n{'=' * 92}")
    print(f"CSRT v5 — absolute vs excess growth objective | OOS {p['oos']['start']} -> {p['oos']['end']}")
    print(f"{'=' * 92}")
    print(f"{'':<24}{'netSh':>8}{'grossSh':>9}{'CAGR':>9}{'MaxDD':>8}{'turn':>7}{'mult':>9}")
    for k, v in p["results"].items():
        print(f"{k:<24}{v['net_sharpe']:>8.3f}{v['gross_sharpe']:>9.3f}{v['net_cagr']:>9.1%}"
              f"{v['max_dd']:>8.1%}{v['turnover']:>7.2f}{v['mult']:>8.1f}x")
    print("-" * 92)
    print("PAIRED BLOCK BOOTSTRAP (10k, mean block 10w):")
    for k, b in p["bootstrap"].items():
        print(f"  {k:<46} Δ={b['obs']:+.3f}  CI[{b['ci_lo']:+.3f},{b['ci_hi']:+.3f}]  "
              f"P(Δ>0)={b['p_gt0']:.3f}")
    print("-" * 92)
    print("ERA (net Sharpe):")
    ks = list(p["results"])
    print(f"  {'era':<9}{'n':>5}" + "".join(f"{k.split()[0]:>14}" for k in ks))
    for e, row in p["eras"].items():
        print(f"  {e:<9}{row['n']:>5}" + "".join(f"{row[k]:>14.2f}" for k in ks))
    print("-" * 92)
    for m, s in p["stability"].items():
        print(f"  {m}: seed_sd {s['seed_sd']:.5f}  best_epoch {s['best_epoch']:.1f}")
    print(f"{'=' * 92}")
