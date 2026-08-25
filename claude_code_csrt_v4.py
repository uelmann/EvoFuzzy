"""
CLAUDE CODE — CSRT v4: conjunctive head + set-level log-wealth objective.

Selection only, equal weight, top-5 of ~40, weekly. Bar to beat: the hand rule's
OOS net Sharpe 1.05.

Three PAIRED arms (identical seeds, identical folds, identical evaluation):

  lin   CONTROL. Linear head + LambdaRank |dNDCG@5|. This is v3's best (0.92).

  conj  TESTS H1 — "the hand rule wins because it is CONJUNCTIVE".
        The head emits M memberships mu_k = sigmoid(.) in (0,1) per asset and
        scores  s = sum_k a_k * log(mu_k + eps),  a_k = softplus(theta) >= 0.
        Monotone in each mu_k and, because log(mu) -> -inf as mu -> 0, ANY single
        low membership tanks the score. That is a weighted geometric product,
        i.e. exactly the generalisation of Phi(z14)*Phi(z28)*Phi(-z63) — but with
        the memberships produced by cross-sectional attention instead of fixed.
        A linear head cannot express this: it is compensatory by construction.

  logw  TESTS H2 — "we optimise ranking when the book is a SET".
        Soft top-k: w_i = sigmoid((s_i - s_(k)) / tau) normalised to sum 1, then
        maximise E[log(1 + sum_i w_i r_i)] — the growth-optimal criterion on the
        portfolio, not on the asset. This comes straight out of the v3 finding
        that magnitude-aware PER-ASSET gains raise monster capture but lose to
        volatility drag: log-wealth at the PORTFOLIO level prices the drag in.
        (Also house-consistent: forge.py's fitness is median annualised net
        log-wealth.)

MODEL SELECTION CHANGED FOR ALL ARMS: early stopping now tracks holdout BOOK
log-wealth (mean log(1+r) of the top-5 equal-weight selection), not NDCG@5.
v3 selected checkpoints on NDCG while caring about Sharpe — a confound we can
now name, since NDCG@5 0.4184 (CSRT) beat 0.4163 (rule) while Sharpe went the
other way.

BACKTEST ONLY. CPU only.
Usage: modal run --detach claude_code_csrt_v4.py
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
BURN_WEEKS, RETRAIN_EVERY, EMBARGO, INNER_HOLDOUT = 208, 26, 1, 40

D_MODEL, N_HEADS, N_BLOCKS, D_FF, DROPOUT = 16, 2, 2, 32, 0.20
EPOCHS, LR, WD, GRAD_CLIP, BATCH = 70, 1e-3, 1e-4, 1.0, 32
SEEDS = (42, 43, 44, 45, 46)
N_BAG, SWA_LAST, PATIENCE = 2, 15, 18

N_MEMB = 4          # conjunctive head: number of learned memberships
SOFT_TAU = 0.35     # soft top-k temperature, on standardised scores
LOGW_RANK_AUX = 0.2 # small LambdaRank term to keep gradients dense early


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
        rk = pd.Series(r).rank(pct=True).to_numpy()
        REL[i, :n] = np.clip(np.floor(rk * 5.0), 0, 4).astype(np.int64)
        SYM[i, :n] = blk["symbol"].to_numpy()
        MWG[i, :n] = (blk["mu_ret14"] * blk["mu_ret28"] * blk["mu_std63_inv"]).to_numpy()

    Xt, Vt = torch.from_numpy(X), torch.from_numpy(VALID)
    Rt, Ft = torch.from_numpy(REL), torch.from_numpy(FWD)
    G_REL = ((2.0 ** REL - 1.0) * VALID).astype(np.float32)
    Gt = torch.from_numpy(G_REL)
    NEG = -1e9
    print(f"[HB] {D} weeks | Nmax={NMAX} | ch={N_IN}", flush=True)

    def ndcg_np(score, rel, valid, k=TOP_K):
        s, r = score[valid], rel[valid]
        if s.size == 0:
            return 0.0
        gain = 2.0 ** r - 1.0
        disc = 1.0 / np.log2(np.arange(2, s.size + 2))
        dcg = (gain[np.argsort(-s)][:k] * disc[:k]).sum()
        idcg = (np.sort(gain)[::-1][:k] * disc[:k]).sum()
        return float(dcg / idcg) if idcg > 0 else 0.0

    # ---------------- model ------------------------------------------------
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
        def __init__(self, head="lin"):
            super().__init__()
            self.head_kind = head
            self.inp = nn.Linear(N_IN, D_MODEL)
            self.blocks = nn.ModuleList([Block() for _ in range(N_BLOCKS)])
            self.ln = nn.LayerNorm(D_MODEL)
            if head == "conj":
                self.memb = nn.Linear(D_MODEL, N_MEMB)
                self.alpha = nn.Parameter(torch.zeros(N_MEMB))   # softplus(0)=0.693
            else:
                self.head = nn.Linear(D_MODEL, 1)

        def forward(self, x, valid):
            pad = ~valid
            h = self.inp(x)
            for b in self.blocks:
                h = b(h, pad)
            h = self.ln(h)
            if self.head_kind == "conj":
                mu = torch.sigmoid(self.memb(h)).clamp(1e-4, 1.0)     # (B,N,M)
                a = F.softplus(self.alpha)                            # >= 0
                s = (a * torch.log(mu)).sum(-1)                       # weighted geometric product
            else:
                s = self.head(h).squeeze(-1)
            return s.masked_fill(pad, NEG)

    for hk in ("lin", "conj"):
        print(f"[HB] params[{hk}] = {sum(p.numel() for p in CSRT(hk).parameters()):,}", flush=True)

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
        """Differentiable top-k membership, normalised to sum 1 per row."""
        vf = valid.float()
        n = vf.sum(1, keepdim=True).clamp_min(1.0)
        mu = (scores * vf).sum(1, keepdim=True) / n
        var = (((scores - mu) * vf) ** 2).sum(1, keepdim=True) / n
        sn = (scores - mu) / var.sqrt().clamp_min(1e-6)
        sn = sn.masked_fill(~valid, -1e4)
        kth = torch.topk(sn, k, dim=1).values[:, -1:].detach()
        w = torch.sigmoid((sn - kth) / tau) * vf
        return w / w.sum(1, keepdim=True).clamp_min(1e-6)

    def logwealth_loss(scores, fwd, valid, gain, rel):
        w = soft_topk_w(scores, valid)
        rp = (w * fwd * valid.float()).sum(1)
        growth = -torch.log1p(rp.clamp(-0.95, 10.0)).mean()
        return growth + LOGW_RANK_AUX * lambda_loss(scores, gain, rel, valid)

    @torch.no_grad()
    def score_idx(m, idx):
        m.eval()
        return (np.concatenate([m(Xt[idx[i:i + 128]], Vt[idx[i:i + 128]]).numpy()
                                for i in range(0, len(idx), 128)])
                if len(idx) else np.zeros((0, NMAX), dtype=np.float32))

    def holdout_logwealth(sc, idx):
        """Deployed metric on holdout: mean log(1+r) of the top-5 equal-weight pick."""
        v = []
        for j, d in enumerate(idx):
            s = np.where(VALID[d], sc[j], -1e9)
            top = np.argsort(-s)[:TOP_K]
            v.append(np.log1p(max(float(np.mean(FWD[d][top])), -0.95)))
        return float(np.mean(v))

    def train_one(tr, ho, seed, head, objective):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        m = CSRT(head)
        opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR / 20)
        best, best_ep, bad, swa, swa_n = -1e9, 0, 0, None, 0
        for ep in range(EPOCHS):
            m.train()
            perm = rng.permutation(tr)
            for i in range(0, len(perm), BATCH):
                c = perm[i:i + BATCH]
                opt.zero_grad()
                s = m(Xt[c], Vt[c])
                loss = (logwealth_loss(s, Ft[c], Vt[c], Gt[c], Rt[c]) if objective == "logw"
                        else lambda_loss(s, Gt[c], Rt[c], Vt[c]))
                if torch.isfinite(loss) and loss.requires_grad:
                    loss.backward()
                    nn.utils.clip_grad_norm_(m.parameters(), GRAD_CLIP)
                    opt.step()
            sch.step()
            if ep >= EPOCHS - SWA_LAST:
                sd = {kk: v.detach().clone() for kk, v in m.state_dict().items()}
                swa = sd if swa is None else {kk: swa[kk] + sd[kk] for kk in sd}
                swa_n += 1
            v = holdout_logwealth(score_idx(m, ho), ho)   # deployed metric, all arms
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

    def walk_forward(tag, head, objective):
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
                    m, bv, be = train_one(tr, ho, s * 100 + bag, head, objective)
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
                         "mean_best_epoch": float(np.mean(eps)),
                         "secs": round(_t.time() - t0, 1)})
            print(f"[HB] {tag} fold {fi:2d} holdLogW={np.mean(bests):+.5f} "
                  f"sd={np.std(bests, ddof=1):.5f} ep={np.mean(eps):.1f} "
                  f"{_t.time() - t0:.0f}s", flush=True)
        return scores, diag

    ARMS = [("lin", "lin", "rank"), ("conj", "conj", "rank"), ("logw", "lin", "logw")]
    S, DG = {}, {}
    for tag, head, obj in ARMS:
        print(f"[HB] === ARM {tag}: head={head} objective={obj} ===", flush=True)
        S[tag], DG[tag] = walk_forward(tag, head, obj)

    # ---------------- evaluation -------------------------------------------
    oos = sorted(S["lin"])
    rng0 = np.random.default_rng(7)

    def book(get):
        rets, turns, nd, pr, vol_pct = [], [], [], [], []
        prev = set()
        for d in oos:
            v = VALID[d]
            s = np.where(v, np.nan_to_num(get(d), nan=-1e9), -1e9)
            top = np.argsort(-s)[:TOP_K]
            rets.append(float(np.mean(FWD[d][top])))
            syms = set(SYM[d][top])
            turns.append(len(syms ^ prev) / max(len(syms), 1))
            prev = syms
            nd.append(ndcg_np(s, REL[d], v))
            pr.append(float((REL[d][top] == 4).mean()))
        rets = np.asarray(rets)
        net = rets - np.asarray(turns) * COST_BPS / 1e4
        eq = np.cumprod(1 + net)
        yrs = (pd.Timestamp(dates[oos[-1]]) - pd.Timestamp(dates[oos[0]])).days / 365
        py = len(net) / yrs
        vol = net.std(ddof=1) * np.sqrt(py)
        dd = 1 - eq / np.maximum.accumulate(eq)
        return {"net_sharpe": float(net.mean() * py / vol) if vol > 0 else float("nan"),
                "net_cagr": float(eq[-1] ** (1 / yrs) - 1), "max_dd": float(dd.max()),
                "ndcg5": float(np.mean(nd)), "precision5": float(np.mean(pr)),
                "mult": float(eq[-1]), "_eq": eq}

    RES = {
        "CSRT-conj (H1)": book(lambda d: S["conj"][d]),
        "CSRT-logw (H2)": book(lambda d: S["logw"][d]),
        "CSRT-lin (control)": book(lambda d: S["lin"][d]),
        "MWG hand rule": book(lambda d: MWG[d]),
        "random": book(lambda d: rng0.random(NMAX)),
    }
    for k, v in RES.items():
        print(f"[HB] {k:<22} Sharpe {v['net_sharpe']:.2f} CAGR {v['net_cagr']:.1%} "
              f"DD {v['max_dd']:.1%} NDCG {v['ndcg5']:.4f} prec {v['precision5']:.3f} "
              f"{v['mult']:.1f}x", flush=True)

    import statistics as st
    payload = {
        "arms": {t: {"head": h, "objective": o} for t, h, o in ARMS},
        "results": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
                    for k, v in RES.items()},
        "stability": {t: {"seed_sd": st.mean(x["seed_sd"] for x in DG[t]),
                          "best_epoch": st.mean(x["mean_best_epoch"] for x in DG[t])}
                      for t in S},
        "oos": {"weeks": len(oos), "start": str(pd.Timestamp(dates[oos[0]]).date()),
                "end": str(pd.Timestamp(dates[oos[-1]]).date())},
        "config": {"n_memb": N_MEMB, "soft_tau": SOFT_TAU, "logw_rank_aux": LOGW_RANK_AUX,
                   "early_stop_metric": "holdout book log-wealth (all arms)"},
        "diag": DG,
    }

    rows = []
    for d in oos:
        v = VALID[d]
        rows.append(pd.DataFrame({"date": dates[d], "symbol": SYM[d][v],
                                  "conj": S["conj"][d][v], "logw": S["logw"][d][v],
                                  "lin": S["lin"][d][v], "mwg": MWG[d][v],
                                  "fwd": FWD[d][v], "rel": REL[d][v]}))
    pd.concat(rows, ignore_index=True).to_parquet(out / "csrt_v4_scores.parquet", index=False)

    fig, ax = plt.subplots(figsize=(13, 7))
    dd_ = [pd.Timestamp(dates[d]) for d in oos]
    for (nm, r), c in zip(RES.items(), ["#7c3aed", "#059669", "#f59e0b", "#111827", "#9ca3af"]):
        ax.plot(dd_, r["_eq"], lw=1.6, color=c,
                label=f"{nm} — Sharpe {r['net_sharpe']:.2f} | {r['mult']:.0f}x | prec {r['precision5']:.3f}")
    ax.set_yscale("log")
    ax.set_ylabel("Equity OOS, net 10bps (log)")
    ax.set_title("CSRT v4 — conjunctive head (H1) and set-level log-wealth (H2)\n"
                 f"selection only, top-{TOP_K} equal weight, weekly | "
                 f"{payload['oos']['start']} → {payload['oos']['end']}", fontsize=12)
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=.25, which="both")
    fig.tight_layout()
    png = out / "csrt_v4.png"
    fig.savefig(png, dpi=140)
    plt.close(fig)
    (out / "csrt_v4_result.json").write_text(json.dumps(payload, indent=2))
    quant_vol.commit()
    return {"payload": payload, "png": png.read_bytes()}


@app.local_entrypoint()
def main():
    r = run.remote()
    p = r["payload"]
    repo = Path(__file__).resolve().parent
    (repo / "charts" / "claude_code_csrt_v4.png").write_bytes(r["png"])
    (repo / "reports" / "claude_code_csrt_v4.json").write_text(json.dumps(p, indent=2))

    print(f"\n{'=' * 92}")
    print(f"CSRT v4 — selection only, equal weight | OOS {p['oos']['start']} -> {p['oos']['end']} "
          f"({p['oos']['weeks']} weeks)")
    print(f"{'=' * 92}")
    print(f"{'':<22}{'netSharpe':>11}{'netCAGR':>10}{'MaxDD':>9}{'NDCG@5':>10}{'prec@5':>9}{'mult':>9}")
    for k, v in p["results"].items():
        print(f"{k:<22}{v['net_sharpe']:>11.2f}{v['net_cagr']:>10.1%}{v['max_dd']:>9.1%}"
              f"{v['ndcg5']:>10.4f}{v['precision5']:>9.3f}{v['mult']:>8.1f}x")
    print("-" * 92)
    for t, s in p["stability"].items():
        print(f"  {t:<6} seed_sd {s['seed_sd']:.5f}   mean best_epoch {s['best_epoch']:.1f}")
    print(f"{'=' * 92}")
