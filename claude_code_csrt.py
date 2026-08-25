"""
CLAUDE CODE — CSRT: Cross-Sectional Ranking Transformer.

A small permutation-equivariant transformer that attends over the ~40 assets
alive in a given week and ranks them, trained with a LambdaRank objective
weighted by |ΔNDCG@5| so the gradient concentrates on the top of the ranking.

Two things here are new relative to everything already tried in this repo:

  1. CROSS-SECTIONAL ATTENTION. Phase-7 NFN was pointwise: each asset went
     through the net alone and only saw its peers through the cross-sectional
     z-score at the input. CSRT lets assets attend to each other inside the
     date, so "high momentum BY THIS WEEK'S STANDARDS" is representable.
  2. LISTWISE TOP-HEAVY LOSS. NFN used twin-head BCE on quintiles. LambdaRank
     weights each pair by how much swapping it moves NDCG@5.

Inputs are deliberately only the PI's three: ret14, ret28, std63 — each
expanded into a raw z plus three cross-sectional Gaussian memberships
(high / low / mid), giving 12 channels.

Reference meter in the same run: LightGBM with objective='lambdarank' on the
identical folds — if the GBDT matches the transformer, the transformer is not
earning its complexity.

Dead-asset convention: a name that stops pricing between t and t+1 gets
fwd_ret = 0 (matching claude_code_baseline.py, so the MWG bar and CSRT are
compared on identical terms) and relevance 0. The count is reported.

BACKTEST ONLY. CPU only.
Usage: modal run claude_code_csrt.py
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
    .pip_install(
        "numpy", "pandas==2.2.2", "pyarrow", "scipy", "matplotlib",
        "torch==2.4.1", "lightgbm==4.5.0",
    )
    .env({"PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "8"})
)
app = modal.App(APP_NAME, image=image)

DATASET = "/data/quant/claude_code/dataset.parquet"
OUT_DIR = "/data/quant/claude_code"

# ---- protocol ------------------------------------------------------------
TOP_K = 5
COST_BPS = 10.0
BURN_WEEKS = 208
RETRAIN_EVERY = 26
EMBARGO = 1
INNER_HOLDOUT = 40

# ---- model / training ----------------------------------------------------
D_MODEL, N_HEADS, N_BLOCKS, D_FF, DROPOUT = 16, 2, 2, 32, 0.20
EPOCHS, LR, WD, GRAD_CLIP, BATCH = 60, 1e-3, 1e-4, 1.0, 32
SEEDS = (42, 43, 44)
N_BAG = 2
SWA_LAST = 8
PATIENCE = 15


@app.function(volumes={"/data/quant": quant_vol}, cpu=16.0, memory=65536, timeout=10800)
def run() -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from scipy.stats import norm as nmr

    torch.set_num_threads(8)
    out = Path(OUT_DIR)
    out.mkdir(parents=True, exist_ok=True)

    # ---------------- data ----------------------------------------------
    ds = pd.read_parquet(DATASET).sort_values(["date", "id"]).reset_index(drop=True)
    n_nan_fwd = int(ds["fwd_ret"].isna().sum())
    print(f"[HB] dataset {len(ds):,} rows | dead-between-rebalance rows: {n_nan_fwd:,} "
          f"({n_nan_fwd / len(ds):.2%}) -> fwd=0, rel=0", flush=True)
    ds["fwd_ret"] = ds["fwd_ret"].fillna(0.0)
    ds["fwd_rank"] = ds.groupby("date")["fwd_ret"].rank(pct=True)

    dates = np.array(sorted(ds["date"].unique()))
    D = len(dates)
    FEATS = ["ret14", "ret28", "std63"]
    NMAX = int(ds.groupby("date").size().max())
    N_IN = 4 * len(FEATS)
    print(f"[HB] {D} weeks | Nmax={NMAX} | channels={N_IN}", flush=True)

    X = np.zeros((D, NMAX, N_IN), dtype=np.float32)
    VALID = np.zeros((D, NMAX), dtype=bool)
    REL = np.zeros((D, NMAX), dtype=np.int64)
    FWD = np.zeros((D, NMAX), dtype=np.float64)
    SYM = np.full((D, NMAX), "", dtype=object)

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
        rk = blk["fwd_rank"].to_numpy(dtype=np.float64)
        REL[i, :n] = np.clip(np.floor(np.nan_to_num(rk, nan=0.0) * 5.0), 0, 4).astype(np.int64)
        FWD[i, :n] = blk["fwd_ret"].to_numpy(dtype=np.float64)
        SYM[i, :n] = blk["symbol"].to_numpy()

    Xt = torch.from_numpy(X)
    Vt = torch.from_numpy(VALID)
    Rt = torch.from_numpy(REL)
    NEG = -1e9

    # ---------------- metrics -------------------------------------------
    def ndcg_np(score, rel, valid, k=TOP_K):
        s, r = score[valid], rel[valid]
        if s.size == 0:
            return 0.0
        gain = 2.0 ** r - 1.0
        disc = 1.0 / np.log2(np.arange(2, s.size + 2))
        dcg = (gain[np.argsort(-s)][:k] * disc[:k]).sum()
        idcg = (np.sort(gain)[::-1][:k] * disc[:k]).sum()
        return float(dcg / idcg) if idcg > 0 else 0.0

    # ---------------- model ----------------------------------------------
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
            s = self.head(self.ln(h)).squeeze(-1)
            return s.masked_fill(pad, NEG)

    n_params = sum(p.numel() for p in CSRT().parameters())
    print(f"[HB] CSRT params = {n_params:,}", flush=True)

    # ---------------- batched masked LambdaRank ---------------------------
    def lambda_loss(scores, rel, valid, k=TOP_K):
        """Pairwise logistic loss weighted by |dNDCG@k|, masked, batched."""
        B, N = scores.shape
        vf = valid.float()
        gain = (2.0 ** rel.float() - 1.0) * vf

        ideal = torch.sort(gain, dim=1, descending=True).values
        dall = 1.0 / torch.log2(torch.arange(2, N + 2, device=scores.device, dtype=torch.float32))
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

    @torch.no_grad()
    def score_idx(model, idx):
        model.eval()
        o = []
        for i in range(0, len(idx), 128):
            c = idx[i:i + 128]
            o.append(model(Xt[c], Vt[c]).numpy())
        return np.concatenate(o) if o else np.zeros((0, NMAX), dtype=np.float32)

    def train_one(tr_idx, ho_idx, seed):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        m = CSRT()
        opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR / 20)
        best, best_ep, bad, swa, swa_n = -1e9, 0, 0, None, 0

        for ep in range(EPOCHS):
            m.train()
            perm = rng.permutation(tr_idx)
            for i in range(0, len(perm), BATCH):
                c = perm[i:i + BATCH]
                opt.zero_grad()
                loss = lambda_loss(m(Xt[c], Vt[c]), Rt[c], Vt[c])
                if torch.isfinite(loss) and loss.requires_grad:
                    loss.backward()
                    nn.utils.clip_grad_norm_(m.parameters(), GRAD_CLIP)
                    opt.step()
            sch.step()

            if ep >= EPOCHS - SWA_LAST:
                sd = {kk: v.detach().clone() for kk, v in m.state_dict().items()}
                swa = sd if swa is None else {kk: swa[kk] + sd[kk] for kk in sd}
                swa_n += 1

            sc = score_idx(m, ho_idx)
            v = float(np.mean([ndcg_np(sc[j], REL[d], VALID[d]) for j, d in enumerate(ho_idx)]))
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

    # ---------------- walk-forward ----------------------------------------
    folds, t = [], BURN_WEEKS
    while t + EMBARGO < D:
        te = min(t + RETRAIN_EVERY, D)
        folds.append((t, t + EMBARGO, te))
        t = te
    print(f"[HB] {len(folds)} folds | OOS weeks {D - BURN_WEEKS - EMBARGO}", flush=True)

    csrt_s, lgb_s = {}, {}
    diag = []
    import lightgbm as lgb
    import time as _t

    for fi, (a1, b0, b1) in enumerate(folds):
        t0 = _t.time()
        tr_all = np.arange(0, a1)
        ho = tr_all[-INNER_HOLDOUT:]
        tr = tr_all[:-INNER_HOLDOUT - EMBARGO]
        te = np.arange(b0, b1)
        if len(tr) < 60 or len(te) == 0:
            continue

        models, bests, eps = [], [], []
        for s in SEEDS:
            for bag in range(N_BAG):
                m, bv, be = train_one(tr, ho, seed=s * 100 + bag)
                models.append(m); bests.append(bv); eps.append(be)

        ranks = []
        for m in models:
            sc = score_idx(m, te)
            r = np.full_like(sc, np.nan, dtype=np.float64)
            for j, d in enumerate(te):
                v = VALID[d]
                r[j, v] = pd.Series(sc[j, v]).rank(pct=True).to_numpy()
            ranks.append(r)
        avg = np.nanmean(np.stack(ranks), axis=0)
        for j, d in enumerate(te):
            csrt_s[d] = avg[j]

        # ---- LightGBM lambdarank meter, identical folds ----
        Xtr = np.concatenate([X[d][VALID[d]] for d in tr])
        ytr = np.concatenate([REL[d][VALID[d]] for d in tr])
        gtr = [int(VALID[d].sum()) for d in tr]
        # native API on purpose: the sklearn wrapper breaks on scikit-learn>=1.6
        lgb_params = {"objective": "lambdarank", "metric": "ndcg",
                      "ndcg_eval_at": [TOP_K], "label_gain": [0, 1, 3, 7, 15],
                      "learning_rate": 0.05, "num_leaves": 15, "min_data_in_leaf": 40,
                      "feature_fraction": 0.8, "lambda_l2": 1.0,
                      "verbose": -1, "num_threads": 8}
        bst = lgb.train(lgb_params, lgb.Dataset(Xtr, label=ytr, group=gtr),
                        num_boost_round=300)
        for d in te:
            v = VALID[d]
            r = np.full(NMAX, np.nan)
            r[v] = pd.Series(bst.predict(X[d][v])).rank(pct=True).to_numpy()
            lgb_s[d] = r

        disp = float(np.max(bests) - np.min(bests))
        diag.append({"fold": fi, "n_train": int(len(tr)), "n_test": int(len(te)),
                     "hold_ndcg_mean": float(np.mean(bests)), "seed_dispersion": disp,
                     "mean_best_epoch": float(np.mean(eps)), "secs": round(_t.time() - t0, 1)})
        print(f"[HB] fold {fi:2d} tr={len(tr):3d} te={len(te):2d} "
              f"holdNDCG={np.mean(bests):.4f} disp={disp:.4f} ep={np.mean(eps):.1f} "
              f"{_t.time() - t0:.0f}s", flush=True)

    # ---------------- evaluation ------------------------------------------
    oos = sorted(csrt_s)
    rng0 = np.random.default_rng(7)

    def book(get):
        rets, turns, nd, pr = [], [], [], []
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
        # oos holds integer date INDICES, not timestamps: pd.Timestamp(int)
        # would read them as nanoseconds since the epoch and give yrs = 0.
        yrs = (pd.Timestamp(dates[oos[-1]]) - pd.Timestamp(dates[oos[0]])).days / 365
        py = len(net) / yrs
        vol = net.std(ddof=1) * np.sqrt(py)
        dd = 1 - eq / np.maximum.accumulate(eq)
        return {"net_sharpe": float(net.mean() * py / vol) if vol > 0 else float("nan"),
                "net_cagr": float(eq[-1] ** (1 / yrs) - 1), "max_dd": float(dd.max()),
                "ndcg5": float(np.mean(nd)), "precision5": float(np.mean(pr)),
                "n_weeks": int(len(net)), "years": float(yrs), "_eq": eq}

    mwg_by_date = {}
    for i, (d, blk) in enumerate(ds.groupby("date", sort=True)):
        r = np.full(NMAX, np.nan)
        n = len(blk)
        r[:n] = (blk["mu_ret14"] * blk["mu_ret28"] * blk["mu_std63_inv"]).to_numpy()
        mwg_by_date[i] = r

    RES = {
        "CSRT (transformer)": book(lambda d: csrt_s[d]),
        "LightGBM lambdarank": book(lambda d: lgb_s[d]),
        "MWG hand rule": book(lambda d: mwg_by_date[d]),
        "random": book(lambda d: rng0.random(NMAX)),
    }

    payload = {
        "model": {"name": "CSRT", "params": int(n_params), "d_model": D_MODEL,
                  "blocks": N_BLOCKS, "heads": N_HEADS, "dropout": DROPOUT,
                  "loss": "LambdaRank |dNDCG@5|", "inputs": int(N_IN),
                  "seeds": list(SEEDS), "bags": N_BAG, "batch": BATCH},
        "protocol": {"top_k": TOP_K, "burn_weeks": BURN_WEEKS, "retrain_every": RETRAIN_EVERY,
                     "embargo": EMBARGO, "cost_bps": COST_BPS, "n_folds": len(diag),
                     "dead_rows": n_nan_fwd},
        "oos": {"weeks": len(oos), "start": str(pd.Timestamp(dates[oos[0]]).date()),
                "end": str(pd.Timestamp(dates[oos[-1]]).date())},
        "diagnostics": diag,
        "results": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
                    for k, v in RES.items()},
    }
    print(json.dumps(payload["results"], indent=2), flush=True)

    fig, ax = plt.subplots(figsize=(13, 7))
    dd_ = [pd.Timestamp(dates[d]) for d in oos]
    for (nm, r), c in zip(RES.items(), ["#dc2626", "#2563eb", "#111827", "#9ca3af"]):
        ax.plot(dd_, r["_eq"], lw=1.6, color=c,
                label=f"{nm} — Sharpe {r['net_sharpe']:.2f} | NDCG@5 {r['ndcg5']:.3f} | prec@5 {r['precision5']:.3f}")
    ax.set_yscale("log")
    ax.set_ylabel("Equity OOS, net 10bps (log)")
    ax.set_title(f"CSRT vs LightGBM-lambdarank vs hand rule — walk-forward OOS\n"
                 f"top-{TOP_K} weekly | retrain {RETRAIN_EVERY}w | {n_params:,} params | "
                 f"{payload['oos']['start']} → {payload['oos']['end']}", fontsize=12)
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=.25, which="both")
    fig.tight_layout()
    png = out / "csrt_oos.png"
    fig.savefig(png, dpi=140)
    plt.close(fig)

    (out / "csrt_result.json").write_text(json.dumps(payload, indent=2))
    quant_vol.commit()
    return {"payload": payload, "png": png.read_bytes()}


@app.local_entrypoint()
def main():
    r = run.remote()
    p = r["payload"]
    repo = Path(__file__).resolve().parent
    (repo / "charts" / "claude_code_csrt.png").write_bytes(r["png"])
    (repo / "reports" / "claude_code_csrt.json").write_text(json.dumps(p, indent=2))

    print(f"\n{'=' * 86}")
    print(f"CSRT — {p['model']['params']:,} params | {p['model']['loss']} | {p['protocol']['n_folds']} folds")
    print(f"OOS {p['oos']['start']} -> {p['oos']['end']}  ({p['oos']['weeks']} weeks)")
    print(f"{'=' * 86}")
    print(f"{'':<24}{'netSharpe':>11}{'netCAGR':>10}{'MaxDD':>9}{'NDCG@5':>9}{'prec@5':>9}")
    for k, v in p["results"].items():
        print(f"{k:<24}{v['net_sharpe']:>11.2f}{v['net_cagr']:>10.1%}"
              f"{v['max_dd']:>9.1%}{v['ndcg5']:>9.3f}{v['precision5']:>9.3f}")
    print(f"{'=' * 86}")
    d = p["diagnostics"]
    if d:
        import statistics as st
        print(f"seed dispersion mean {st.mean(x['seed_dispersion'] for x in d):.4f} (bar <=0.010) | "
              f"mean best_epoch {st.mean(x['mean_best_epoch'] for x in d):.1f} | "
              f"total {sum(x['secs'] for x in d):.0f}s")
