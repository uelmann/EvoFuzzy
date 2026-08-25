"""
CLAUDE CODE — CSRT v2: stability craft + P&L-aligned loss + vol-matched null.

Three changes over claude_code_csrt.py, in the order they were pre-declared:

  (1) STABILITY. 5 seeds x 2 bags (was 3x2), 70 epochs, SWA over the last 15.
      v1 measured seed dispersion 0.0369 against the house bar of 0.010, which
      made the CSRT-vs-hand-rule gap smaller than the noise. This is the same
      craft that took Phase 7.c NFN from 0.0231 to 0.0077.

  (2) P&L-ALIGNED LOSS (the A/B). v1 weighted LambdaRank pairs by |dNDCG@5|
      computed on a 5-grade relevance from the forward-return QUINTILE. That
      optimises "get the class right" while the book pays on MAGNITUDE — the
      hypothesis for why v1 was the best ranker (NDCG@5 0.418) and still the
      worse book (Sharpe 0.97 vs 1.05). Mode "ret" replaces the gain
      2^rel - 1 with the winsorised cross-sectional excess return.
      Both modes are trained on identical seeds -> paired comparison.
      EVALUATION metrics are identical in both arms (quintile NDCG@5), so the
      A/B measures the loss, not the yardstick.

  (3) VOL-MATCHED NULL. Forward returns are permuted WITHIN std63 quintile
      WITHIN date, so the null keeps the volatility-return relationship and
      destroys only the name-specific signal. A plain shuffle would be too
      easy to beat here: std63 is one of three inputs and the hand rule's
      score correlates -0.44 with it, so a plain-null model could "win" on
      the low-vol tilt alone. Same construction as forge.shuffle_fwd_vol.

BACKTEST ONLY. CPU only.
Usage: modal run --detach claude_code_csrt_v2.py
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

NULL_FOLDS = (3, 7, 11, 15)
NULL_REPLICATES = 15
NULL_SEEDS = (42, 43)
VOL_BUCKETS = 5


@app.function(volumes={"/data/quant": quant_vol}, cpu=16.0, memory=65536, timeout=14400)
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

    # ---------------- data ----------------------------------------------
    ds = pd.read_parquet(DATASET).sort_values(["date", "id"]).reset_index(drop=True)
    ds["fwd_ret"] = ds["fwd_ret"].fillna(0.0)
    dates = np.array(sorted(ds["date"].unique()))
    D = len(dates)
    FEATS = ["ret14", "ret28", "std63"]
    NMAX = int(ds.groupby("date").size().max())
    N_IN = 4 * len(FEATS)

    X = np.zeros((D, NMAX, N_IN), dtype=np.float32)
    VALID = np.zeros((D, NMAX), dtype=bool)
    FWD = np.zeros((D, NMAX), dtype=np.float64)
    STD = np.zeros((D, NMAX), dtype=np.float64)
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
        FWD[i, :n] = blk["fwd_ret"].to_numpy(dtype=np.float64)
        STD[i, :n] = blk["std63"].to_numpy(dtype=np.float64)
        SYM[i, :n] = blk["symbol"].to_numpy()
        MWG[i, :n] = (blk["mu_ret14"] * blk["mu_ret28"] * blk["mu_std63_inv"]).to_numpy()

    Xt, Vt = torch.from_numpy(X), torch.from_numpy(VALID)
    NEG = -1e9
    print(f"[HB] {D} weeks | Nmax={NMAX} | ch={N_IN}", flush=True)

    # ---------------- labels from a forward-return matrix -----------------
    def build_labels(fwd):
        """REL = quintile grade (evaluation, always the same yardstick).
           GAIN_rel = 2^REL - 1 ; GAIN_ret = winsorised cross-sectional excess."""
        rel = np.zeros((D, NMAX), dtype=np.int64)
        g_ret = np.zeros((D, NMAX), dtype=np.float32)
        for i in range(D):
            v = VALID[i]
            if v.sum() < 5:
                continue
            r = fwd[i, v]
            rk = pd.Series(r).rank(pct=True).to_numpy()
            rel[i, v] = np.clip(np.floor(rk * 5.0), 0, 4).astype(np.int64)
            exc = r - np.median(r)
            up = exc[exc > 0]
            cap = np.quantile(up, 0.95) if up.size >= 5 else (up.max() if up.size else 1.0)
            g_ret[i, v] = np.clip(exc, 0.0, max(cap, 1e-9)).astype(np.float32)
        g_rel = (2.0 ** rel - 1.0).astype(np.float32) * VALID
        return rel, g_rel, g_ret

    REL, G_REL, G_RET = build_labels(FWD)
    Rt = torch.from_numpy(REL)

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

    n_params = sum(p.numel() for p in CSRT().parameters())
    print(f"[HB] params={n_params:,} | seeds={len(SEEDS)}x{N_BAG} bags", flush=True)

    def lambda_loss(scores, gain, rel, valid, k=TOP_K):
        """LambdaRank: pairwise logistic weighted by |dNDCG@k| built from `gain`."""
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

    @torch.no_grad()
    def score_idx(m, idx):
        m.eval()
        return np.concatenate([m(Xt[idx[i:i + 128]], Vt[idx[i:i + 128]]).numpy()
                               for i in range(0, len(idx), 128)]) if len(idx) else np.zeros((0, NMAX))

    def train_one(tr, ho, seed, Gt, Rl, rel_np, epochs=EPOCHS):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        m = CSRT()
        opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=LR / 20)
        best, best_ep, bad, swa, swa_n = -1e9, 0, 0, None, 0
        for ep in range(epochs):
            m.train()
            perm = rng.permutation(tr)
            for i in range(0, len(perm), BATCH):
                c = perm[i:i + BATCH]
                opt.zero_grad()
                loss = lambda_loss(m(Xt[c], Vt[c]), Gt[c], Rl[c], Vt[c])
                if torch.isfinite(loss) and loss.requires_grad:
                    loss.backward()
                    nn.utils.clip_grad_norm_(m.parameters(), GRAD_CLIP)
                    opt.step()
            sch.step()
            if ep >= epochs - SWA_LAST:
                sd = {kk: v.detach().clone() for kk, v in m.state_dict().items()}
                swa = sd if swa is None else {kk: swa[kk] + sd[kk] for kk in sd}
                swa_n += 1
            sc = score_idx(m, ho)
            v = float(np.mean([ndcg_np(sc[j], rel_np[d], VALID[d]) for j, d in enumerate(ho)]))
            if v > best:
                best, best_ep, bad = v, ep, 0
            else:
                bad += 1
                if bad >= PATIENCE and ep >= epochs - SWA_LAST - 1:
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

    def walk_forward(gain_np, rel_np, tag, seeds=SEEDS, bags=N_BAG):
        Gt, Rl = torch.from_numpy(gain_np), torch.from_numpy(rel_np)
        scores, diag = {}, []
        for fi, (a1, b0, b1) in enumerate(folds):
            t0 = _t.time()
            tr_all = np.arange(0, a1)
            ho, tr = tr_all[-INNER_HOLDOUT:], tr_all[:-INNER_HOLDOUT - EMBARGO]
            te = np.arange(b0, b1)
            if len(tr) < 60 or len(te) == 0:
                continue
            bests, eps, ranks = [], [], []
            for s in seeds:
                for bag in range(bags):
                    m, bv, be = train_one(tr, ho, s * 100 + bag, Gt, Rl, rel_np)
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
            disp = float(np.max(bests) - np.min(bests))
            diag.append({"fold": fi, "hold_ndcg_mean": float(np.mean(bests)),
                         "seed_dispersion": disp, "mean_best_epoch": float(np.mean(eps)),
                         "secs": round(_t.time() - t0, 1)})
            print(f"[HB] {tag} fold {fi:2d} NDCG={np.mean(bests):.4f} disp={disp:.4f} "
                  f"ep={np.mean(eps):.1f} {_t.time() - t0:.0f}s", flush=True)
        return scores, diag

    print("[HB] === ARM A: gain = 2^rel-1 (quintile) ===", flush=True)
    sc_rel, dg_rel = walk_forward(G_REL, REL, "rel")
    print("[HB] === ARM B: gain = winsorised excess return ===", flush=True)
    sc_ret, dg_ret = walk_forward(G_RET, REL, "ret")

    # ---------------- books -------------------------------------------------
    oos = sorted(sc_rel)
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
        yrs = (pd.Timestamp(dates[oos[-1]]) - pd.Timestamp(dates[oos[0]])).days / 365
        py = len(net) / yrs
        vol = net.std(ddof=1) * np.sqrt(py)
        dd = 1 - eq / np.maximum.accumulate(eq)
        return {"net_sharpe": float(net.mean() * py / vol) if vol > 0 else float("nan"),
                "net_cagr": float(eq[-1] ** (1 / yrs) - 1), "max_dd": float(dd.max()),
                "ndcg5": float(np.mean(nd)), "precision5": float(np.mean(pr)),
                "n_weeks": int(len(net)), "_eq": eq}

    RES = {
        "CSRT-ret (P&L loss)": book(lambda d: sc_ret[d]),
        "CSRT-rel (quintile loss)": book(lambda d: sc_rel[d]),
        "MWG hand rule": book(lambda d: MWG[d]),
        "random": book(lambda d: rng0.random(NMAX)),
    }
    for k, v in RES.items():
        print(f"[HB] {k:<28} Sharpe {v['net_sharpe']:.2f} NDCG {v['ndcg5']:.4f} "
              f"prec {v['precision5']:.3f}", flush=True)

    # ---------------- vol-matched null --------------------------------------
    best_tag = max(("ret", "rel"),
                   key=lambda t_: RES[f"CSRT-{t_} ({'P&L' if t_ == 'ret' else 'quintile'} loss)"]["net_sharpe"])
    best_gain = G_RET if best_tag == "ret" else G_REL
    print(f"[HB] === NULL on arm '{best_tag}': {len(NULL_FOLDS)} folds x "
          f"{NULL_REPLICATES} replicates ===", flush=True)

    # vol quintile per date, from std63
    BUCK = np.full((D, NMAX), -1, dtype=np.int64)
    for i in range(D):
        v = VALID[i]
        if v.sum() >= VOL_BUCKETS:
            BUCK[i, v] = pd.qcut(STD[i, v], VOL_BUCKETS, labels=False, duplicates="drop")

    def shuffle_fwd_vol(seed):
        rng = np.random.default_rng(seed)
        f = FWD.copy()
        for i in range(D):
            v = VALID[i]
            if v.sum() < 5:
                continue
            for b in np.unique(BUCK[i, v]):
                idx = np.flatnonzero(v & (BUCK[i] == b))
                if idx.size > 1:
                    f[i, idx] = f[i, rng.permutation(idx)]
        return f

    null_rows = []
    for fi in NULL_FOLDS:
        if fi >= len(folds):
            continue
        a1, b0, b1 = folds[fi]
        tr_all = np.arange(0, a1)
        ho, tr = tr_all[-INNER_HOLDOUT:], tr_all[:-INNER_HOLDOUT - EMBARGO]
        te = np.arange(b0, b1)
        real = float(np.mean([ndcg_np(np.nan_to_num(
            (sc_ret if best_tag == "ret" else sc_rel)[d], nan=-1e9), REL[d], VALID[d]) for d in te]))
        vals = []
        for rep in range(NULL_REPLICATES):
            fs = shuffle_fwd_vol(1000 * fi + rep)
            rel_s, grel_s, gret_s = build_labels(fs)
            gain_s = gret_s if best_tag == "ret" else grel_s
            Gt, Rl = torch.from_numpy(gain_s), torch.from_numpy(rel_s)
            rk = []
            for s in NULL_SEEDS:
                m, _, _ = train_one(tr, ho, s * 100 + rep, Gt, Rl, rel_s)
                sc = score_idx(m, te)
                rr = np.full_like(sc, np.nan, dtype=np.float64)
                for j, d in enumerate(te):
                    v = VALID[d]
                    rr[j, v] = pd.Series(sc[j, v]).rank(pct=True).to_numpy()
                rk.append(rr)
            avg = np.nanmean(np.stack(rk), axis=0)
            vals.append(float(np.mean([ndcg_np(np.nan_to_num(avg[j], nan=-1e9), rel_s[d], VALID[d])
                                       for j, d in enumerate(te)])))
        vals = np.asarray(vals)
        row = {"fold": int(fi), "real": real, "null_mean": float(vals.mean()),
               "null_sd": float(vals.std(ddof=1)), "null_p95": float(np.quantile(vals, 0.95)),
               "exceeds_p95": bool(real > np.quantile(vals, 0.95)),
               "z": float((real - vals.mean()) / vals.std(ddof=1)) if vals.std(ddof=1) > 0 else 0.0}
        null_rows.append(row)
        print(f"[HB] null fold {fi:2d}: real {real:.4f} vs null {vals.mean():.4f}"
              f"±{vals.std(ddof=1):.4f} p95 {row['null_p95']:.4f} "
              f"{'EXCEEDS' if row['exceeds_p95'] else 'no'} z={row['z']:+.2f}", flush=True)

    zs = np.array([r["z"] for r in null_rows])
    stouffer = float(zs.sum() / np.sqrt(len(zs))) if len(zs) else float("nan")
    n_exceed = int(sum(r["exceeds_p95"] for r in null_rows))
    verdict = "GREEN" if (n_exceed >= 3 and stouffer > 2.0) else "PARKED"
    print(f"[HB] NULL VERDICT {verdict} | exceed {n_exceed}/{len(null_rows)} | "
          f"Stouffer z={stouffer:+.3f}", flush=True)

    import statistics as st
    payload = {
        "model": {"params": int(n_params), "seeds": list(SEEDS), "bags": N_BAG,
                  "epochs": EPOCHS, "swa_last": SWA_LAST},
        "results": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
                    for k, v in RES.items()},
        "stability": {
            "rel_seed_dispersion": st.mean(x["seed_dispersion"] for x in dg_rel),
            "ret_seed_dispersion": st.mean(x["seed_dispersion"] for x in dg_ret),
            "rel_best_epoch": st.mean(x["mean_best_epoch"] for x in dg_rel),
            "ret_best_epoch": st.mean(x["mean_best_epoch"] for x in dg_ret),
        },
        "null": {"arm": best_tag, "folds": null_rows, "n_exceed": n_exceed,
                 "stouffer_z": stouffer, "verdict": verdict,
                 "replicates": NULL_REPLICATES},
        "oos": {"weeks": len(oos), "start": str(pd.Timestamp(dates[oos[0]]).date()),
                "end": str(pd.Timestamp(dates[oos[-1]]).date())},
        "diag": {"rel": dg_rel, "ret": dg_ret},
    }

    fig, ax = plt.subplots(figsize=(13, 7))
    dd_ = [pd.Timestamp(dates[d]) for d in oos]
    for (nm, r), c in zip(RES.items(), ["#dc2626", "#f59e0b", "#111827", "#9ca3af"]):
        ax.plot(dd_, r["_eq"], lw=1.6, color=c,
                label=f"{nm} — Sharpe {r['net_sharpe']:.2f} | NDCG@5 {r['ndcg5']:.4f}")
    ax.set_yscale("log")
    ax.set_ylabel("Equity OOS, net 10bps (log)")
    ax.set_title(f"CSRT v2 — loss A/B + stability craft | null {verdict} "
                 f"(z={stouffer:+.2f}, {n_exceed}/{len(null_rows)})\n"
                 f"top-{TOP_K} weekly | {payload['oos']['start']} → {payload['oos']['end']} | "
                 f"{n_params:,} params", fontsize=12)
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=.25, which="both")
    fig.tight_layout()
    png = out / "csrt_v2.png"
    fig.savefig(png, dpi=140)
    plt.close(fig)
    (out / "csrt_v2_result.json").write_text(json.dumps(payload, indent=2))
    quant_vol.commit()
    return {"payload": payload, "png": png.read_bytes()}


@app.local_entrypoint()
def main():
    r = run.remote()
    p = r["payload"]
    repo = Path(__file__).resolve().parent
    (repo / "charts" / "claude_code_csrt_v2.png").write_bytes(r["png"])
    (repo / "reports" / "claude_code_csrt_v2.json").write_text(json.dumps(p, indent=2))

    print(f"\n{'=' * 88}")
    print(f"CSRT v2 — {p['model']['params']:,} params | {len(p['model']['seeds'])}x{p['model']['bags']} models/fold")
    print(f"OOS {p['oos']['start']} -> {p['oos']['end']}  ({p['oos']['weeks']} weeks)")
    print(f"{'=' * 88}")
    print(f"{'':<28}{'netSharpe':>11}{'netCAGR':>10}{'MaxDD':>9}{'NDCG@5':>10}{'prec@5':>9}")
    for k, v in p["results"].items():
        print(f"{k:<28}{v['net_sharpe']:>11.2f}{v['net_cagr']:>10.1%}"
              f"{v['max_dd']:>9.1%}{v['ndcg5']:>10.4f}{v['precision5']:>9.3f}")
    s = p["stability"]
    print("-" * 88)
    print(f"seed dispersion  rel {s['rel_seed_dispersion']:.4f}  ret {s['ret_seed_dispersion']:.4f}   (bar <=0.010)")
    print(f"mean best_epoch  rel {s['rel_best_epoch']:.1f}  ret {s['ret_best_epoch']:.1f}   (bar >=8)")
    n = p["null"]
    print("-" * 88)
    print(f"VOL-MATCHED NULL on arm '{n['arm']}' — {n['verdict']}: "
          f"exceed {n['n_exceed']}/{len(n['folds'])} folds, Stouffer z = {n['stouffer_z']:+.3f}")
    for f in n["folds"]:
        print(f"   fold {f['fold']:2d}: real {f['real']:.4f} | null {f['null_mean']:.4f}"
              f"±{f['null_sd']:.4f} | p95 {f['null_p95']:.4f} | z {f['z']:+.2f}")
    print(f"{'=' * 88}")
