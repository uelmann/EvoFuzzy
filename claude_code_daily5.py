"""
CLAUDE CODE — daily rebalance, part 2: WHY did the model die?

Part 1 result (claude_code_daily.py): on the daily grid the hand rule JUMPS to
net Sharpe 1.348 / CAGR 110.7% / 326.6x, while both trained arms went NEGATIVE
(abs -0.304, rel -0.358) — and negative GROSS too (-0.044, -0.097), so it is not
a turnover story. Paired bootstrap Δ = -1.706, CI [-2.271,-1.089], P = 0.000.

Two candidate causes, and this run separates them with two arms:

  H_A  THE GROWTH LOSS DEGENERATES AT DAILY FREQUENCY.
       E[log(1+R)] ~ E[R] - Var(R)/2. Weekly: universe mean +1.52% vs sd 11.5%,
       so the mean term dominates. Daily: +0.222% vs 4.26% — for a 5-name book
       the -Var/2 term becomes the SAME ORDER as the mean, so the objective stops
       meaning "grow" and becomes almost purely "minimise variance", which hunts
       the lowest-vol names. Both failing arms used this loss.
       TEST -> arm "rank1": daily grid, 1-day label, PURE LambdaRank, no growth
       term at all. If this recovers, H_A is the cause.

  H_B  THE 1-DAY LABEL IS THE WRONG HORIZON for 14/28/63-day features.
       Evidence against: MWG uses the same three features and scores gross Sharpe
       1.542 at 1 day, so 1-day signal demonstrably exists.
       TEST -> arm "growth5": daily grid, growth loss, but the label is the
       5-DAY forward return (mean ~1.1% vs sd ~9.5%, restoring the weekly ratio).
       Labels overlap 4 days, which the existing 5-day embargo already covers.
       If this recovers, H_B is the cause.

In both arms the BOOK is unchanged and identical to part 1: rebalance daily, hold
top-5 equal weight for 1 day, earn the 1-day return, 10bps/side. Only the training
target changes — never what is traded or measured.

Original part-1 header follows.

CLAUDE CODE — daily rebalance: does 7x the data beat 7x the cost?

Everything so far ran on a weekly W-THU grid: 614 dates, ~390 OOS. The binding
constraint on every model has been the ~600 listwise training examples. Moving to
a daily grid multiplies that by ~7 at zero data-collection cost. The price is
turnover: a 5-name book re-picked every day.

Protocol, otherwise IDENTICAL to the weekly one:
    universe   top-50 by market cap PIT, stablecoins/pegs removed
    features   ret14, ret28, std63 on daily closes -> 12 gaussian-membership channels
    label      1-DAY forward return (non-overlapping at daily frequency)
    book       top-5 equal weight, held 1 day
    cost       10bps/side on realised turnover

Arms: CSRT-abs, CSRT-rel (v5 winner) and the MWG hand rule, all on the daily grid,
plus a cost sensitivity at 0/5/10/20 bps because turnover is the whole question here.

Training economics: ~7x the dates per fold, so BATCH 32 -> 128, bags 2 -> 1,
epochs 70 -> 50. Net effect is roughly weekly wall-clock per fold.

BACKTEST ONLY. CPU only.
Usage: modal run --detach claude_code_daily5.py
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

PANEL = "/data/quant/btcb/full/panel.parquet"
OUT_DIR = "/data/quant/claude_code"

# ---- protocol (mirrors claude_code_baseline.py) --------------------------
LAG_S, LAG_L, STD_WIN = 14, 28, 63
MCAP_TOP, WINDOW, NAN_FRAC, NAN_RECENT = 50, 200, 0.10, 4
PEG_STD_FLOOR = 0.002
STABLES = ["USDT", "USDC", "USDE", "USDS", "DAI", "BUSD", "TUSD", "FDUSD", "USDD",
           "PYUSD", "USDP", "GUSD", "LUSD", "FRAX", "SUSD", "USDX", "EURT", "EURS",
           "STETH", "WBTC", "WETH", "WEETH", "WSTETH", "CBBTC", "RETH", "SOLVBTC",
           "BSC-USD", "USDT0", "USD1", "RLUSD", "BUIDL", "USDF", "USDG", "XAUT", "PAXG"]

TOP_K, COST_BPS, ANN = 5, 10.0, 365
BURN_DAYS, RETRAIN_EVERY, EMBARGO, INNER_HOLDOUT = 1095, 182, 5, 200

D_MODEL, N_HEADS, N_BLOCKS, D_FF, DROPOUT = 16, 2, 2, 32, 0.20
EPOCHS, LR, WD, GRAD_CLIP, BATCH = 50, 1e-3, 1e-4, 1.0, 128
SEEDS, N_BAG, SWA_LAST, PATIENCE = (42, 43, 44, 45, 46), 1, 10, 12
SWA_AFTER_BEST = 8   # epochs after the holdout peak to average over
SOFT_TAU, RANK_AUX = 0.35, 0.2
H_MAX = 3          # longest training label horizon
PILOT_START, PILOT_END = "2016-01-01", "2023-01-01"   # fast pilot window
ARMS = (("h1", "rank", 1), ("h3", "rank", 3))   # same model, 1d vs 3d label


@app.function(volumes={"/data/quant": quant_vol}, cpu=16.0, memory=65536, timeout=28800)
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
    out = Path(OUT_DIR); out.mkdir(parents=True, exist_ok=True)

    # ---------------- panel -> daily grid --------------------------------
    print("[HB] reading panel", flush=True)
    panel = pd.read_parquet(PANEL)

    def pick(*names):
        for n in names:
            if n in panel.columns:
                return n
        raise KeyError(names)

    c_id, c_date = pick("id", "cryptocurrency_id"), pick("date", "timestamp")
    c_close, c_mcap, c_sym = pick("close"), pick("mcap", "marketCap"), pick("symbol", "currency_symbol")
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

    ret_s = close.pct_change(LAG_S).to_numpy(np.float64)
    ret_l = close.pct_change(LAG_L).to_numpy(np.float64)
    std63 = close.pct_change(1).rolling(STD_WIN).std().to_numpy(np.float64)
    isna = close.isna()
    nan_win = isna.rolling(WINDOW).sum().to_numpy(np.float64)
    nan_10 = isna.rolling(10).sum().to_numpy(np.float64)

    srt = np.sort(mk, axis=1); cnt = (~np.isnan(mk)).sum(axis=1)
    thr = np.full(T, np.nan); ok = cnt >= MCAP_TOP
    thr[ok] = srt[np.arange(T)[ok], cnt[ok] - MCAP_TOP]
    tradable = ((nan_win < WINDOW * NAN_FRAC) & (nan_10 < NAN_RECENT) & (mk > thr[:, None])
                & ~np.isin(symbols, STABLES)[None, :] & ~(std63 < PEG_STD_FLOOR)
                & ~np.isnan(ret_s) & ~np.isnan(ret_l) & ~np.isnan(std63))

    start = max(WINDOW, STD_WIN, LAG_L) + 1
    grid = np.arange(start, T - H_MAX - 1)             # room for the longest label
    grid = grid[tradable[grid].sum(1) >= 10]
    _gd = close.index[grid]
    grid = grid[(_gd >= pd.Timestamp(PILOT_START, tz="UTC"))
                & (_gd < pd.Timestamp(PILOT_END, tz="UTC"))]
    D = len(grid)
    NMAX = int(tradable[grid].sum(1).max())
    N_IN = 12
    dates = close.index[grid]
    print(f"[HB] daily grid: {D} dates {dates[0].date()} -> {dates[-1].date()} | Nmax={NMAX}",
          flush=True)

    X = np.zeros((D, NMAX, N_IN), np.float32); VALID = np.zeros((D, NMAX), bool)
    HS = sorted({h for _, _, h in ARMS} | {1})
    FWD = {h: np.zeros((D, NMAX), np.float32) for h in HS}      # training labels
    REL = {h: np.zeros((D, NMAX), np.int64) for h in HS}
    RU = {h: np.zeros(D, np.float32) for h in HS}
    SYM = np.full((D, NMAX), "", dtype=object); MWG = np.full((D, NMAX), np.nan)

    for j, t in enumerate(grid):
        idx = np.flatnonzero(tradable[t]); n = len(idx)
        cols = []
        for arr in (ret_s[t, idx], ret_l[t, idx], std63[t, idx]):
            sd = arr.std()
            z = np.clip((arr - arr.mean()) / sd, -5, 5) if sd > 0 else np.zeros_like(arr)
            hi = nmr.cdf(z)
            cols += [z, hi, 1.0 - hi, 1.0 - np.abs(2.0 * hi - 1.0)]
        X[j, :n] = np.stack(cols, 1).astype(np.float32)
        VALID[j, :n] = True
        for h in HS:
            r = np.nan_to_num(px[t + h, idx] / px[t, idx] - 1.0, nan=0.0)
            FWD[h][j, :n] = r.astype(np.float32); RU[h][j] = float(r.mean())
            rk = pd.Series(r).rank(pct=True).to_numpy()
            REL[h][j, :n] = np.clip(np.floor(rk * 5.0), 0, 4).astype(np.int64)
        SYM[j, :n] = symbols[idx]
        g = lambda v: nmr.cdf((v - v.mean()) / v.std()) if v.std() > 0 else np.full_like(v, .5)
        MWG[j, :n] = g(ret_s[t, idx]) * g(ret_l[t, idx]) * g(-std63[t, idx])
        if j % 500 == 0:
            print(f"[HB] build {j}/{D}", flush=True)

    Xt, Vt = torch.from_numpy(X), torch.from_numpy(VALID)
    Rt = {h: torch.from_numpy(REL[h]) for h in HS}
    Ft = {h: torch.from_numpy(FWD[h]) for h in HS}
    Ut = {h: torch.from_numpy(RU[h]) for h in HS}
    Gt = {h: torch.from_numpy(((2.0 ** REL[h] - 1.0) * VALID).astype(np.float32)) for h in HS}
    FWD1 = FWD[1]                                  # what the book always earns
    NEG = -1e9
    for h in HS:
        print(f"[HB] label h={h}: universe mean {RU[h].mean():+.5f} sd {RU[h].std():.4f} "
              f"| mean/(sd^2/2) = {RU[h].mean() / (RU[h].std() ** 2 / 2):.2f}", flush=True)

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
            self.ln = nn.LayerNorm(D_MODEL); self.head = nn.Linear(D_MODEL, 1)

        def forward(self, x, valid):
            pad = ~valid
            h = self.inp(x)
            for b in self.blocks:
                h = b(h, pad)
            return self.head(self.ln(h)).squeeze(-1).masked_fill(pad, NEG)

    print(f"[HB] params={sum(p.numel() for p in CSRT().parameters()):,}", flush=True)

    def lambda_loss(scores, gain, rel, valid, k=TOP_K):
        B, Nn = scores.shape
        vf = valid.float(); gain = gain * vf
        ideal = torch.sort(gain, 1, descending=True).values
        dall = 1.0 / torch.log2(torch.arange(2, Nn + 2, dtype=torch.float32))
        idcg = (ideal[:, :k] * dall[:k]).sum(1).clamp_min(1e-9)
        rank = torch.argsort(torch.argsort(-scores, 1), 1).float()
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
        vf = valid.float(); n = vf.sum(1, keepdim=True).clamp_min(1.0)
        mu = (scores * vf).sum(1, keepdim=True) / n
        var = (((scores - mu) * vf) ** 2).sum(1, keepdim=True) / n
        sn = ((scores - mu) / var.sqrt().clamp_min(1e-6)).masked_fill(~valid, -1e4)
        kth = torch.topk(sn, k, 1).values[:, -1:].detach()
        w = torch.sigmoid((sn - kth) / tau) * vf
        return w / w.sum(1, keepdim=True).clamp_min(1e-6)

    def arm_loss(s, fwd, valid, ru, gain, rel, kind):
        if kind == "rank":
            return lambda_loss(s, gain, rel, valid)          # PURE LambdaRank
        w = soft_topk_w(s, valid)
        rp = (w * fwd * valid.float()).sum(1)
        return (-torch.log1p(rp.clamp(-0.95, 10.0)).mean()
                + RANK_AUX * lambda_loss(s, gain, rel, valid))

    @torch.no_grad()
    def score_idx(m, idx):
        m.eval()
        return (np.concatenate([m(Xt[idx[i:i + 256]], Vt[idx[i:i + 256]]).numpy()
                                for i in range(0, len(idx), 256)])
                if len(idx) else np.zeros((0, NMAX), np.float32))

    def holdout_logwealth(sc, idx):
        v = []
        for j, d in enumerate(idx):
            s = np.where(VALID[d], sc[j], -1e9)
            v.append(np.log1p(max(float(np.mean(FWD1[d][np.argsort(-s)[:TOP_K]])), -0.95)))
        return float(np.mean(v))

    def train_one(tr, ho, seed, kind, h):
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        m = CSRT()
        opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR / 20)
        best, best_ep, bad, swa, swa_n = -1e9, 0, 0, None, 0
        best_sd = {k: t.detach().clone() for k, t in m.state_dict().items()}
        for ep in range(EPOCHS):
            m.train(); perm = rng.permutation(tr)
            for i in range(0, len(perm), BATCH):
                c = perm[i:i + BATCH]
                opt.zero_grad()
                loss = arm_loss(m(Xt[c], Vt[c]), Ft[h][c], Vt[c], Ut[h][c],
                                Gt[h][c], Rt[h][c], kind)
                if torch.isfinite(loss) and loss.requires_grad:
                    loss.backward()
                    nn.utils.clip_grad_norm_(m.parameters(), GRAD_CLIP)
                    opt.step()
            sch.step()
            v = holdout_logwealth(score_idx(m, ho), ho)
            if v > best:
                # snapshot the BEST weights; the previous version tracked
                # best_epoch but never used it, always returning the SWA of the
                # last SWA_LAST epochs even when the peak was 30 epochs earlier
                best, best_ep, bad = v, ep, 0
                best_sd = {k: t.detach().clone() for k, t in m.state_dict().items()}
                swa = {k: t.detach().clone() for k, t in m.state_dict().items()}
                swa_n = 1
            else:
                bad += 1
                if swa_n and bad <= SWA_AFTER_BEST:
                    # average only over the plateau immediately AFTER the peak
                    for k, t in m.state_dict().items():
                        swa[k] = swa[k] + t.detach()
                    swa_n += 1
                if bad >= PATIENCE:
                    break
        # return whichever of {best checkpoint, post-peak SWA} the holdout prefers
        cand = [("best", best_sd, best)]
        if swa_n > 1:
            avg = {k: (t / swa_n if t.is_floating_point() else t) for k, t in swa.items()}
            m.load_state_dict(avg)
            cand.append(("swa", avg, holdout_logwealth(score_idx(m, ho), ho)))
        pick = max(cand, key=lambda c: c[2])
        m.load_state_dict(pick[1])
        return m, pick[2], best_ep

    folds, t = [], BURN_DAYS
    while t + EMBARGO < D:
        te = min(t + RETRAIN_EVERY, D)
        folds.append((t, t + EMBARGO, te)); t = te
    print(f"[HB] {len(folds)} folds | OOS days {D - BURN_DAYS - EMBARGO}", flush=True)

    def walk_forward(tag, kind, h):
        scores, diag = {}, []
        for fi, (a1, b0, b1) in enumerate(folds):
            t0 = _t.time()
            tr_all = np.arange(0, a1)
            ho, tr = tr_all[-INNER_HOLDOUT:], tr_all[:-INNER_HOLDOUT - EMBARGO]
            te = np.arange(b0, b1)
            if len(tr) < 300 or len(te) == 0:
                continue
            bests, eps, ranks = [], [], []
            for s in SEEDS:
                for bag in range(N_BAG):
                    m, bv, be = train_one(tr, ho, s * 100 + bag, kind, h)
                    bests.append(bv); eps.append(be)
                    sc = score_idx(m, te)
                    r = np.full_like(sc, np.nan, dtype=np.float64)
                    for j, d in enumerate(te):
                        v = VALID[d]
                        r[j, v] = pd.Series(sc[j, v]).rank(pct=True).to_numpy()
                    ranks.append(r)
            avg = np.nanmean(np.stack(ranks), 0)
            for j, d in enumerate(te):
                scores[d] = avg[j]
            diag.append({"fold": fi, "hold_logw": float(np.mean(bests)),
                         "seed_sd": float(np.std(bests, ddof=1)),
                         "mean_best_epoch": float(np.mean(eps))})
            print(f"[HB] {tag} fold {fi:2d} tr={len(tr)} te={len(te)} "
                  f"holdLogW={np.mean(bests):+.5f} sd={np.std(bests, ddof=1):.5f} "
                  f"ep={np.mean(eps):.1f} {_t.time() - t0:.0f}s", flush=True)
        return scores, diag

    S, DG = {}, {}
    for tag, kind, h in ARMS:
        print(f"[HB] === ARM {tag}: loss={kind} label_h={h}d ===", flush=True)
        S[tag], DG[tag] = walk_forward(tag, kind, h)
        # checkpoint immediately: two previous runs lost a completed arm to a
        # dropped client because scores were only written at the very end
        ck = sorted(S[tag])
        rows = []
        for d in ck:
            v = VALID[d]
            rows.append(pd.DataFrame({"date": dates[d], "symbol": SYM[d][v],
                                      "score": S[tag][d][v], "mwg": MWG[d][v],
                                      "fwd1": FWD1[d][v]}))
        pd.concat(rows, ignore_index=True).to_parquet(out / f"daily5_{tag}_scores.parquet",
                                                      index=False)
        (out / f"daily5_{tag}_diag.json").write_text(json.dumps(DG[tag], indent=2))
        quant_vol.commit()
        print(f"[HB] CHECKPOINTED arm {tag} -> daily5_{tag}_scores.parquet", flush=True)

    oos = sorted(S[ARMS[0][0]])
    yrs = (dates[oos[-1]] - dates[oos[0]]).days / 365
    py = len(oos) / yrs

    def book(get, bps=COST_BPS):
        gr, to = [], []
        prev = set()
        for d in oos:
            v = VALID[d]
            s = np.where(v, np.nan_to_num(get(d), nan=-1e9), -1e9)
            top = np.argsort(-s)[:TOP_K]
            gr.append(float(np.mean(FWD1[d][top])))
            syms = set(SYM[d][top]); to.append(len(syms ^ prev) / max(len(syms), 1)); prev = syms
        gr = np.asarray(gr); to = np.asarray(to)
        net = gr - to * bps / 1e4
        eq = np.cumprod(1 + net)
        vol = net.std(ddof=1) * np.sqrt(py)
        dd = 1 - eq / np.maximum.accumulate(eq)
        return {"net_sharpe": float(net.mean() * py / vol) if vol > 0 else float("nan"),
                "gross_sharpe": float(gr.mean() * py / (gr.std(ddof=1) * np.sqrt(py))),
                "net_cagr": float(eq[-1] ** (1 / yrs) - 1), "max_dd": float(dd.max()),
                "turnover": float(to.mean()), "mult": float(eq[-1]), "_eq": eq, "_net": net}

    GET = {"CSRT h=3d": lambda d: S["h3"][d], "CSRT h=1d": lambda d: S["h1"][d],
           "MWG daily": lambda d: MWG[d]}
    RES = {k: book(g) for k, g in GET.items()}
    for k, v in RES.items():
        print(f"[HB] {k:<16} netSh {v['net_sharpe']:.3f} grossSh {v['gross_sharpe']:.3f} "
              f"CAGR {v['net_cagr']:.1%} DD {v['max_dd']:.1%} turn {v['turnover']:.3f}/day "
              f"{v['mult']:.1f}x", flush=True)

    cost_sens = {k: {f"{b:.0f}bps": book(g, b)["net_sharpe"] for b in (0, 5, 10, 20)}
                 for k, g in GET.items()}
    print("[HB] cost sensitivity (net Sharpe):", flush=True)
    for k, v in cost_sens.items():
        print(f"[HB]   {k:<16} " + "  ".join(f"{a}={c:.3f}" for a, c in v.items()), flush=True)

    rng = np.random.default_rng(0)
    n, B, L = len(oos), 5000, 40
    idxs = []
    for _ in range(B):
        o = []
        while len(o) < n:
            st = rng.integers(0, n); ln = rng.geometric(1 / L)
            o.extend(((st + np.arange(ln)) % n).tolist())
        idxs.append(np.array(o[:n]))
    sh = lambda x: x.mean() * py / (x.std(ddof=1) * np.sqrt(py))
    boot = {}
    for a in ("CSRT h=3d", "CSRT h=1d"):
        ra, rb = RES[a]["_net"], RES["MWG daily"]["_net"]
        dd_ = np.array([sh(ra[i]) - sh(rb[i]) for i in idxs])
        lo, hi = np.percentile(dd_, [2.5, 97.5])
        boot[f"{a} - MWG daily"] = {"obs": float(sh(ra) - sh(rb)), "ci_lo": float(lo),
                                    "ci_hi": float(hi), "p_gt0": float((dd_ > 0).mean())}
        print(f"[HB] {a} - MWG: Δ={sh(ra) - sh(rb):+.3f} CI[{lo:+.3f},{hi:+.3f}] "
              f"P={float((dd_ > 0).mean()):.3f}", flush=True)

    dt = pd.DatetimeIndex([dates[d] for d in oos])
    eras = {"2019-20": ("2018-01-01", "2021-01-01"), "2021-22": ("2021-01-01", "2023-01-01"),
            "2023-24": ("2023-01-01", "2025-01-01"), "2025-26": ("2025-01-01", "2027-01-01")}
    era_tab = {}
    for e, (s0, s1) in eras.items():
        msk = (dt >= pd.Timestamp(s0, tz="UTC")) & (dt < pd.Timestamp(s1, tz="UTC"))
        if msk.sum() < 60:
            continue
        era_tab[e] = {"n": int(msk.sum())}
        for k, v in RES.items():
            r = v["_net"][msk]
            era_tab[e][k] = float(r.mean() * 365 / (r.std(ddof=1) * np.sqrt(365)))
        print(f"[HB] era {e}: " + " ".join(f"{k.split()[0]}={era_tab[e][k]:+.2f}" for k in RES),
              flush=True)

    payload = {"grid": "daily", "arms": [list(a) for a in ARMS], "oos_days": len(oos), "n_folds": len(folds),
               "start": str(dates[oos[0]].date()), "end": str(dates[oos[-1]].date()),
               "results": {k: {a: b for a, b in v.items() if not a.startswith("_")}
                           for k, v in RES.items()},
               "cost_sensitivity": cost_sens, "bootstrap": boot, "eras": era_tab,
               "stability": {m: {"seed_sd": float(np.mean([x["seed_sd"] for x in DG[m]])),
                                 "best_epoch": float(np.mean([x["mean_best_epoch"] for x in DG[m]]))}
                             for m in S}}

    fig, ax = plt.subplots(figsize=(13, 7))
    dd2 = [dates[d] for d in oos]
    for (nm, r), c in zip(RES.items(), ["#0891b2", "#059669", "#111827"]):
        ax.plot(dd2, r["_eq"], lw=1.5, color=c,
                label=f"{nm} — net Sharpe {r['net_sharpe']:.2f} | {r['mult']:.0f}x | "
                      f"turn {r['turnover']:.2f}/d")
    ax.set_yscale("log"); ax.set_ylabel("Equity OOS, net 10bps (log)")
    ax.set_title(f"DAILY rebalance — why did the model die? PILOT — daily rebalance, 3-day label vs 1-day label\n"
                 f"{payload['start']} → {payload['end']} | {len(oos)} days OOS", fontsize=12)
    ax.legend(loc="upper left", fontsize=9); ax.grid(alpha=.25, which="both")
    fig.tight_layout()
    png = out / "csrt_daily5.png"; fig.savefig(png, dpi=140); plt.close(fig)
    (out / "csrt_daily5_result.json").write_text(json.dumps(payload, indent=2))
    quant_vol.commit()
    return {"payload": payload, "png": png.read_bytes()}


@app.local_entrypoint()
def main():
    r = run.remote()
    p = r["payload"]
    repo = Path(__file__).resolve().parent
    (repo / "charts" / "claude_code_daily5.png").write_bytes(r["png"])
    (repo / "reports" / "claude_code_daily5.json").write_text(json.dumps(p, indent=2))
    print(f"\n{'=' * 94}")
    print(f"DAILY REBALANCE — {p['start']} -> {p['end']} | {p['oos_days']} days OOS | "
          f"{p['n_folds']} folds")
    print(f"{'=' * 94}")
    print(f"{'':<18}{'netSh':>8}{'grossSh':>9}{'CAGR':>10}{'MaxDD':>9}{'turn/d':>9}{'mult':>10}")
    for k, v in p["results"].items():
        print(f"{k:<18}{v['net_sharpe']:>8.3f}{v['gross_sharpe']:>9.3f}{v['net_cagr']:>10.1%}"
              f"{v['max_dd']:>9.1%}{v['turnover']:>9.3f}{v['mult']:>9.1f}x")
    print("-" * 94)
    print("COST SENSITIVITY (net Sharpe):")
    for k, v in p["cost_sensitivity"].items():
        print(f"  {k:<18}" + "  ".join(f"{a}={c:>6.3f}" for a, c in v.items()))
    print("-" * 94)
    for k, b in p["bootstrap"].items():
        print(f"  {k:<34} Δ={b['obs']:+.3f} CI[{b['ci_lo']:+.3f},{b['ci_hi']:+.3f}] "
              f"P(Δ>0)={b['p_gt0']:.3f}")
    print("-" * 94)
    ks = list(p["results"])
    print(f"  {'era':<9}{'n':>6}" + "".join(f"{k.split()[0]:>16}" for k in ks))
    for e, row in p["eras"].items():
        print(f"  {e:<9}{row['n']:>6}" + "".join(f"{row[k]:>16.2f}" for k in ks))
    print(f"{'=' * 94}")
