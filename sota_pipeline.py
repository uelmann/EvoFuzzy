"""
SOTA cross-asset portfolio architecture — ABLATABLE LADDER, not a monolith.

ISOLATED RUN. App `claude-code-sota`, outputs under /data/quant/sota/. Reads
/data/quant/btcb/full/panel.parquet read-only. Touches nothing owned by `claude-code`.

--------------------------------------------------------------------------------
PROTOCOL (frozen, identical for every rung so the ladder is PAIRED)
--------------------------------------------------------------------------------
  universe   point-in-time top-50 by mcap, stables/pegs removed by symbol list plus a
             std63 < 0.002 peg guard  -> ~40-46 assets/day
  features   ret14, ret28, std63.  Nothing else.
  selection  top-5, equal weight, hold 1 day, 10 bps/side
  grid       DAILY (step 1). Label horizon 3 days, book earns the 1-day return.
             The two live in SEPARATE arrays (FWD_L vs FWD_B) — a previous session
             silently compounded 3-day returns daily and produced 11,000,000x.
  folds      purged walk-forward, burn 1456, retrain 182, embargo 5, holdout 260.
             Embargo 5 > label horizon 3, so no label bleeds into test.
  seeds      6 shared seeds, shared folds, across ALL rungs -> paired deltas.
             Ensemble size is the one lever measured to help (+0.098 for 3->10) and
             it is a LEVEL effect, identical across rungs, so it does not bias any
             delta; it only reduces the seed noise contaminating each arm.
  stats      paired stationary block bootstrap, 10k resamples, mean block 40 days.

REFERENCE, measured by a previous session on this exact grid (noattn_result.json):
  plain MLP, 3 seeds, LABEL_H=3, daily book : net Sharpe 1.1696, 2708 OOS days
  MWG hand rule on the same grid            : net Sharpe 1.4985
Rung A must land near 1.17 or the harness is broken.

--------------------------------------------------------------------------------
THE LADDER, and the PRE-REGISTERED success metric for each rung
--------------------------------------------------------------------------------
The binding constraint is effective sample size, not data volume: 4298 daily dates,
but a listwise loss consumes one DATE per example and day-over-day feature autocorr
is 0.743 / 0.802 / 0.992, i.e. ~630 effectively independent examples. The paired
block-bootstrap SE on net Sharpe is ~0.16. THEREFORE:

    PRIMARY METRIC, EVERY RUNG: paired delta in net Sharpe against the rung below,
    with a 95% block-bootstrap CI. A rung is DECLARED TO PAY only if the paired
    delta is >= +0.32 (2 SE) AND the CI excludes 0. Anything smaller is NOT
    RESOLVABLE on this dataset and must be reported as such, not as a win.

  A0_randbatch  rung A but with plain random-date batching instead of contiguous
                chunks. Control for the batching change that rung C's turnover term
                forces on the whole ladder. Pre-registered: |A - A0| < 0.32 expected.

  A_base        MLP, 6 channels {z, Phi(z)} x 3 feats, 2 residual FFN blocks, d=16,
                LambdaRank. The incumbent. Pre-registered target: 1.10-1.25.

  B_revfuz      + RevIN (learnable gamma,beta over a robust cross-sectional
                standardisation of log1p-squashed raw features) and trainable p-norm
                fuzzy memberships exp(-|(x-mu_f)/sigma_f|^p), mu_f/sigma_f/p all
                learned, 3 memberships x 3 features.
                PRE-REGISTERED SECONDARY, reported whatever the Sharpe does: the
                LEARNED p PER FEATURE. p~2 Gaussian, p~1 Laplacian, p>>2 box.
                Prior: channel additions measured +0.009 (P=0.530) and -0.293 and
                -0.325 in this repo. Expect ~0 or negative.

  C_loss        + L = L_LambdaRank + l1*L_Downside + l2*L_Turnover, with
                Downside = mean(min(0, R_port - R_EW)^2) and Turnover =
                mean sum|w_t - w_{t-1}| over CONSECUTIVE dates (this is why the whole
                ladder batches contiguous chunks). w from a differentiable soft top-k.
                l1,l2 are NOT hand-picked: they are auto-calibrated on the first 5
                batches of each fold so the two terms contribute a pre-registered
                0.30 and 0.10 of the LambdaRank magnitude. Calibrated values logged.
                PRE-REGISTERED SECONDARY: realised book turnover must FALL.

  D1_graph      C + graph/hypergraph ONLY (no adversary).      side-arm, diagnostic
  D2_adv        C + GRL adversary ONLY (no graph).            side-arm, diagnostic
                The PI's rung D bundles three mechanisms. A bundled rung that moves
                cannot be attributed and a bundled rung that does not move cannot be
                exonerated, so D is also run decomposed. D1/D2 are reported next to D
                but are NOT part of the main nested chain.

  D_graph       + dynamic cross-asset graph, adjacency = softmax(t * rolling 63d
                Spearman rank correlation of daily returns), t learnable; plus a
                4-hyperedge soft-assignment hypergraph channel; plus a Gradient
                Reversal Layer adversary predicting the date's volatility-regime
                tercile from the pooled representation.
                PRE-REGISTERED SECONDARY, and the one that matters: EDGE-WEIGHT
                ENTROPY against the log(N) ceiling, and the converged value of the
                LayerScale alpha on each graph branch (init 1e-2). Three separate
                measurements already showed attention over these same assets sits at
                95.7-99.5% of its entropy ceiling and that a free LayerScale
                converges to 0.008. If the graph entropy is > 95% of ceiling and
                alpha stays ~1e-2, the graph is doing nothing and must be reported
                as doing nothing regardless of the Sharpe.

  E_koop        + Koopman continuous-time propagation. dz/dt = K z, z(t+tau) =
                expm(K*tau) z(t). K = (M - M^T) - diag(softplus(d)) rescaled so
                ||K||_F <= RHO_MAX = 0.25, which bounds the spectral radius.
                In the LADDER tau is fixed at the label horizon, so this rung only
                measures "does a spectrally-constrained linear map before the head
                help". The real claim — one model, any horizon — is tested in the
                SEPARATE run_koopman experiment below. Both are reported.
                PRE-REGISTERED SECONDARY: eigenvalue spectrum of K, ||K||_F.

  F_vqmoe       + PRISM-VQ mixture of experts. 32-code learned codebook, straight-
                through vector quantisation of the latent as an information
                bottleneck, gate computed FROM THE QUANTISED CODE, 3 experts scoring
                from the unquantised latent.
                PRE-REGISTERED SECONDARY: codebook perplexity (a collapsed codebook
                means the bottleneck is a no-op) and gate entropy vs log(3). If gate
                entropy > 95% of log(3) the mixture is a single averaged expert.

Rungs are FULLY NESTED. If a rung fails its bar the report says so and the cheaper
configuration is what gets carried into the verdict.

--------------------------------------------------------------------------------
ENVIRONMENT PAIRING (pre-registered, added after the first E/F attempt)
--------------------------------------------------------------------------------
The seeds and the folds are shared, but they only buy pairing if the two arms were
also trained by the SAME numerics. torch 2.4.1 (Modal) and 2.12.1 (local) differ in
weight init and kernel reduction order, and so does the thread count, so an arm
trained under one and an arm trained under the other are UNPAIRED: their difference
carries the ~0.45 unpaired SE, not the ~0.16 paired one. On this exact architecture a
60-day shift of the grid once moved net Sharpe by 0.32, which sits inside one unpaired
SE, so an unpaired delta of that size means nothing.

RULE: no delta is reported unless BOTH of its arms were trained in one environment.
An arm already committed to the volume from another environment may be quoted as an
independent replication of a LEVEL, never used as one side of a DELTA. Concretely,
D_graph is retrained as a replica alongside E_koop and F_vqmoe rather than reusing the
Modal parquet, and B_revfuz / C_loss are retrained alongside the C1/C2/p probes.

--------------------------------------------------------------------------------
run_koopman: THE MULTI-HORIZON TEST (the component that serves the PI's real goal)
--------------------------------------------------------------------------------
  koop_multi   ONE model, trained with tau resampled from {1,3,7} every batch and
               the label being the tau-day forward return. Evaluated at tau=1,3,7
               with NO retraining.
  koop_tau3    ONE model, trained ONLY at tau=3. Evaluated at tau=1,3,7. Pure
               extrapolation of the operator.
  dedicated_t  a plain MLP trained specifically at label horizon t, for t in 1,3,7.
               This is the thing the Koopman model has to match.
  PRE-REGISTERED: at each tau, paired delta koop_multi - dedicated_tau. The claim
  "one model serves every horizon" is SUPPORTED if every delta is > -0.32, i.e. the
  shared model is not resolvably worse than the three specialists it replaces.
  Each tau books on its OWN grid (rebalance every tau days, earn tau-day returns)
  and is compared against MWG computed on that same grid.

--------------------------------------------------------------------------------
VALIDATION
--------------------------------------------------------------------------------
  purged walk-forward for the OOS series (never a plain K-fold);
  PBO by combinatorially-symmetric CV (Bailey/Lopez de Prado) over the ladder arms,
    S=14 blocks, all C(14,7)=3432 splits;
  DSR (Bailey/Lopez de Prado) on the best arm, reported for N=6 trials (this ladder)
    and N=24 (conservative, acknowledging ~18 prior experiments on this task);
  reference bounds on the same grid: perfect-foresight ORACLE and a RANDOM selector.
    An earlier session caught a one-period lag bug because the oracle scored 2.1%.
    If the oracle here is not absurd, everything below it is void.

BACKTEST ONLY. CPU ONLY.
"""

from __future__ import annotations
import json
import math
import os
from pathlib import Path

import modal
import torch
import torch.nn as nn
import torch.nn.functional as F

APP_NAME, VOL_Q = "claude-code-sota", "quant-baseline"
quant_vol = modal.Volume.from_name(VOL_Q, create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("numpy", "pandas==2.2.2", "pyarrow", "scipy", "matplotlib", "torch==2.4.1")
         .env({"PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "8"}))
app = modal.App(APP_NAME, image=image)

# Read-only. SOTA_PANEL lets the identical code run against a local copy of the panel
# when Modal compute is unavailable; the Modal path is unchanged.
PANEL = os.environ.get("SOTA_PANEL", "/data/quant/btcb/full/panel.parquet")
OUT_DIR = "/data/quant/sota"                      # ISOLATED. never /data/quant/claude_code
LAG_S, LAG_L, STD_WIN = 14, 28, 63
MCAP_TOP, WINDOW, NAN_FRAC, NAN_RECENT, PEG = 50, 200, 0.10, 4, 0.002
STABLES = ["USDT","USDC","USDE","USDS","DAI","BUSD","TUSD","FDUSD","USDD","PYUSD","USDP",
           "GUSD","LUSD","FRAX","SUSD","USDX","EURT","EURS","STETH","WBTC","WETH","WEETH",
           "WSTETH","CBBTC","RETH","SOLVBTC","BSC-USD","USDT0","USD1","RLUSD","BUIDL",
           "USDF","USDG","XAUT","PAXG"]

# Intra-process torch threads. 8 on Modal (cpu=8.0). The local driver lowers it so
# several arms can train side by side on one box. Thread count can change the order of
# CPU reductions and therefore the last bits of every matmul, so it is a component of
# the ENVIRONMENT: every arm entering a paired delta must be trained at the same value.
THREADS = int(os.environ.get("SOTA_THREADS", "8"))

TOP_K, COST_BPS = 5, 10.0
LABEL_H, BOOK_H = 3, 1
HMAX = 7                                          # longest horizon any arm ever needs
CORR_WIN = 63                                     # rolling Spearman window

BURN, RETRAIN, EMBARGO, HOLD = 1456, 182, 5, 260
D_MODEL, N_BLOCKS, D_FF, DROPOUT = 16, 2, 32, 0.20
NF, NMEMB, N_HYPER, N_REGIME = 3, 3, 4, 3
VQ_CODES, N_EXPERTS, RHO_MAX = 32, 3, 0.25
EPOCHS, LR, WD, CLIP, BATCH, CHUNK, PATIENCE = 50, 1e-3, 1e-4, 1.0, 128, 8, 12
SEEDS = (42, 43, 44, 45, 46, 47)
SOFT_TAU = 0.35
TGT_DOWN, TGT_TURN, TGT_VQ, ADV_W = 0.30, 0.10, 0.10, 0.50
NEG = -1e9

def _inv_softplus(y):
    return float(math.log(math.expm1(y)))


def _c(**kw):
    d = dict(revin=0, loss2=0, graph=0, adv=0, koop=0, vq=0, chunkb=1,
             down=1, turn=1, p_init=2.0)
    d.update(kw)
    # loss2 is the ladder-level switch; down/turn select WHICH term is active.
    if not d["loss2"]:
        d["down"] = d["turn"] = 0
    return d


# The PI's rung D bundles THREE mechanisms (graph, hypergraph, adversary). Bundled
# rungs are undiagnosable, so D is also run decomposed as D1 (graph only) and D2
# (adversary only). D1/D2 are diagnostic side-arms, not part of the main chain.
RUNGS = (
    ("A0_randbatch", _c(chunkb=0)),
    ("A_base",       _c()),
    ("B_revfuz",     _c(revin=1)),
    ("C_loss",       _c(revin=1, loss2=1)),
    ("D1_graph",     _c(revin=1, loss2=1, graph=1)),
    ("D2_adv",       _c(revin=1, loss2=1, adv=1)),
    ("D_graph",      _c(revin=1, loss2=1, graph=1, adv=1)),
    ("E_koop",       _c(revin=1, loss2=1, graph=1, adv=1, koop=1)),
    ("F_vqmoe",      _c(revin=1, loss2=1, graph=1, adv=1, koop=1, vq=1)),
)
# (arm, reference) pairs for the paired deltas. First 6 are the MAIN nested chain.
LADDER_CHAIN = (("A_base", "A0_randbatch"), ("B_revfuz", "A_base"),
                ("C_loss", "B_revfuz"), ("D_graph", "C_loss"),
                ("E_koop", "D_graph"), ("F_vqmoe", "E_koop"),
                # F bundles Koopman AND VQ-MoE relative to D. Both the one-step
                # delta (vs E) and the two-step delta (vs D) are reported.
                ("F_vqmoe", "D_graph"),
                ("D1_graph", "C_loss"), ("D2_adv", "C_loss"),
                ("D_graph", "D1_graph"),
                # probe-run pairs
                ("C1_down", "B_revfuz"), ("C2_turn", "B_revfuz"),
                ("C_loss", "B_revfuz"), ("C1_down", "C_loss"),
                ("C2_turn", "C_loss"), ("B_p1", "B_revfuz"), ("B_p4", "B_revfuz"))
# arms reloaded from the ladder run's committed parquets so the probe can be compared
# against them WITHOUT retraining, on identical folds, seeds, grid and dates.
REF_ARMS = ("B_revfuz", "C_loss")
SMOKE_ARMS = ("A_base", "D_graph", "F_vqmoe")
RUNGS_BY_NAME = {n: c for n, c in RUNGS}

# Follow-up probes, run after the ladder. Two questions the ladder raised but a
# BUNDLED rung cannot answer:
#   (i)  rung C fell -0.783 AND its realised turnover ROSE 0.497 -> 0.645, the exact
#        opposite of what the turnover term is for. C bundles two terms, so split it.
#   (ii) rung B's learned p came back [2.007, 1.994, 2.007] against an init of exactly
#        2.0. Either p=2 is a real optimum or p is UNIDENTIFIED and simply never moves.
#        Re-initialising at 1.0 and 4.0 separates those two: if p stays wherever it is
#        put, the "the net chooses the membership shape" claim is decoration.
#
# PRE-REGISTERED SUCCESS METRICS, fixed BEFORE any probe was trained.
#   C1_down / C2_turn  — decomposition of C's measured -0.783 against B.
#     PRIMARY: paired delta vs B_revfuz, 95% block-bootstrap CI. The two half-rungs
#       ATTRIBUTE the damage only if exactly one of (C1-B), (C2-B) is <= -0.32 with a CI
#       excluding 0. If both are, the two terms hurt independently; if neither is while
#       (C-B) is, the damage is an INTERACTION of the two terms and neither half owns it.
#       Additivity is checked explicitly: (C1-B) + (C2-B) vs (C-B).
#     SECONDARY, C2 only: realised book turnover. The turnover term is DECLARED TO WORK
#       only if C2's realised turnover falls below B's. C's rose 0.497 -> 0.645, so the
#       term is already suspected of being counterproductive; C2 is what decides it.
#     SECONDARY, C1 only: gross Sharpe. C's gross Sharpe fell -0.723, i.e. the damage is
#       in signal quality, not in cost. Whichever half carries the gross-Sharpe drop is
#       the half that corrupts the ranking.
#   B_p1 / B_p4 — identifiability of the trainable p-norm.
#     PRIMARY (a DIAGNOSTIC, not a Sharpe): converged mean p per feature against its
#       init. DECLARED UNIDENTIFIED if |p_final - p_init| < 0.25 for BOTH probes, i.e.
#       p simply stays where it is put and the trainable-membership family is decorative.
#       DECLARED IDENTIFIED only if BOTH probes move p by >= 0.5 TOWARDS 2.0, which is
#       the only pattern that makes p=2 a real optimum rather than an artefact of init.
#       Any other pattern is reported as INCONCLUSIVE, not spun either way.
#     SECONDARY: paired delta vs B_revfuz. Pre-registered expectation |delta| < 0.32,
#       i.e. NOT resolvable — a parameter that does not move cannot change the Sharpe.
#       A resolvable delta with an unmoved p would contradict the diagnostic and must be
#       reported as such.
PROBES = (
    ("C1_down",  _c(revin=1, loss2=1, down=1, turn=0)),
    ("C2_turn",  _c(revin=1, loss2=1, down=0, turn=1)),
    ("B_p1",     _c(revin=1, p_init=1.0)),
    ("B_p4",     _c(revin=1, p_init=4.0)),
)


# ============================================================================
# MODULES — defined at module level so they are unit-testable off Modal
# ============================================================================
class _GradRev(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class FFN(nn.Module):
    def __init__(s, dff=D_FF):
        super().__init__()
        s.ln = nn.LayerNorm(D_MODEL)
        s.f = nn.Sequential(nn.Linear(D_MODEL, dff), nn.GELU(),
                            nn.Dropout(DROPOUT), nn.Linear(dff, D_MODEL))
        s.do = nn.Dropout(DROPOUT)

    def forward(s, h):
        return h + s.do(s.f(s.ln(h)))


class RevInFuzzy(nn.Module):
    """RevIN affine on a robust cross-sectional standardisation, then p-norm memberships.

    NOTE, stated plainly: RevIN's *reversibility* is vacuous here. The head emits a
    ranking score, not a reconstruction, so there is nothing to de-normalise. What
    actually survives of RevIN is the learnable affine (gamma, beta) on top of the
    instance (= date) statistics. Reported as such, not dressed up.
    """

    def __init__(s, p_init=2.0):
        super().__init__()
        s.g = nn.Parameter(torch.ones(NF))
        s.b = nn.Parameter(torch.zeros(NF))
        s.c = nn.Parameter(torch.linspace(-1.2, 1.2, NMEMB).repeat(NF, 1).contiguous())
        s.s_raw = nn.Parameter(torch.full((NF, NMEMB), 0.3782))   # softplus+0.10 -> 1.00
        s.p_raw = nn.Parameter(torch.full((NF, NMEMB),
                                          _inv_softplus(max(p_init - 0.25, 1e-3))))

    def sigma(s):
        return F.softplus(s.s_raw) + 0.10

    def pnorm(s):
        return (F.softplus(s.p_raw) + 0.25).clamp(0.25, 8.0)

    def forward(s, u):
        xh = u * s.g + s.b                                        # (B,N,NF)
        d = (xh.unsqueeze(-1) - s.c) / s.sigma()                  # (B,N,NF,NMEMB)
        a = d.abs().clamp(1e-4, 8.0).pow(s.pnorm())
        mem = torch.exp(-a.clamp(max=30.0))
        return xh, mem.flatten(-2)


class GraphLayer(nn.Module):
    """Dynamic Spearman graph + soft hypergraph, each behind its own LayerScale."""

    def __init__(s):
        super().__init__()
        s.ln = nn.LayerNorm(D_MODEL)
        s.wn = nn.Linear(D_MODEL, D_MODEL, bias=False)
        s.we = nn.Linear(D_MODEL, N_HYPER, bias=False)
        s.wh = nn.Linear(D_MODEL, D_MODEL, bias=False)
        s.log_t = nn.Parameter(torch.tensor(0.0))                 # temperature, exp()
        s.a_node = nn.Parameter(torch.tensor(1e-2))
        s.a_hyp = nn.Parameter(torch.tensor(1e-2))
        s.ent = None
        s.ceil = None

    def forward(s, h, C, valid, collect=False):
        q = s.ln(h)
        B, N, _ = h.shape
        t = torch.exp(s.log_t).clamp(0.05, 40.0)
        m = valid.unsqueeze(1) & valid.unsqueeze(2)
        m = m & ~torch.eye(N, dtype=torch.bool, device=h.device).unsqueeze(0)
        A = torch.softmax((C * t).masked_fill(~m, -1e9), dim=-1)
        A = A * m.any(-1, keepdim=True).to(A.dtype)
        if collect:
            with torch.no_grad():
                p = A.clamp_min(1e-12)
                e = -(p * p.log()).sum(-1)
                s.ent = float(e[valid].mean())
                nv = valid.sum(1).clamp_min(2).to(A.dtype)
                s.ceil = float(torch.log(nv - 1).mean())
        h = h + s.a_node * s.wn(torch.bmm(A, q))
        P = torch.softmax(s.we(q), dim=-1) * valid.unsqueeze(-1).to(h.dtype)
        he = torch.einsum("bnk,bnd->bkd", P, q) / P.sum(1).clamp_min(1e-6).unsqueeze(-1)
        h = h + s.a_hyp * s.wh(torch.einsum("bnk,bkd->bnd", P, he))
        return h


class AdvHead(nn.Module):
    """Gradient reversal -> volatility-regime classifier. Adversarial invariance."""

    def __init__(s):
        super().__init__()
        s.f = nn.Sequential(nn.Linear(D_MODEL, D_MODEL), nn.GELU(),
                            nn.Linear(D_MODEL, N_REGIME))

    def forward(s, h, valid, lam):
        vm = valid.unsqueeze(-1).to(h.dtype)
        pooled = (h * vm).sum(1) / vm.sum(1).clamp_min(1.0)
        return s.f(_GradRev.apply(pooled, lam))


class Koopman(nn.Module):
    """dz/dt = K z with ||K||_F <= RHO_MAX, hence spectral radius <= RHO_MAX < 1."""

    def __init__(s):
        super().__init__()
        s.M = nn.Parameter(torch.randn(D_MODEL, D_MODEL) * 0.02)
        s.d = nn.Parameter(torch.full((D_MODEL,), -1.0))

    def K(s):
        A = s.M - s.M.t() - torch.diag(F.softplus(s.d))
        fn = A.norm()
        return A * (RHO_MAX / torch.clamp(fn, min=RHO_MAX))

    def forward(s, h, tau):
        return h @ torch.matrix_exp(s.K() * float(tau)).t()


class VQ(nn.Module):
    def __init__(s):
        super().__init__()
        s.cb = nn.Parameter(torch.randn(VQ_CODES, D_MODEL) * 0.5)
        s.perp = None
        s.used = None       # how many of the VQ_CODES codes are ever selected

    def forward(s, h, valid, collect=False):
        flat = h.reshape(-1, D_MODEL)
        d = ((flat * flat).sum(1, keepdim=True) - 2 * flat @ s.cb.t()
             + (s.cb * s.cb).sum(1))
        idx = d.argmin(1)
        q = s.cb[idx].view_as(h)
        vm = valid.unsqueeze(-1).to(h.dtype)
        den = vm.sum().clamp_min(1.0) * D_MODEL
        loss = ((((q - h.detach()) ** 2) * vm).sum()
                + 0.25 * (((h - q.detach()) ** 2) * vm).sum()) / den
        if collect:
            with torch.no_grad():
                sel = idx.view(h.shape[0], h.shape[1])[valid]
                cnt = torch.bincount(sel, minlength=VQ_CODES).to(h.dtype)
                p = (cnt / cnt.sum()).clamp_min(1e-12)
                s.perp = float(torch.exp(-(p * p.log()).sum()))
                # utilisation: a codebook where only a handful of codes are ever
                # picked is a collapsed bottleneck, i.e. the VQ is a no-op.
                s.used = float((cnt > 0).sum())
        return h + (q - h).detach(), loss


class MoE(nn.Module):
    def __init__(s):
        super().__init__()
        s.ln = nn.LayerNorm(D_MODEL)
        s.gate = nn.Linear(D_MODEL, N_EXPERTS)
        s.ex = nn.ModuleList([nn.Sequential(nn.Linear(D_MODEL, D_MODEL), nn.GELU(),
                                            nn.Linear(D_MODEL, 1))
                              for _ in range(N_EXPERTS)])
        s.gent = None
        s.gload = None

    def forward(s, h, zq, valid, collect=False):
        x = s.ln(h)
        g = torch.softmax(s.gate(zq), -1)
        o = torch.cat([e(x) for e in s.ex], -1)
        if collect:
            with torch.no_grad():
                gv = g[valid].clamp_min(1e-12)
                s.gent = float((-(gv * gv.log()).sum(-1)).mean())
                s.gload = [float(v) for v in gv.mean(0)]
        return (g * o).sum(-1)


class Net(nn.Module):
    def __init__(s, cfg):
        super().__init__()
        s.cfg = cfg
        s.rf = RevInFuzzy(cfg.get("p_init", 2.0)) if cfg["revin"] else None
        nin = 6 + (NF + NF * NMEMB if cfg["revin"] else 0)
        s.inp = nn.Linear(nin, D_MODEL)
        s.bl = nn.ModuleList([FFN() for _ in range(N_BLOCKS)])
        s.gl = GraphLayer() if cfg["graph"] else None
        s.adv = AdvHead() if cfg["adv"] else None
        s.ko = Koopman() if cfg["koop"] else None
        s.vq = VQ() if cfg["vq"] else None
        s.moe = MoE() if cfg["vq"] else None
        s.ln = nn.LayerNorm(D_MODEL)
        s.head = nn.Linear(D_MODEL, 1)

    def forward(s, x, C, valid, tau=1.0, lam_adv=0.0, collect=False):
        f = [x[..., :6]]
        if s.rf is not None:
            xh, mem = s.rf(x[..., 6:9])
            f += [xh, mem]
        h = s.inp(torch.cat(f, -1))
        h = s.bl[0](h)
        if s.gl is not None:
            h = s.gl(h, C, valid, collect)
        adv = s.adv(h, valid, lam_adv) if s.adv is not None else None
        h = s.bl[1](h)
        if s.ko is not None:
            h = s.ko(h, tau)
        vql = h.sum() * 0.0
        if s.vq is not None:
            zq, vql = s.vq(h, valid, collect)
            sc = s.moe(h, zq, valid, collect)
        else:
            sc = s.head(s.ln(h)).squeeze(-1)
        return sc.masked_fill(~valid, NEG), adv, vql


# ============================================================================
# LOSSES
# ============================================================================
def lambdarank(s, gain, rel, v, k=TOP_K):
    B, Nn = s.shape
    vf = v.to(s.dtype)
    gain = gain * vf
    ide = torch.sort(gain, 1, descending=True).values
    da = 1.0 / torch.log2(torch.arange(2, Nn + 2, dtype=s.dtype, device=s.device))
    idcg = (ide[:, :k] * da[:k]).sum(1).clamp_min(1e-9)
    rk = torch.argsort(torch.argsort(-s, 1), 1).to(s.dtype)
    di = torch.where(rk < k, 1.0 / torch.log2(rk + 2.0), torch.zeros_like(rk)) * vf
    dn = ((gain.unsqueeze(2) - gain.unsqueeze(1))
          * (di.unsqueeze(2) - di.unsqueeze(1))).abs() / idcg.view(B, 1, 1)
    pos = (rel.unsqueeze(2) > rel.unsqueeze(1)) & v.unsqueeze(2) & v.unsqueeze(1)
    npz = pos.sum()
    if npz == 0:
        return s.sum() * 0.0
    return (F.softplus(-(s.unsqueeze(2) - s.unsqueeze(1)))
            * dn * pos.to(s.dtype)).sum() / npz


def soft_topk_w(scores, valid, k=TOP_K, tau=SOFT_TAU):
    vf = valid.to(scores.dtype)
    n = vf.sum(1, keepdim=True).clamp_min(1.0)
    mu = (scores * vf).sum(1, keepdim=True) / n
    var = (((scores - mu) * vf) ** 2).sum(1, keepdim=True) / n
    sn = ((scores - mu) / var.sqrt().clamp_min(1e-6)).masked_fill(~valid, -1e4)
    kth = torch.topk(sn, min(k, sn.shape[1]), 1).values[:, -1:].detach()
    w = torch.sigmoid((sn - kth) / tau) * vf
    return w / w.sum(1, keepdim=True).clamp_min(1e-6)


def downside_loss(w, fwd, ru, valid):
    rp = (w * fwd * valid.to(w.dtype)).sum(1)
    d = torch.clamp(rp - ru, max=0.0)
    return (d * d).mean()


def turnover_loss(w, gidx, valid, chunk_id, NG):
    Wg = torch.zeros(w.shape[0], NG, dtype=w.dtype, device=w.device)
    Wg = Wg.scatter_add(1, gidx, w * valid.to(w.dtype))
    same = (chunk_id[1:] == chunk_id[:-1]).to(w.dtype)
    if float(same.sum()) == 0.0:
        return w.sum() * 0.0
    d = (Wg[1:] - Wg[:-1]).abs().sum(1)
    return (d * same).sum() / same.sum().clamp_min(1.0)


# ============================================================================
# DATA
# ============================================================================
def build_arrays(verbose=True):
    """Panel -> padded per-date tensors. Read-only on the shared panel."""
    import numpy as np
    import pandas as pd
    from scipy.stats import norm as nmr

    panel = pd.read_parquet(PANEL)
    pk = lambda *n: next(c for c in n if c in panel.columns)
    ci, cd, cc, cm, cs = pk("id"), pk("date"), pk("close"), pk("mcap", "marketCap"), pk("symbol")
    panel[cd] = pd.to_datetime(panel[cd], utc=True).dt.normalize()
    panel[ci] = panel[ci].astype("int64")
    smap = panel.groupby(ci)[cs].last().astype(str)
    close = panel.pivot_table(index=cd, columns=ci, values=cc, aggfunc="last").sort_index()
    mcap = panel.pivot_table(index=cd, columns=ci, values=cm, aggfunc="last").reindex(
        index=close.index, columns=close.columns)
    ids = np.asarray(close.columns)
    symbols = smap.reindex(ids).fillna("?").astype(str).to_numpy()
    T, NG = close.shape
    px, mk = close.to_numpy(np.float64), mcap.to_numpy(np.float64)

    F14 = close.pct_change(LAG_S)
    F28 = close.pct_change(LAG_L)
    R1 = close.pct_change(1)
    F63 = R1.rolling(STD_WIN).std()
    FEAT = [F14.to_numpy(np.float64), F28.to_numpy(np.float64), F63.to_numpy(np.float64)]
    RET1 = R1.to_numpy(np.float64)

    isna = close.isna()
    nw = isna.rolling(WINDOW).sum().to_numpy(np.float64)
    n10 = isna.rolling(10).sum().to_numpy(np.float64)
    srt = np.sort(mk, 1)
    cnt = (~np.isnan(mk)).sum(1)
    thr = np.full(T, np.nan)
    ok = cnt >= MCAP_TOP
    thr[ok] = srt[np.arange(T)[ok], cnt[ok] - MCAP_TOP]
    tr_ok = ((nw < WINDOW * NAN_FRAC) & (n10 < NAN_RECENT) & (mk > thr[:, None])
             & ~np.isin(symbols, STABLES)[None, :] & ~(FEAT[2] < PEG))
    for f in FEAT:
        tr_ok &= ~np.isnan(f)

    start = max(WINDOW, STD_WIN, LAG_L, CORR_WIN) + 1
    grid = np.arange(start, T - HMAX)
    grid = grid[tr_ok[grid].sum(1) >= 10]
    D = len(grid)
    NMAX = int(tr_ok[grid].sum(1).max())
    dates = close.index[grid]
    if verbose:
        print(f"[HB] grid {D} dates {dates[0].date()} -> {dates[-1].date()} "
              f"| Nmax={NMAX} | global cols={NG}", flush=True)

    X = np.zeros((D, NMAX, 9), np.float32)          # 0-5 z/Phi, 6-8 robust raw for RevIN
    VALID = np.zeros((D, NMAX), bool)
    GIDX = np.zeros((D, NMAX), np.int64)
    SYM = np.full((D, NMAX), "", dtype=object)
    MWG = np.full((D, NMAX), np.nan)
    VOLLEV = np.zeros(D, np.float64)
    CORR = np.zeros((D, NMAX, NMAX), np.float32)
    FWD = {h: np.zeros((D, NMAX), np.float32) for h in (1, 3, 7)}
    RU = {h: np.zeros(D, np.float32) for h in (1, 3, 7)}
    REL = {h: np.zeros((D, NMAX), np.int64) for h in (1, 3, 7)}

    for j, t in enumerate(grid):
        idx = np.flatnonzero(tr_ok[t])
        n = len(idx)
        gm = []
        for k in range(NF):
            a = FEAT[k][t, idx]
            sd = a.std()
            z = np.clip((a - a.mean()) / sd, -5, 5) if sd > 0 else np.zeros_like(a)
            hi = nmr.cdf(z)
            X[j, :n, 2 * k] = z
            X[j, :n, 2 * k + 1] = hi
            gm.append(hi)
            # tails: log1p squash FIRST, then median/MAD. raw crypto ret means are
            # useless (a single coin moved a cross-sectional mean by 20,000x once).
            u = np.sign(a) * np.log1p(np.abs(a))
            med = np.median(u)
            mad = np.median(np.abs(u - med)) * 1.4826
            X[j, :n, 6 + k] = np.clip((u - med) / (mad if mad > 1e-9 else 1.0), -5, 5)
        VALID[j, :n] = True
        GIDX[j, :n] = idx
        SYM[j, :n] = symbols[idx]
        MWG[j, :n] = gm[0] * gm[1] * (1 - gm[2])
        VOLLEV[j] = float(np.median(FEAT[2][t, idx]))
        for h in (1, 3, 7):
            r = np.nan_to_num(px[t + h, idx] / px[t, idx] - 1.0, nan=0.0)
            FWD[h][j, :n] = r.astype(np.float32)
            RU[h][j] = float(r.mean())
            REL[h][j, :n] = np.clip(
                np.floor(pd.Series(r).rank(pct=True).to_numpy() * 5), 0, 4).astype(np.int64)
        # rolling Spearman: ranks over the trailing CORR_WIN daily returns, then Pearson
        w = RET1[t - CORR_WIN + 1:t + 1, idx]
        w = np.nan_to_num(w, nan=0.0)
        rk = np.argsort(np.argsort(w, axis=0), axis=0).astype(np.float64)
        rk -= rk.mean(0)
        sd = rk.std(0)
        rk /= np.where(sd > 0, sd, 1.0)
        CORR[j, :n, :n] = (rk.T @ rk / CORR_WIN).astype(np.float32)
        if verbose and j % 800 == 0:
            print(f"[HB] build {j}/{D}", flush=True)

    for j in range(D):
        np.fill_diagonal(CORR[j], 0.0)
    return dict(D=D, NMAX=NMAX, NG=NG, dates=dates, X=X, VALID=VALID, GIDX=GIDX,
                SYM=SYM, MWG=MWG, VOLLEV=VOLLEV, CORR=CORR, FWD=FWD, RU=RU, REL=REL)


# ============================================================================
# STATS
# ============================================================================
def block_bootstrap_idx(n, B, L, seed=0):
    import numpy as np
    rng = np.random.default_rng(seed)
    for _ in range(B):
        o = []
        while len(o) < n:
            st = rng.integers(0, n)
            ln = max(1, int(rng.geometric(1.0 / L)))
            o.extend(((st + np.arange(ln)) % n).tolist())
        yield np.array(o[:n])


def pbo_cscv(R, S=14):
    """Probability of Backtest Overfitting, Bailey & Lopez de Prado CSCV.

    R: (T, n_arms) per-period returns. Returns PBO and the logit distribution.
    """
    import numpy as np
    from itertools import combinations
    T, M = R.shape
    S = S - (S % 2)
    edges = np.linspace(0, T, S + 1).astype(int)
    bs = np.stack([R[edges[i]:edges[i + 1]].sum(0) for i in range(S)])            # (S,M)
    bq = np.stack([(R[edges[i]:edges[i + 1]] ** 2).sum(0) for i in range(S)])
    bn = np.array([edges[i + 1] - edges[i] for i in range(S)], float)

    def sharpe(sel):
        s, q = bs[sel].sum(0), bq[sel].sum(0)
        n = bn[sel].sum()
        m = s / n
        v = q / n - m * m
        return m / np.sqrt(np.maximum(v, 1e-18))

    lam, all_b = [], np.arange(S)
    for c in combinations(range(S), S // 2):
        isel = np.array(c)
        osel = np.setdiff1d(all_b, isel)
        sis, oos = sharpe(isel), sharpe(osel)
        nstar = int(np.argmax(sis))
        rank = float((oos <= oos[nstar]).sum()) / M                       # in (0,1]
        w = min(max(rank - 0.5 / M, 1e-6), 1 - 1e-6)
        lam.append(math.log(w / (1 - w)))
    lam = np.array(lam)
    return float((lam <= 0).mean()), lam


def deflated_sharpe(net, sr_trials, n_trials):
    """Bailey & Lopez de Prado DSR. All Sharpes in PER-PERIOD units."""
    import numpy as np
    from scipy.stats import norm, skew, kurtosis
    T = len(net)
    sr = net.mean() / net.std(ddof=1)
    g3 = float(skew(net))
    g4 = float(kurtosis(net, fisher=False))
    V = float(np.var(sr_trials, ddof=1)) if len(sr_trials) > 1 else 0.0
    N = max(int(n_trials), 2)
    em = 0.5772156649
    sr0 = math.sqrt(max(V, 1e-18)) * ((1 - em) * norm.ppf(1 - 1.0 / N)
                                      + em * norm.ppf(1 - 1.0 / (N * math.e)))
    den = math.sqrt(max(1 - g3 * sr + (g4 - 1) / 4.0 * sr * sr, 1e-9))
    return float(norm.cdf((sr - sr0) * math.sqrt(T - 1) / den)), float(sr), float(sr0), g3, g4


# ============================================================================
# TRAIN / SCORE
# ============================================================================
def train_ladder(rungs, seeds, n_ep, out, pref, resume=False, only="",
                 commit=lambda: None, A=None):
    """The fold/seed training loop, shared verbatim by the Modal entrypoint and the
    local runner. Extracted rather than duplicated so arms trained locally stay
    comparable with the arms already trained on Modal: identical seeds, folds, batch
    sampling and early stopping. Any divergence here would silently break the
    pairing of every delta in the ladder."""
    import numpy as np, pandas as pd, torch, time as _t
    from pathlib import Path
    out = Path(out); out.mkdir(parents=True, exist_ok=True)

    A = build_arrays() if A is None else A
    D, NMAX, NG, dates = A["D"], A["NMAX"], A["NG"], A["dates"]
    VALID, SYM, MWG, GIDX = A["VALID"], A["SYM"], A["MWG"], A["GIDX"]
    FWD_L, FWD_B = A["FWD"][LABEL_H], A["FWD"][BOOK_H]
    RU_L, REL_L = A["RU"][LABEL_H], A["REL"][LABEL_H]

    Xt = torch.from_numpy(A["X"])
    Ct = torch.from_numpy(A["CORR"])
    Vt = torch.from_numpy(VALID)
    Rt = torch.from_numpy(REL_L)
    Ft = torch.from_numpy(FWD_L)
    Ut = torch.from_numpy(RU_L)
    GIt = torch.from_numpy(GIDX)
    Gt = torch.from_numpy(((2.0 ** REL_L - 1.0) * VALID).astype(np.float32))

    for nm, cfg in rungs:
        print(f"[HB] params[{nm}] = {sum(p.numel() for p in Net(cfg).parameters()):,}", flush=True)

    folds, t = [], BURN
    while t + EMBARGO < D:
        te = min(t + RETRAIN, D)
        folds.append((t, t + EMBARGO, te))
        t = te
    if n_ep <= 4:                      # smoke setting: keep the fold count tiny too
        folds = folds[:2]
    print(f"[HB] {len(folds)} purged walk-forward folds", flush=True)

    @torch.no_grad()
    def score_idx(m, idx, cfg):
        m.eval()
        if len(idx) == 0:
            return np.zeros((0, NMAX), np.float32)
        o = []
        for i in range(0, len(idx), 128):
            c = idx[i:i + 128]
            C = Ct[c] if cfg["graph"] else None
            s, _, _ = m(Xt[c], C, Vt[c], tau=float(LABEL_H))
            o.append(s.numpy())
        return np.concatenate(o)

    def holdout_logwealth(sc, idx):
        return float(np.mean([np.log1p(max(float(np.mean(
            FWD_B[d][np.argsort(-np.where(VALID[d], sc[j], -1e9))[:TOP_K]])), -0.95))
            for j, d in enumerate(idx)]))

    def train_one(tr, ho, seed, cfg, reg_t):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        m = Net(cfg)
        opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep, eta_min=LR / 20)
        nb = max(1, len(tr) // BATCH)
        nch = max(1, BATCH // CHUNK)
        lo, hi = int(tr[0]), int(tr[-1])
        lam1 = lam2 = lam3 = None
        cal = []
        best, bad = -1e9, 0
        bsd = {k: v.detach().clone() for k, v in m.state_dict().items()}

        def batch_idx():
            if cfg["chunkb"]:
                st = rng.integers(lo, max(lo + 1, hi - CHUNK + 2), size=nch)
                c = np.concatenate([np.arange(s, s + CHUNK) for s in st])
                cid = torch.from_numpy(np.repeat(np.arange(nch), CHUNK))
                return np.clip(c, lo, hi), cid
            c = rng.choice(tr, size=BATCH, replace=False)
            return c, torch.from_numpy(np.arange(BATCH))

        for ep in range(n_ep):
            m.train()
            lam_adv = 2.0 / (1.0 + math.exp(-10.0 * ep / max(1, n_ep - 1))) - 1.0
            for _ in range(nb):
                c, cid = batch_idx()
                ci = torch.from_numpy(np.asarray(c))
                opt.zero_grad()
                C = Ct[ci] if cfg["graph"] else None
                s, adv, vql = m(Xt[ci], C, Vt[ci], tau=float(LABEL_H),
                                lam_adv=lam_adv)
                l_lam = lambdarank(s, Gt[ci], Rt[ci], Vt[ci])
                loss = l_lam
                if cfg["loss2"] or cfg["vq"]:
                    if cfg["loss2"]:
                        w = soft_topk_w(s, Vt[ci])
                        l_dn = (downside_loss(w, Ft[ci], Ut[ci], Vt[ci])
                                if cfg["down"] else s.sum() * 0.0)
                        l_tn = (turnover_loss(w, GIt[ci], Vt[ci], cid, NG)
                                if cfg["turn"] else s.sum() * 0.0)
                    else:
                        l_dn = l_tn = s.sum() * 0.0
                    if lam1 is None:
                        # lambdas are NOT hand-picked: calibrated on the first 5 batches
                        # so each term contributes a PRE-REGISTERED share of LambdaRank.
                        cal.append((float(l_lam), float(l_dn), float(l_tn), float(vql)))
                        if len(cal) >= 5:
                            a = np.array(cal)
                            base = max(a[:, 0].mean(), 1e-9)
                            lam1 = (float(np.clip(TGT_DOWN * base / max(a[:, 1].mean(), 1e-12),
                                                  1e-3, 1e7)) if cfg["down"] else 0.0)
                            lam2 = (float(np.clip(TGT_TURN * base / max(a[:, 2].mean(), 1e-9),
                                                  1e-4, 1e4)) if cfg["turn"] else 0.0)
                            lam3 = (float(np.clip(TGT_VQ * base / max(a[:, 3].mean(), 1e-9),
                                                  1e-4, 1e4)) if cfg["vq"] else 0.0)
                    else:
                        if cfg["down"]:
                            loss = loss + lam1 * l_dn
                        if cfg["turn"]:
                            loss = loss + lam2 * l_tn
                        if cfg["vq"]:
                            loss = loss + lam3 * vql
                if adv is not None:
                    loss = loss + ADV_W * F.cross_entropy(adv, reg_t[ci])
                if torch.isfinite(loss) and loss.requires_grad:
                    loss.backward()
                    nn.utils.clip_grad_norm_(m.parameters(), CLIP)
                    opt.step()
            sch.step()
            v = holdout_logwealth(score_idx(m, ho, cfg), ho)
            if v > best:
                best, bad = v, 0
                bsd = {k: t_.detach().clone() for k, t_ in m.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
        m.load_state_dict(bsd)
        return m, best, (lam1, lam2, lam3)

    SC, DIAG = {}, {}
    DIAG_PREV = {}
    if resume:
        pf = out / f"{pref}_partial.json"
        if pf.exists():
            DIAG_PREV = json.loads(pf.read_text()).get("diag", {})
        print(f"[HB] RESUME on, diagnostics carried for {sorted(DIAG_PREV)}", flush=True)

    def load_scores(path):
        """Rebuild the padded per-date score array from a committed parquet."""
        df = pd.read_parquet(path)
        df["date"] = pd.to_datetime(df["date"], utc=True)
        pos = {d: j for j, d in enumerate(dates)}
        got = {}
        for dt, g in df.groupby("date", sort=True):
            j = pos.get(dt)
            if j is None or int(VALID[j].sum()) != len(g):
                continue
            row = np.full(NMAX, np.nan)
            row[VALID[j]] = g["score"].to_numpy()
            got[j] = row
        return got

    for nm, cfg in rungs:
        ck = out / f"{pref}_rung_{nm}_scores.parquet"
        if resume and ck.exists():
            got = load_scores(ck)
            if got:
                SC[nm] = got
                # arms trained by a parallel only= job never reach the shared
                # partial json (deliberately, to avoid a write race), so fall back
                # to the per-rung diag file that job did write.
                dgj = out / f"{pref}_diag_{nm}.json"
                DIAG[nm] = DIAG_PREV.get(nm) or (
                    json.loads(dgj.read_text()) if dgj.exists() else {})
                print(f"[HB] RESUMED rung {nm} from checkpoint, {len(got)} dates "
                      f"(no retraining)", flush=True)
                continue
            print(f"[HB] checkpoint for {nm} unusable, retraining", flush=True)
        print(f"[HB] ================ RUNG {nm} ================", flush=True)
        sc, dg = {}, dict(ent=[], ceil=[], a_node=[], a_hyp=[], gtemp=[], perp=[],
                          used=[], gent=[], gload=[], pnorm=[], revin_g=[], revin_b=[],
                          fz_sigma=[], keig=[], kfro=[], adv_acc=[], adv_major=[],
                          lams=[], hold=[])
        for fi, (a1, b0, b1) in enumerate(folds):
            t0 = _t.time()
            ta = np.arange(0, a1)
            ho, tr = ta[-HOLD:], ta[:-HOLD - EMBARGO]
            te = np.arange(b0, b1)
            if len(tr) < 300 or len(te) == 0:
                continue
            qs = np.quantile(A["VOLLEV"][tr], [1 / 3, 2 / 3])
            reg = np.digitize(A["VOLLEV"], qs)
            reg_t = torch.from_numpy(reg.astype(np.int64))
            rk = []
            for sd_ in seeds:
                m, bv, lams = train_one(tr, ho, sd_, cfg, reg_t)
                dg["hold"].append(bv)
                if lams[0] is not None:
                    dg["lams"].append([lams[0], lams[1], lams[2]])
                o = score_idx(m, te, cfg)
                r = np.full_like(o, np.nan, dtype=np.float64)
                for j, d in enumerate(te):
                    v = VALID[d]
                    r[j, v] = pd.Series(o[j, v]).rank(pct=True).to_numpy()
                rk.append(r)
                # ---- diagnostics on the holdout, one pass ----
                with torch.no_grad():
                    m.eval()
                    hh = torch.from_numpy(ho)
                    C = Ct[hh] if cfg["graph"] else None
                    _, adv, _ = m(Xt[hh], C, Vt[hh], tau=float(LABEL_H), collect=True)
                    if m.gl is not None:
                        dg["ent"].append(m.gl.ent)
                        dg["ceil"].append(m.gl.ceil)
                        dg["a_node"].append(float(m.gl.a_node))
                        dg["a_hyp"].append(float(m.gl.a_hyp))
                        dg["gtemp"].append(float(torch.exp(m.gl.log_t)))
                    if adv is not None:
                        # std63 autocorr is 0.992, so a 260-day holdout is close to
                        # single-regime. The adversary accuracy is only readable next
                        # to the majority-class rate on the SAME dates.
                        yy = reg_t[hh]
                        dg["adv_acc"].append(float((adv.argmax(1) == yy).to(
                            torch.float32).mean()))
                        dg["adv_major"].append(float(
                            torch.bincount(yy, minlength=N_REGIME).max()) / len(yy))
                    if m.rf is not None:
                        dg["pnorm"].append(m.rf.pnorm().mean(1).tolist())
                        dg["fz_sigma"].append(m.rf.sigma().mean(1).tolist())
                        dg["revin_g"].append(m.rf.g.tolist())
                        dg["revin_b"].append(m.rf.b.tolist())
                    if m.ko is not None:
                        K = m.ko.K()
                        ev = torch.linalg.eigvals(K)
                        dg["keig"].append([float(ev.real.max()), float(ev.abs().max())])
                        dg["kfro"].append(float(K.norm()))
                    if m.vq is not None:
                        dg["perp"].append(m.vq.perp)
                        dg["used"].append(m.vq.used)
                        dg["gent"].append(m.moe.gent)
                        dg["gload"].append(m.moe.gload)
            av = np.nanmean(np.stack(rk), 0)
            for j, d in enumerate(te):
                sc[d] = av[j]
            msg = f"[HB] {nm} fold {fi:2d}/{len(folds)} hold={np.mean(dg['hold'][-len(seeds):]):+.5f}"
            if dg["ent"]:
                msg += (f" H={np.mean(dg['ent'][-len(seeds):]):.3f}/"
                        f"{np.mean(dg['ceil'][-len(seeds):]):.3f}"
                        f" a_n={np.mean(dg['a_node'][-len(seeds):]):+.4f}")
            if dg["perp"]:
                msg += f" perp={np.mean(dg['perp'][-len(seeds):]):.1f}"
            print(msg + f" {_t.time()-t0:.0f}s", flush=True)
        SC[nm] = sc
        DIAG[nm] = {k: (np.asarray(v, dtype=float).mean(0).tolist()
                        if len(v) and isinstance(v[0], list)
                        else (float(np.nanmean(v)) if len(v) else None))
                    for k, v in dg.items()}
        rows = []
        for d in sorted(sc):
            v = VALID[d]
            rows.append(pd.DataFrame({"date": dates[d], "symbol": SYM[d][v],
                                      "score": sc[d][v], "mwg": MWG[d][v],
                                      "fwd1": FWD_B[d][v]}))
        pd.concat(rows, ignore_index=True).to_parquet(
            out / f"{pref}_rung_{nm}_scores.parquet", index=False)
        (out / f"{pref}_diag_{nm}.json").write_text(
            json.dumps(DIAG[nm], indent=2, default=str))
        if not only:
            merged = dict(DIAG_PREV)
            merged.update({k: v for k, v in DIAG.items() if v})
            (out / f"{pref}_partial.json").write_text(json.dumps(
                {"done": list(SC.keys()), "diag": merged}, indent=2, default=str))
        commit()
        print(f"[HB] CHECKPOINT {nm} written to {out}", flush=True)

    return dict(A=A, D=D, NMAX=NMAX, NG=NG, dates=dates, VALID=VALID, SYM=SYM,
                MWG=MWG, GIDX=GIDX, FWD_L=FWD_L, FWD_B=FWD_B, RU_L=RU_L,
                REL_L=REL_L, folds=folds, SC=SC, DIAG=DIAG, DIAG_PREV=DIAG_PREV,
                load_scores=load_scores)


@app.function(cpu=0.25, memory=512, timeout=120)
def ping() -> str:
    """Smallest possible call. Used only to confirm the workspace can schedule work
    before committing to the real jobs."""
    return "pong"


@app.function(volumes={"/data/quant": quant_vol}, cpu=8.0, memory=16384, timeout=32400)
def run(smoke: bool = False, probe: bool = False, resume: bool = False,
        only: str = "") -> dict:
    """The ablation ladder A -> F, plus PBO/DSR, reference bounds and the chart.

    smoke=True runs a cheap shape/plumbing check: 1 seed, 4 epochs, 2 folds, and only
    the three rungs that exercise every module path. Never used for any reported number.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import time as _t
    torch.set_num_threads(THREADS)
    out = Path(OUT_DIR)
    out.mkdir(parents=True, exist_ok=True)

    seeds = SEEDS[:1] if smoke else SEEDS
    n_ep = 4 if smoke else EPOCHS
    if probe:
        rungs, pref = list(PROBES), "sota_probe"
    elif smoke:
        rungs, pref = [r for r in RUNGS if r[0] in SMOKE_ARMS], "sota_smoke"
    else:
        rungs, pref = list(RUNGS), "sota_ladder"
    if only:
        want = [x.strip() for x in only.split(",") if x.strip()]
        rungs = [r for r in rungs if r[0] in want]
        print(f"[HB] ONLY mode: training {[r[0] for r in rungs]} and nothing else. "
              f"Aggregation is skipped so parallel jobs cannot race on the same json.",
              flush=True)

    ctx = train_ladder(rungs, seeds, n_ep, out, pref, resume, only,
                       quant_vol.commit)
    A, dates, VALID = ctx["A"], ctx["dates"], ctx["VALID"]
    D, NMAX, NG = ctx["D"], ctx["NMAX"], ctx["NG"]
    SYM, MWG, GIDX = ctx["SYM"], ctx["MWG"], ctx["GIDX"]
    FWD_L, FWD_B = ctx["FWD_L"], ctx["FWD_B"]
    folds, SC, DIAG = ctx["folds"], ctx["SC"], ctx["DIAG"]
    load_scores = ctx["load_scores"]

    if only:
        print(f"[HB] ONLY DONE: {list(SC.keys())} — parquet e diag scritti", flush=True)
        quant_vol.commit()
        return {"trained": list(SC.keys()), "diag": DIAG}

    if probe:
        # Reload the ladder arms from disk. Same build_arrays, same folds, same dates,
        # so row order within each date matches VALID's leading-n layout exactly.
        for a in REF_ARMS:
            f = out / f"sota_ladder_rung_{a}_scores.parquet"
            if not f.exists():
                print(f"[HB] reference arm {a} missing at {f}, skipped", flush=True)
                continue
            sc = load_scores(f)
            if sc:
                SC[a] = sc
                rungs.append((a, dict(RUNGS_BY_NAME.get(a, {}))))
                print(f"[HB] reference arm {a} reloaded, {len(sc)} dates", flush=True)

    # ---------------- books ----------------
    oos = sorted(SC[rungs[0][0]])
    yrs = (dates[oos[-1]] - dates[oos[0]]).days / 365.0
    py = len(oos) / yrs
    rng_rand = np.random.default_rng(7)

    def book(get):
        gr, to = [], []
        prev = set()
        for d in oos:
            v = VALID[d]
            s = np.where(v, np.nan_to_num(get(d), nan=-1e9), -1e9)
            tp = np.argsort(-s)[:TOP_K]
            gr.append(float(np.mean(FWD_B[d][tp])))
            sy = set(SYM[d][tp])
            to.append(len(sy ^ prev) / max(len(sy), 1))
            prev = sy
        gr = np.asarray(gr)
        net = gr - np.asarray(to) * COST_BPS / 1e4
        eq = np.cumprod(1 + net)
        dd = 1 - eq / np.maximum.accumulate(eq)
        return {"net_sharpe": float(net.mean() * py / (net.std(ddof=1) * np.sqrt(py))),
                "gross_sharpe": float(gr.mean() * py / (gr.std(ddof=1) * np.sqrt(py))),
                "net_cagr": float(eq[-1] ** (1 / yrs) - 1), "max_dd": float(dd.max()),
                "turnover": float(np.mean(to)), "mult": float(eq[-1]),
                "_eq": eq, "_net": net}

    RES = {nm: book(lambda d, n=nm: SC[n][d]) for nm, _ in rungs}
    RES["MWG rule"] = book(lambda d: MWG[d])
    # rho vs the rule: an arm that merely re-derives MWG is not new information.
    ladder = [n for n, _ in rungs]
    RHO_MWG = {}
    for nm in ladder:
        rr = []
        for d in oos:
            v = VALID[d]
            a = pd.Series(SC[nm][d][v]).rank().to_numpy()
            b = pd.Series(MWG[d][v]).rank().to_numpy()
            if a.std() > 0 and b.std() > 0:
                rr.append(float(np.corrcoef(a, b)[0, 1]))
        RHO_MWG[nm] = float(np.mean(rr)) if rr else float("nan")
    print("[HB] rho(score, MWG) per date, media: "
          + "  ".join(f"{k}={v:.3f}" for k, v in RHO_MWG.items()), flush=True)
    RES["ORACLE"] = book(lambda d: np.nan_to_num(FWD_B[d], nan=-1e9))
    RES["RANDOM"] = book(lambda d: rng_rand.random(NMAX))
    for k, v in RES.items():
        print(f"[HB] {k:<14} netSh {v['net_sharpe']:+.3f} grossSh {v['gross_sharpe']:+.3f} "
              f"CAGR {v['net_cagr']:+.1%} DD {v['max_dd']:.1%} turn {v['turnover']:.2f} "
              f"{v['mult']:.3g}x", flush=True)
    if RES["ORACLE"]["net_sharpe"] < 5:
        print("[HB] *** ORACLE SANITY FAILED — suspect a lag bug, results are void ***",
              flush=True)

    # ---------------- paired stationary block bootstrap ----------------
    names = [n for n, _ in rungs] + ["MWG rule", "RANDOM"]
    Rmat = np.stack([RES[n]["_net"] for n in names], 1)
    n = len(oos)
    sh_all = []
    for ix in block_bootstrap_idx(n, 2000 if smoke else 10000, 40, seed=0):
        x = Rmat[ix]
        mu, sd = x.mean(0), x.std(0, ddof=1)
        sh_all.append(mu * py / (sd * np.sqrt(py)))
    sh_all = np.stack(sh_all)
    obs = {nm: RES[nm]["net_sharpe"] for nm in names}

    def cmp(a, b):
        i, j = names.index(a), names.index(b)
        dv = sh_all[:, i] - sh_all[:, j]
        lo, hi = np.percentile(dv, [2.5, 97.5])
        return {"delta": obs[a] - obs[b], "lo": float(lo), "hi": float(hi),
                "p_gt0": float((dv > 0).mean())}

    BOOT = {}
    chain = [(a, b) for a, b in LADDER_CHAIN if a in ladder and b in ladder]
    for a, b in chain:
        k = f"{a} - {b}"
        BOOT[k] = cmp(a, b)
        print(f"[HB] LADDER {k:<28} d={BOOT[k]['delta']:+.3f} "
              f"CI[{BOOT[k]['lo']:+.3f},{BOOT[k]['hi']:+.3f}] P={BOOT[k]['p_gt0']:.3f}",
              flush=True)
    for a in ladder:
        for b in (rungs[0][0], "MWG rule"):
            if a == b:
                continue
            k = f"{a} - {b}"
            BOOT[k] = cmp(a, b)
            print(f"[HB] VS     {k:<28} d={BOOT[k]['delta']:+.3f} "
                  f"CI[{BOOT[k]['lo']:+.3f},{BOOT[k]['hi']:+.3f}] P={BOOT[k]['p_gt0']:.3f}",
                  flush=True)

    # ---------------- PBO / DSR ----------------
    arms = [n for n, _ in rungs]
    pbo, lam = pbo_cscv(np.stack([RES[a]["_net"] for a in arms], 1), S=14)
    print(f"[HB] PBO (CSCV, S=14, {len(lam)} splits, {len(arms)} arms) = {pbo:.3f}", flush=True)
    best_arm = max(arms, key=lambda a: RES[a]["net_sharpe"])
    sr_tr = np.array([RES[a]["_net"].mean() / RES[a]["_net"].std(ddof=1) for a in arms])
    DSR = {}
    # CAVEAT, stated in the report too: V[SR] is estimated from arms that are NESTED
    # versions of one model and therefore highly correlated, which UNDERSTATES the
    # dispersion a real search would produce and so INFLATES DSR. The v4 rows scale
    # V by 4 (SR sd doubled) as a sensitivity; read DSR as an upper bound.
    for N in (len(arms), 24):
        for tag, tr_ in (("", sr_tr), ("_v4", sr_tr.mean() + 2.0 * (sr_tr - sr_tr.mean()))):
            d_, sr, sr0, g3, g4 = deflated_sharpe(RES[best_arm]["_net"], tr_, N)
            DSR[f"N={N}{tag}"] = {"dsr": d_, "sr_daily": sr, "sr0_daily": sr0,
                                  "skew": g3, "kurt": g4}
            print(f"[HB] DSR[{best_arm}, N={N}{tag}] = {d_:.4f} (SR_d={sr:.4f} vs "
                  f"SR0={sr0:.4f}, skew {g3:+.2f} kurt {g4:.1f})", flush=True)

    # ---------------- chart ----------------
    cols = ["#94a3b8", "#0f172a", "#0891b2", "#059669", "#a3a3a3", "#c4b5fd",
            "#f59e0b", "#dc2626", "#7c3aed"]
    fig, ax = plt.subplots(1, 2, figsize=(18, 8),
                           gridspec_kw={"width_ratios": [2.1, 1]})
    dd = [dates[d] for d in oos]
    for (nm, _), c in zip(rungs, cols):
        ax[0].plot(dd, RES[nm]["_eq"], lw=1.5, color=c,
                   label=f"{nm} — Sh {RES[nm]['net_sharpe']:.3f} | {RES[nm]['mult']:.0f}x")
    for nm, c, ls in (("MWG rule", "#111827", "--"), ("RANDOM", "#9ca3af", ":")):
        ax[0].plot(dd, RES[nm]["_eq"], lw=1.8, color=c, ls=ls,
                   label=f"{nm} — Sh {RES[nm]['net_sharpe']:.3f} | {RES[nm]['mult']:.3g}x")
    ax[0].set_yscale("log")
    ax[0].set_ylabel("Equity OOS, netto 10bps (log)")
    ax[0].set_title("Scala di ablazione SOTA — equity OOS\n"
                    f"{dates[oos[0]].date()} → {dates[oos[-1]].date()} | "
                    f"{len(oos)} giorni | oracolo {RES['ORACLE']['net_sharpe']:.1f} Sharpe, "
                    f"{RES['ORACLE']['mult']:.3g}x", fontsize=12)
    ax[0].legend(loc="upper left", fontsize=8.5)
    ax[0].grid(alpha=.25, which="both")
    ks = [f"{a} - {b}" for a, b in chain]
    y = np.arange(len(ks))
    dv = [BOOT[k]["delta"] for k in ks]
    er = [[BOOT[k]["delta"] - BOOT[k]["lo"] for k in ks],
          [BOOT[k]["hi"] - BOOT[k]["delta"] for k in ks]]
    ax[1].errorbar(dv, y, xerr=er, fmt="o", color="#0f172a", ecolor="#64748b", capsize=4)
    ax[1].axvline(0, color="#111827", lw=1)
    ax[1].axvline(0.32, color="#dc2626", lw=1, ls="--")
    ax[1].axvline(-0.32, color="#dc2626", lw=1, ls="--")
    ax[1].set_yticks(y)
    ax[1].set_yticklabels([k.replace(" - ", "\nvs ") for k in ks], fontsize=7.5)
    ax[1].invert_yaxis()
    ax[1].set_xlabel("Δ net Sharpe accoppiato (CI 95% bootstrap a blocchi)")
    ax[1].set_title("Delta per gradino\nlinee rosse = soglia di risolvibilità ±0.32",
                    fontsize=11)
    ax[1].grid(alpha=.25, axis="x")
    fig.tight_layout()
    fig.savefig(out / f"{pref}.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    payload = {
        "protocol": {"grid": "daily", "label_h": LABEL_H, "book_h": BOOK_H,
                     "top_k": TOP_K, "cost_bps": COST_BPS, "seeds": list(SEEDS),
                     "folds": len(folds), "oos_days": len(oos), "smoke": bool(smoke),
                     "start": str(dates[oos[0]].date()), "end": str(dates[oos[-1]].date()),
                     "nmax": NMAX},
        "params": {nm: int(sum(p.numel() for p in Net(cfg).parameters()))
                   for nm, cfg in rungs},
        "results": {k: {a: b for a, b in v.items() if not a.startswith("_")}
                    for k, v in RES.items()},
        "bootstrap": BOOT,
        "diagnostics": DIAG,
        "rho_vs_mwg": RHO_MWG,
        "pbo": {"value": pbo, "n_splits": len(lam), "n_arms": len(arms), "S": 14},
        "dsr": {"best_arm": best_arm, **DSR},
    }
    (out / f"{pref}_result.json").write_text(json.dumps(payload, indent=2, default=str))
    quant_vol.commit()
    print("[HB] LADDER DONE", flush=True)
    return payload


@app.function(volumes={"/data/quant": quant_vol}, cpu=8.0, memory=16384, timeout=32400)
def run_koopman(smoke: bool = False) -> dict:
    """One operator, every horizon — against three specialists trained per horizon."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import time as _t
    torch.set_num_threads(THREADS)
    out = Path(OUT_DIR)
    out.mkdir(parents=True, exist_ok=True)

    TAUS = (1, 3, 7)
    kseeds = SEEDS[:1] if smoke else SEEDS[:4]
    n_ep = 4 if smoke else EPOCHS
    kpref = "sota_koopsmoke" if smoke else "sota_koopman"

    A = build_arrays()
    D, NMAX, dates = A["D"], A["NMAX"], A["dates"]
    VALID, SYM, MWG = A["VALID"], A["SYM"], A["MWG"]
    Xt = torch.from_numpy(A["X"])
    Vt = torch.from_numpy(VALID)
    Rt = {h: torch.from_numpy(A["REL"][h]) for h in TAUS}
    Gt = {h: torch.from_numpy(((2.0 ** A["REL"][h] - 1.0) * VALID).astype(np.float32))
          for h in TAUS}

    KCFG = _c(koop=1, chunkb=0)
    MCFG = _c(chunkb=0)
    print(f"[HB] params koopman={sum(p.numel() for p in Net(KCFG).parameters()):,} "
          f"mlp={sum(p.numel() for p in Net(MCFG).parameters()):,}", flush=True)

    folds, t = [], BURN
    while t + EMBARGO < D:
        te = min(t + RETRAIN, D)
        folds.append((t, t + EMBARGO, te))
        t = te
    if smoke:
        folds = folds[:2]

    @torch.no_grad()
    def score_idx(m, idx, tau):
        m.eval()
        if len(idx) == 0:
            return np.zeros((0, NMAX), np.float32)
        o = []
        for i in range(0, len(idx), 128):
            c = idx[i:i + 128]
            s, _, _ = m(Xt[c], None, Vt[c], tau=float(tau))
            o.append(s.numpy())
        return np.concatenate(o)

    def hold_lw(sc, idx, h):
        return float(np.mean([np.log1p(max(float(np.mean(
            A["FWD"][h][d][np.argsort(-np.where(VALID[d], sc[j], -1e9))[:TOP_K]])), -0.95))
            for j, d in enumerate(idx)]))

    def train(tr, ho, seed, cfg, taus):
        """taus: horizons resampled during training. hsel: horizon used for early stop."""
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        m = Net(cfg)
        opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep, eta_min=LR / 20)
        nb = max(1, len(tr) // BATCH)
        best, bad = -1e9, 0
        bsd = {k: v.detach().clone() for k, v in m.state_dict().items()}
        for ep in range(n_ep):
            m.train()
            for _ in range(nb):
                h = int(taus[rng.integers(0, len(taus))])
                c = torch.from_numpy(rng.choice(tr, size=BATCH, replace=False))
                opt.zero_grad()
                s, _, _ = m(Xt[c], None, Vt[c], tau=float(h))
                loss = lambdarank(s, Gt[h][c], Rt[h][c], Vt[c])
                if torch.isfinite(loss) and loss.requires_grad:
                    loss.backward()
                    nn.utils.clip_grad_norm_(m.parameters(), CLIP)
                    opt.step()
            sch.step()
            # early stop on the AVERAGE holdout log-wealth over the training horizons,
            # so the multi-horizon model is not silently tuned to one of them
            v = float(np.mean([hold_lw(score_idx(m, ho, h), ho, h) for h in taus]))
            if v > best:
                best, bad = v, 0
                bsd = {k: t_.detach().clone() for k, t_ in m.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
        m.load_state_dict(bsd)
        return m

    ARMS = ([("koop_multi", KCFG, TAUS)]
            + [("koop_tau3", KCFG, (3,))]
            + [(f"dedic_h{h}", MCFG, (h,)) for h in TAUS])
    SC = {a: {tau: {} for tau in TAUS} for a, _, _ in ARMS}
    KDI = {"keig_re": [], "keig_abs": [], "kfro": []}

    for nm, cfg, taus in ARMS:
        print(f"[HB] ======== ARM {nm} (train taus={taus}) ========", flush=True)
        for fi, (a1, b0, b1) in enumerate(folds):
            t0 = _t.time()
            ta = np.arange(0, a1)
            ho, tr = ta[-HOLD:], ta[:-HOLD - EMBARGO]
            te = np.arange(b0, b1)
            if len(tr) < 300 or len(te) == 0:
                continue
            acc = {tau: [] for tau in TAUS}
            for sd_ in kseeds:
                m = train(tr, ho, sd_, cfg, taus)
                if m.ko is not None:
                    with torch.no_grad():
                        K = m.ko.K()
                        ev = torch.linalg.eigvals(K)
                        KDI["keig_re"].append(float(ev.real.max()))
                        KDI["keig_abs"].append(float(ev.abs().max()))
                        KDI["kfro"].append(float(K.norm()))
                # ONE model, evaluated at every tau. Dedicated arms only own their own.
                evals = TAUS if cfg["koop"] else taus
                for tau in evals:
                    o = score_idx(m, te, tau)
                    r = np.full_like(o, np.nan, dtype=np.float64)
                    for j, d in enumerate(te):
                        v = VALID[d]
                        r[j, v] = pd.Series(o[j, v]).rank(pct=True).to_numpy()
                    acc[tau].append(r)
            for tau in TAUS:
                if not acc[tau]:
                    continue
                av = np.nanmean(np.stack(acc[tau]), 0)
                for j, d in enumerate(te):
                    SC[nm][tau][d] = av[j]
            if fi % 4 == 0:
                print(f"[HB] {nm} fold {fi:2d}/{len(folds)} {_t.time()-t0:.0f}s", flush=True)
        (out / f"{kpref}_partial.json").write_text(json.dumps(
            {"done": nm, "kdiag": {k: float(np.mean(v)) if v else None
                                   for k, v in KDI.items()}}, indent=2))
        quant_vol.commit()
        print(f"[HB] CHECKPOINT koopman arm {nm}", flush=True)

    # ---- books: each tau rebalances every tau days and earns tau-day returns ----
    OUTR, BOOT = {}, {}
    for tau in TAUS:
        base = sorted(SC["dedic_h%d" % tau][tau])
        sub = base[::tau]
        yrs = (dates[sub[-1]] - dates[sub[0]]).days / 365.0
        py = len(sub) / yrs
        FW = A["FWD"][tau]

        def book(get):
            gr, to = [], []
            prev = set()
            for d in sub:
                v = VALID[d]
                s = np.where(v, np.nan_to_num(get(d), nan=-1e9), -1e9)
                tp = np.argsort(-s)[:TOP_K]
                gr.append(float(np.mean(FW[d][tp])))
                sy = set(SYM[d][tp])
                to.append(len(sy ^ prev) / max(len(sy), 1))
                prev = sy
            gr = np.asarray(gr)
            net = gr - np.asarray(to) * COST_BPS / 1e4
            eq = np.cumprod(1 + net)
            dd = 1 - eq / np.maximum.accumulate(eq)
            return {"net_sharpe": float(net.mean() * py / (net.std(ddof=1) * np.sqrt(py))),
                    "net_cagr": float(eq[-1] ** (1 / yrs) - 1), "max_dd": float(dd.max()),
                    "turnover": float(np.mean(to)), "mult": float(eq[-1]),
                    "_eq": eq, "_net": net, "_d": [dates[d] for d in sub]}

        R = {}
        for nm in ("koop_multi", "koop_tau3", f"dedic_h{tau}"):
            if SC[nm][tau]:
                R[nm] = book(lambda d, n=nm: SC[n][tau][d])
        R["MWG"] = book(lambda d: MWG[d])
        R["ORACLE"] = book(lambda d: np.nan_to_num(FW[d], nan=-1e9))
        for k, v in R.items():
            print(f"[HB] tau={tau} {k:<12} netSh {v['net_sharpe']:+.3f} "
                  f"CAGR {v['net_cagr']:+.1%} turn {v['turnover']:.2f} "
                  f"{v['mult']:.3g}x", flush=True)
        nms = list(R.keys())
        Rm = np.stack([R[n]["_net"] for n in nms], 1)
        L = max(5, 40 // tau)
        sh = []
        for ix in block_bootstrap_idx(len(sub), 2000 if smoke else 10000, L, seed=tau):
            x = Rm[ix]
            sh.append(x.mean(0) * py / (x.std(0, ddof=1) * np.sqrt(py)))
        sh = np.stack(sh)
        for a in ("koop_multi", "koop_tau3"):
            for b in (f"dedic_h{tau}", "MWG"):
                if a not in nms or b not in nms:
                    continue
                i, j = nms.index(a), nms.index(b)
                dv = sh[:, i] - sh[:, j]
                lo, hi = np.percentile(dv, [2.5, 97.5])
                k = f"tau={tau}: {a} - {b}"
                BOOT[k] = {"delta": R[a]["net_sharpe"] - R[b]["net_sharpe"],
                           "lo": float(lo), "hi": float(hi),
                           "p_gt0": float((dv > 0).mean())}
                print(f"[HB] {k:<34} d={BOOT[k]['delta']:+.3f} "
                      f"CI[{lo:+.3f},{hi:+.3f}] P={BOOT[k]['p_gt0']:.3f}", flush=True)
        OUTR[tau] = R

    fig, ax = plt.subplots(1, len(TAUS), figsize=(6 * len(TAUS), 6))
    for i, tau in enumerate(TAUS):
        for (nm, r), c in zip(OUTR[tau].items(),
                              ["#dc2626", "#f59e0b", "#0891b2", "#111827", "#d1d5db"]):
            if nm == "ORACLE":
                continue
            ax[i].plot(r["_d"], r["_eq"], lw=1.6, color=c,
                       label=f"{nm} — Sh {r['net_sharpe']:.3f} | {r['mult']:.0f}x")
        ax[i].set_yscale("log")
        ax[i].grid(alpha=.25, which="both")
        ax[i].legend(loc="upper left", fontsize=8.5)
        ax[i].set_title(f"τ = {tau} giorni (ribilancio ogni {tau}g)", fontsize=11.5)
        ax[i].set_ylabel("Equity OOS, netto 10bps (log)")
    fig.suptitle("Koopman a orizzonte continuo: UN operatore contro tre specialisti",
                 fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(out / f"{kpref}.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    payload = {"taus": list(TAUS),
               "results": {str(t): {k: {a: b for a, b in v.items() if not a.startswith("_")}
                                    for k, v in OUTR[t].items()} for t in TAUS},
               "bootstrap": BOOT,
               "koopman_diag": {k: float(np.mean(v)) if v else None for k, v in KDI.items()}}
    (out / f"{kpref}_result.json").write_text(json.dumps(payload, indent=2, default=str))
    quant_vol.commit()
    print("[HB] KOOPMAN DONE", flush=True)
    return payload
