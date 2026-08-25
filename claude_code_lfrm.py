"""
LFRM -- Liquid Fuzzy Rule Machine.

Runs LOCALLY (the Modal workspace is spend-limited). Reads sota_local_out/arrays.pkl
READ-ONLY and writes only under lfrm_out/. Touches nothing owned by another session.

--------------------------------------------------------------------------------
WHY THIS ARCHITECTURE AND NOT ANOTHER ANFIS
--------------------------------------------------------------------------------
Two measured facts drive every choice below.

FACT 1 -- the membership parameters in this repo are NOT IDENTIFIED. p, sigma,
gamma, beta drifted at most 0.014 from three different inits. The reason is
structural, not numerical: with a CONSTANT centre c, the map
    mu(z) = exp(-|(z-c)/w|^p)
followed by any downstream affine layer is a fixed reparametrisation, and the
affine layer can absorb it. The likelihood is genuinely flat. Training harder,
or adding more memberships, cannot fix a flat direction.

    => FIX: make the membership SHAPE a function of the day's market state.
       c(s_t) = c0 + A.s_t ,  w(s_t) = softplus(w0 + B.s_t)
       Now the transformation is DIFFERENT EVERY DAY. No fixed downstream layer
       can undo a non-stationary reparametrisation, so the nonlinearity becomes
       identified. This also injects genuinely NEW information (the regime)
       without adding a single per-asset feature, which is the only degree of
       freedom left under the PI's constraint of ret14/ret28/std63 and nothing else.

FACT 2 -- SIX independent confirmations of collapsed mixing on this dataset:
asset attention 95.7%, feature 98.7%, time 98.3%, Spearman graph edges 99.8%,
MoE gating 96.5%, and ePL (hard, non-differentiable) converging to ONE rule.
Every one of those is a NORMALISED mixture -- a softmax, or ANFIS's own
firing-strength normalisation w_r / sum_r w_r. Normalised mixtures on ~630
effectively independent samples collapse onto one component.

    => FIX: DO NOT NORMALISE ACROSS RULES. Each rule stays an independent
       RANKING channel, standardised cross-sectionally on its own, and the
       channels are mixed additively with state-dependent weights. A rule that
       fires weakly but everywhere still contributes ranking information instead
       of being crushed competing for one softmax mass. This is the single
       largest departure from vanilla ANFIS and it is motivated by our own
       evidence, not by taste.

--------------------------------------------------------------------------------
THE STACK
--------------------------------------------------------------------------------
  s_t      10-dim per-DATE market state, strictly causal. Vol level, cross-sectional
           feature co-movement and shape, universe breadth, trailing market return,
           trailing market vol, market drawdown. Standardised with an EXPANDING
           causal median/MAD -- date t uses only dates <= t.

  L1       liquid memberships. 3 features x 3 memberships. c and w affine in s_t,
           p per atom (state-independent -- a state-dependent exponent is not
           identifiable either and would reintroduce fact 1).

  L2       R=8 sparse conjunctions. log a_r = sum_atoms g[r,atom] * log mu[atom],
           g = sigmoid(gate) in (0,1): a WEIGHTED product t-norm, i.e. fuzzy AND
           with learnable, partially-satisfied antecedents. Log space is both
           numerically necessary and makes each rule a weighted geometric mean.

  L3       per-rule cross-sectional standardisation (replaces ANFIS normalisation).

  L4       liquid rule salience beta_r(s_t) = beta0_r + C_r.s_t, plus a Sugeno/TSK
           consequent gated by the rule's own firing. The TSK term multiplies
           firing by raw channels, so the model is NOT reducible to a linear
           function of the memberships -- if it were, the rules would be redundant.

  L5       anti-collapse: Bhattacharyya repulsion between memberships of the same
           feature (Fuzzformer), plus rule decorrelation. ePL died by converging to
           one rule; these two terms are the differentiable prophylaxis.

  L6       rule birth/death by utility (ePL, softened): at two epoch milestones the
           lowest-utility rules have their gate/beta/C re-initialised. Reported as
           a count so we can see whether it ever fires.

  L7       objective: SET-LEVEL LOG-WEALTH, 'rel' variant, the measured winner
           (+0.26 over LambdaRank; market term INSIDE the log), + RANK_AUX
           LambdaRank to keep gradients dense early.

REJECTED ON EVIDENCE, not on taste: signal decomposition (CEEMDAN/EMD/VMD/Takens).
Tan et al. (2011) Eq. 4.6 feeds ANFIS gradients of a cycle whose momentum and MA
periods were tuned on the FULL sample (their Fig. 3.6 annotates the trades on the
full-sample chart). Any decomposition fitted on the whole series contaminates every
training day. Refitting it inside each walk-forward fold costs more than the rest of
the model. Out.

--------------------------------------------------------------------------------
PROTOCOL -- frozen, copied verbatim from sota_pipeline.py
--------------------------------------------------------------------------------
  universe   point-in-time top-50 by mcap, stables + std63<0.002 peg guard
  features   ret14, ret28, std63. Nothing else.
  selection  top-5, EQUAL WEIGHT, hold 1 day, 10 bps/side
  book       DAILY, h=1. FWD_B=FWD[1]. The training label uses h=LABEL_H in a
             SEPARATE array (FWD_L); embargo 5 > 3 so no label bleeds into test.
             A previous session compounded 3-day returns daily and printed
             11,000,000x -- that is why the two arrays are never the same object.
  folds      purged walk-forward, burn 1456, retrain 182, embargo 5, holdout 260
  seeds      6 shared seeds, shared folds, across ALL arms -> paired deltas
  stats      paired stationary block bootstrap, 10k resamples, mean block 40 days

--------------------------------------------------------------------------------
PRE-REGISTERED, WRITTEN BEFORE THE FIRST RUN
--------------------------------------------------------------------------------
The paired block-bootstrap SE on net Sharpe here is ~0.16, so a delta only counts
as RESOLVED at >= +0.32 (2 SE) with a CI excluding 0. Anything smaller is reported
as not resolvable, never as a win.

PRIMARY (mechanism, not P&L): DOES THE MEMBERSHIP MOVE?
    drift_c = mean_atoms std_dates( c(s_t) ),  reported against mean(w).
    If drift_c / mean(w) < 0.05 the liquidity is DEAD and the whole idea is
    refuted in one run regardless of what the Sharpe does. Same for drift_beta.

SECONDARY: arm `lfrm` minus arm `static` in net Sharpe. `static` is the IDENTICAL
    network with A=B=C frozen at zero -- it isolates exactly the liquidity
    mechanism and nothing else.

TERTIARY: net Sharpe vs the MWG hand rule on the same grid.

ALSO REPORTED WHATEVER HAPPENS: rho(score, MWG). An arm that merely re-derives
the hand rule is not new information even if its Sharpe matches.
"""
from __future__ import annotations

import json
import math
import os
import pickle
import sys
import time as _t
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parent
OUT = Path(os.environ.get("LFRM_OUT", REPO / "lfrm_out"))
CACHE = Path(os.environ.get("LFRM_ARRAYS", REPO / "sota_local_out" / "arrays.pkl"))
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(int(os.environ.get("LFRM_THREADS", "4")))

# ---- protocol (frozen) -----------------------------------------------------
TOP_K, COST_BPS = 5, 10.0
BURN, RETRAIN, EMBARGO, HOLD = 1456, 182, 5, 260
SEEDS = (42, 43, 44, 45, 46, 47)
SOFT_TAU, RANK_AUX = 0.35, 0.2
NEG = -1e9

# ---- model -----------------------------------------------------------------
NF, NMEMB, NRULE, NS = 3, 3, 8, 10
EPOCHS, LR, WD, CLIP, BATCH, PATIENCE = 50, 3e-3, 1e-4, 1.0, 128, 12
TGT_REP, TGT_DEC, TGT_SP = 0.10, 0.10, 0.05     # share of the rank term, auto-calibrated
TARGET_ATOMS = 3.0                              # desired antecedents per rule, of NF*NMEMB
REBIRTH_FRAC = 0.25                             # bottom quartile of rules by utility


def _inv_softplus(y):
    return float(math.log(math.expm1(y)))


ARMS = {
    #                     liquid  tsk  label_h  rebirth
    "lfrm":        dict(liquid=1, tsk=1, label_h=3, rebirth=1),
    "static":      dict(liquid=0, tsk=1, label_h=3, rebirth=1),   # A=B=C frozen at 0
    "lfrm_h1":     dict(liquid=1, tsk=1, label_h=1, rebirth=1),
    "lfrm_notsk":  dict(liquid=1, tsk=0, label_h=3, rebirth=1),
}


# ============================================================================
# MARKET STATE  -- per DATE, strictly causal
# ============================================================================
def build_state(A):
    """s_t from information available AT date t.

    Everything here is either a scale-invariant statistic of the cross-section at t
    (so it survives the per-date standardisation already baked into X) or a function
    of returns REALISED on or before t. RU[1][d] is the FORWARD return d -> d+1, so
    the return realised INTO date d is RU[1][d-1]; that shift is the whole causality
    argument for channels 7-9 and it is done once, explicitly, below.
    """
    D, NMAX = A["D"], A["NMAX"]
    X, V = A["X"], A["VALID"]
    z14, z28, zsd = X[:, :, 0], X[:, :, 2], X[:, :, 4]
    S = np.zeros((D, NS), np.float64)

    def _cc(u, w):
        return float(np.corrcoef(u, w)[0, 1]) if u.std() > 1e-9 and w.std() > 1e-9 else 0.0

    def _sk(u):
        s = u.std()
        return float(((u - u.mean()) ** 3).mean() / s ** 3) if s > 1e-9 else 0.0

    for d in range(D):
        v = V[d]
        a = z14[d][v].astype(np.float64)
        b = z28[d][v].astype(np.float64)
        c = zsd[d][v].astype(np.float64)
        S[d, 0] = math.log(max(float(A["VOLLEV"][d]), 1e-6))   # cross-sectional vol level
        S[d, 1] = _cc(a, b)                                    # are the two horizons aligned
        S[d, 2] = _cc(a, c)                                    # is momentum riding vol
        S[d, 3] = _cc(b, c)
        S[d, 4] = _sk(a)                                       # broad rally vs a few rippers
        S[d, 5] = _sk(c)
        S[d, 6] = float(v.sum()) / NMAX                        # universe breadth

    r_in = np.concatenate([[0.0], A["RU"][1].astype(np.float64)[:-1]])   # realised d-1 -> d
    eq = np.cumprod(1.0 + r_in)
    S[:, 7] = pd.Series(r_in).rolling(5, min_periods=1).sum().to_numpy()
    S[:, 8] = pd.Series(r_in).rolling(21, min_periods=2).std().fillna(0.0).to_numpy()
    S[:, 9] = 1.0 - eq / np.maximum.accumulate(eq)                       # market drawdown

    # expanding causal median/MAD. min_periods=1, so date t uses dates <= t and
    # nothing else. Noisy for the first weeks; those dates sit 1456 days before the
    # first test date, so the noise never reaches a scored day.
    Sz = np.zeros_like(S)
    for k in range(NS):
        s = pd.Series(S[:, k])
        med = s.expanding(min_periods=1).median().to_numpy()
        mad = (s - pd.Series(med)).abs().expanding(min_periods=1).median().to_numpy() * 1.4826
        Sz[:, k] = np.clip((S[:, k] - med) / np.maximum(mad, 1e-3), -4.0, 4.0)
    return Sz.astype(np.float32)


# ============================================================================
# MODEL
# ============================================================================
class LiquidMembership(nn.Module):
    """L1. Membership centres and widths are affine in the day's market state.

    A and B are initialised at EXACTLY ZERO, i.e. at the static solution. Gradients
    still flow into them (dL/dA = dL/dc . s_t, and dL/dc is non-zero because c enters
    mu), so the model must actively DISCOVER that state-dependence pays. That is the
    strongest falsification design available: if A stays at zero, the gradient never
    wanted it there.
    """

    def __init__(self, nf=NF, nm=NMEMB, ns=NS, liquid=True):
        super().__init__()
        self.nf, self.nm = nf, nm
        # start SEPARATED, so repulsion has something to preserve rather than repair
        self.c0 = nn.Parameter(torch.linspace(-1.2, 1.2, nm).repeat(nf))
        self.w0 = nn.Parameter(torch.full((nf * nm,), _inv_softplus(0.9)))
        self.p0 = nn.Parameter(torch.full((nf * nm,), _inv_softplus(1.0)))   # p = 1+sp -> 2
        self.A = nn.Parameter(torch.zeros(ns, nf * nm))
        self.B = nn.Parameter(torch.zeros(ns, nf * nm))
        if not liquid:
            self.A.requires_grad_(False)
            self.B.requires_grad_(False)

    def cw(self, s):
        c = self.c0 + s @ self.A
        w = F.softplus(self.w0 + s @ self.B) + 0.05
        return c, w

    def pnorm(self):
        return 1.0 + F.softplus(self.p0)

    def forward(self, z, s):
        """z (B,N,F) -> LOG memberships (B,N,F*M), atom index = f*M + m."""
        c, w = self.cw(s)                                   # (B, F*M)
        p = self.pnorm()                                    # (F*M,)
        B_, N, nf = z.shape
        zz = z.unsqueeze(-1).expand(B_, N, nf, self.nm).reshape(B_, N, nf * self.nm)
        u = (zz - c.unsqueeze(1)) / w.unsqueeze(1)
        # |u|^p via exp(p log|u|): a direct ** with a learned non-integer exponent
        # has an infinite derivative at u=0 and poisons the first backward pass.
        d = torch.exp(p * torch.log(u.abs() + 1e-6)).clamp(max=40.0)
        return -d


class LFRM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.mb = LiquidMembership(liquid=bool(cfg["liquid"]))
        nat = NF * NMEMB
        # gate logits ~ -0.5 -> sigmoid ~0.38, i.e. rules start as soft partial
        # conjunctions over about a third of the atoms.
        self.gate = nn.Parameter(torch.randn(NRULE, nat) * 0.5 - 0.5)
        self.beta0 = nn.Parameter(torch.randn(NRULE) * 0.5)   # break rule symmetry at step 0
        self.C = nn.Parameter(torch.zeros(NS, NRULE))
        self.v = nn.Parameter(torch.randn(NRULE, 2 * NF) * 0.1)
        self.a_rule = nn.Parameter(torch.tensor(1.0))
        self.a_tsk = nn.Parameter(torch.tensor(0.1))
        if not cfg["liquid"]:
            self.C.requires_grad_(False)
        self.last = {}

    def rules(self, X, S, V):
        z = X[:, :, [0, 2, 4]]                       # cross-sectional z of the 3 features
        lm = self.mb(z, S)                           # (B,N,ATOM) log mu <= 0
        g = torch.sigmoid(self.gate)                 # (R,ATOM)
        la = lm @ g.t()                              # weighted product t-norm, log space
        vf = V.unsqueeze(-1).to(la.dtype)
        n = vf.sum(1, keepdim=True).clamp_min(1.0)
        mu = (la * vf).sum(1, keepdim=True) / n
        sd = ((((la - mu) * vf) ** 2).sum(1, keepdim=True) / n).clamp_min(1e-8).sqrt()
        return ((la - mu) / sd) * vf                 # (B,N,R), per-rule, per-date

    def forward(self, X, S, V, collect=False):
        h = self.rules(X, S, V)
        beta = self.beta0 + S @ self.C               # (B,R) liquid rule salience
        sc = self.a_rule * (h * beta.unsqueeze(1)).sum(-1)
        if self.cfg["tsk"]:
            # Sugeno consequent GATED BY FIRING: firing x raw channels is a genuine
            # multiplicative interaction, which is what stops the whole network from
            # collapsing to a linear function of the memberships (in which case the
            # rules would carry no information the atoms did not already carry).
            sc = sc + self.a_tsk * torch.einsum(
                "bnr,bnc,rc->bn", h, X[:, :, :6], self.v)
        if collect:
            with torch.no_grad():
                c, w = self.mb.cw(S)
                self.last = {
                    "c": c.detach(), "w": w.detach(), "beta": beta.detach(),
                    "h": h.detach(), "g": torch.sigmoid(self.gate).detach(),
                    "p": self.mb.pnorm().detach()}
        return sc.masked_fill(~V, NEG)

    @torch.no_grad()
    def utility(self, X, S, V):
        """ePL utility index, softened: a rule is useful if it BOTH carries weight
        and disperses the cross-section. A rule with a large beta but a flat h ranks
        nothing."""
        h = self.rules(X, S, V)
        beta = self.beta0 + S @ self.C
        return (beta.abs().mean(0) * h.std(dim=(0, 1))).cpu().numpy()

    @torch.no_grad()
    def rebirth(self, X, S, V, gen):
        u = self.utility(X, S, V)
        k = max(1, int(round(REBIRTH_FRAC * NRULE)))
        dead = np.argsort(u)[:k]
        for r in dead:
            self.gate[r] = torch.randn(NF * NMEMB, generator=gen) * 0.5 - 0.5
            self.beta0[r] = torch.randn(1, generator=gen).item() * 0.5
            self.C[:, r] = 0.0
            self.v[r] = torch.randn(2 * NF, generator=gen) * 0.1
        return len(dead)


# ============================================================================
# LOSSES  -- lambdarank and soft_topk_w are verbatim from sota_pipeline.py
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


def repulsion(c, w):
    """Bhattacharyya overlap between memberships OF THE SAME FEATURE, Gaussian form.
    Without it every membership slides onto the same shape and the rule layer sees
    NMEMB copies of one atom -- the differentiable version of ePL's one-rule death."""
    B = c.shape[0]
    c = c.view(B, NF, NMEMB)
    w = w.view(B, NF, NMEMB)
    tot, cnt = c.sum() * 0.0, 0
    for i in range(NMEMB):
        for j in range(i + 1, NMEMB):
            s2 = w[:, :, i] ** 2 + w[:, :, j] ** 2
            bc = torch.sqrt((2.0 * w[:, :, i] * w[:, :, j] / s2).clamp_min(1e-9)) * \
                torch.exp(-((c[:, :, i] - c[:, :, j]) ** 2) / (4.0 * s2))
            tot = tot + bc.mean()
            cnt += 1
    return tot / max(cnt, 1)


def decorrelate(h, V):
    """h is already zero-mean unit-variance per date over valid assets, so the
    Gram matrix over assets IS the rule-rule correlation matrix."""
    n = V.unsqueeze(-1).to(h.dtype).sum(1, keepdim=True).clamp_min(1.0)
    G = torch.einsum("bnr,bns->brs", h, h) / n
    off = G - torch.diag_embed(torch.diagonal(G, dim1=1, dim2=2))
    return (off ** 2).sum((1, 2)).mean() / max(NRULE * (NRULE - 1), 1)


# ============================================================================
# STATS
# ============================================================================
def block_boot(x, y, B=10000, L=40, seed=0):
    """Paired stationary block bootstrap on the DIFFERENCE of net Sharpe."""
    rng = np.random.default_rng(seed)
    n = len(x)
    d = []
    for _ in range(B):
        o = []
        while len(o) < n:
            st = rng.integers(0, n)
            ln = max(1, int(rng.geometric(1.0 / L)))
            o.extend(((st + np.arange(ln)) % n).tolist())
        o = np.asarray(o[:n])
        a, b = x[o], y[o]
        sa = a.mean() / a.std(ddof=1) if a.std(ddof=1) > 0 else 0.0
        sb = b.mean() / b.std(ddof=1) if b.std(ddof=1) > 0 else 0.0
        d.append(sa - sb)
    d = np.asarray(d)
    return float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975)), float((d > 0).mean())


# ============================================================================
# DATA / CONTEXT
# ============================================================================
_CTX = {}


def ctx():
    if _CTX:
        return _CTX
    t0 = _t.time()
    with open(CACHE, "rb") as fh:
        A = pickle.load(fh)
    S = build_state(A)
    D, NMAX = A["D"], A["NMAX"]
    print(f"[HB] arrays D={D} NMAX={NMAX} {A['dates'][0].date()} -> {A['dates'][-1].date()} "
          f"| state {S.shape} | {_t.time()-t0:.0f}s", flush=True)
    _CTX.update(A=A, S=S, D=D, NMAX=NMAX, dates=A["dates"], VALID=A["VALID"],
                SYM=A["SYM"], MWG=A["MWG"], FWD_B=A["FWD"][1].astype(np.float64))
    _CTX["Xt"] = torch.from_numpy(A["X"])
    _CTX["St"] = torch.from_numpy(S)
    _CTX["Vt"] = torch.from_numpy(A["VALID"])
    folds, t = [], BURN
    while t + EMBARGO < D:
        te = min(t + RETRAIN, D)
        folds.append((t, t + EMBARGO, te))
        t = te
    _CTX["folds"] = folds
    print(f"[HB] {len(folds)} purged walk-forward folds, OOS days {D-BURN}", flush=True)
    return _CTX


# ============================================================================
# TRAIN
# ============================================================================
def train_arm(name, cfg, seeds=SEEDS, n_ep=EPOCHS, max_folds=None):
    c = ctx()
    A, D, NMAX = c["A"], c["D"], c["NMAX"]
    Xt, St, Vt, VALID, FWD_B = c["Xt"], c["St"], c["Vt"], c["VALID"], c["FWD_B"]
    h = int(cfg["label_h"])
    Ft = torch.from_numpy(A["FWD"][h])                       # LABEL horizon
    Ut = torch.from_numpy(A["RU"][h])
    Rt = torch.from_numpy(A["REL"][h])
    Gt = torch.from_numpy(((2.0 ** A["REL"][h] - 1.0) * VALID).astype(np.float32))
    folds = c["folds"] if max_folds is None else c["folds"][:max_folds]
    nprm = sum(p.numel() for p in LFRM(cfg).parameters())
    print(f"[HB] ===== ARM {name} ===== cfg={cfg} params={nprm:,} "
          f"folds={len(folds)} seeds={len(seeds)} epochs={n_ep}", flush=True)

    def holdout_logwealth(sc, idx):
        return float(np.mean([np.log1p(max(float(np.mean(
            FWD_B[d][np.argsort(-np.where(VALID[d], sc[j], -1e9))[:TOP_K]])), -0.95))
            for j, d in enumerate(idx)]))

    @torch.no_grad()
    def score_idx(m, idx):
        m.eval()
        if len(idx) == 0:
            return np.zeros((0, NMAX), np.float32)
        o = []
        for i in range(0, len(idx), 256):
            k = idx[i:i + 256]
            o.append(m(Xt[k], St[k], Vt[k]).numpy())
        return np.concatenate(o)

    def train_one(tr, ho, seed):
        torch.manual_seed(seed)
        gen = torch.Generator().manual_seed(seed + 991)
        rng = np.random.default_rng(seed)
        m = LFRM(cfg)
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],
                                lr=LR, weight_decay=WD)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep, eta_min=LR / 20)
        nb = max(1, len(tr) // BATCH)
        lam = None
        cal = []
        best, bad, nreb = -1e9, 0, 0
        bsd = {k: v.detach().clone() for k, v in m.state_dict().items()}
        hot = torch.from_numpy(ho)
        mile = {max(1, n_ep // 3), max(2, 2 * n_ep // 3)} if cfg["rebirth"] else set()

        for ep in range(n_ep):
            if ep in mile:
                nreb += m.rebirth(Xt[hot], St[hot], Vt[hot], gen)
            m.train()
            for _ in range(nb):
                b = rng.choice(tr, size=min(BATCH, len(tr)), replace=False)
                bi = torch.from_numpy(np.asarray(b))
                opt.zero_grad()
                s = m(Xt[bi], St[bi], Vt[bi])
                l_lam = lambdarank(s, Gt[bi], Rt[bi], Vt[bi])
                # SET-LEVEL LOG-WEALTH, 'rel': the market term sits INSIDE the log,
                # which is what made v5 the best weekly arm (+0.101 over MWG).
                w = soft_topk_w(s, Vt[bi])
                rp = (w * Ft[bi] * Vt[bi].to(w.dtype)).sum(1)
                l_gro = -torch.log1p((rp - Ut[bi]).clamp(-0.95, 10.0)).mean()
                cc_, ww_ = m.mb.cw(St[bi])
                l_rep = repulsion(cc_, ww_)
                l_dec = decorrelate(m.rules(Xt[bi], St[bi], Vt[bi]), Vt[bi])
                l_sp = (torch.sigmoid(m.gate).sum(1).mean() - TARGET_ATOMS).clamp_min(0.0)
                loss = l_gro + RANK_AUX * l_lam
                if lam is None:
                    # lambdas are NOT hand-picked: calibrated on the first 5 batches so
                    # each regulariser is a pre-registered SHARE of the rank term. The
                    # rank term is the calibration base because the growth loss is ~1e-3
                    # and would blow the ratios up.
                    cal.append((float((RANK_AUX * l_lam).detach()), float(l_rep.detach()),
                                float(l_dec.detach()), float(l_sp.detach())))
                    if len(cal) >= 5:
                        a = np.array(cal)
                        base = max(a[:, 0].mean(), 1e-9)
                        lam = [float(np.clip(t_ * base / max(a[:, i + 1].mean(), 1e-9),
                                             1e-4, 1e4))
                               for i, t_ in enumerate((TGT_REP, TGT_DEC, TGT_SP))]
                else:
                    loss = loss + lam[0] * l_rep + lam[1] * l_dec + lam[2] * l_sp
                if torch.isfinite(loss) and loss.requires_grad:
                    loss.backward()
                    nn.utils.clip_grad_norm_(m.parameters(), CLIP)
                    opt.step()
            sch.step()
            v = holdout_logwealth(score_idx(m, ho), ho)
            if v > best:
                best, bad = v, 0
                bsd = {k: t_.detach().clone() for k, t_ in m.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
        m.load_state_dict(bsd)
        return m, best, nreb

    sc = {}
    dg = dict(hold=[], drift_c=[], drift_beta=[], mean_w=[], abs_beta0=[],
              nA=[], nB=[], nC=[], atoms=[], p_feat=[], util_gini=[], nreb=[])
    for fi, (a1, b0, b1) in enumerate(folds):
        t0 = _t.time()
        ta = np.arange(0, a1)
        ho, tr = ta[-HOLD:], ta[:-HOLD - EMBARGO]
        te = np.arange(b0, b1)
        if len(tr) < 300 or len(te) == 0:
            continue
        rk = []
        for sd_ in seeds:
            m, bv, nreb = train_one(tr, ho, sd_)
            dg["hold"].append(bv)
            dg["nreb"].append(nreb)
            o = score_idx(m, te)
            r = np.full_like(o, np.nan, dtype=np.float64)
            for j, d in enumerate(te):
                v = VALID[d]
                r[j, v] = pd.Series(o[j, v]).rank(pct=True).to_numpy()
            rk.append(r)
            # ---- PRE-REGISTERED DIAGNOSTIC: does the membership actually move? ----
            with torch.no_grad():
                m.eval()
                hh = torch.from_numpy(ho)
                m(Xt[hh], St[hh], Vt[hh], collect=True)
                L = m.last
                dg["drift_c"].append(float(L["c"].std(0).mean()))
                dg["mean_w"].append(float(L["w"].mean()))
                dg["drift_beta"].append(float(L["beta"].std(0).mean()))
                dg["abs_beta0"].append(float(m.beta0.abs().mean()))
                dg["nA"].append(float(m.mb.A.norm()))
                dg["nB"].append(float(m.mb.B.norm()))
                dg["nC"].append(float(m.C.norm()))
                dg["atoms"].append(float(L["g"].sum(1).mean()))
                dg["p_feat"].append(L["p"].view(NF, NMEMB).mean(1).tolist())
                u = np.sort(m.utility(Xt[hh], St[hh], Vt[hh]))
                u = u / max(u.sum(), 1e-9)
                dg["util_gini"].append(float(
                    (2 * np.arange(1, NRULE + 1) - NRULE - 1) @ u / NRULE))
        with warnings.catch_warnings():          # padded columns are all-NaN by design
            warnings.simplefilter("ignore", category=RuntimeWarning)
            av = np.nanmean(np.stack(rk), 0)
        for j, d in enumerate(te):
            sc[d] = av[j]
        print(f"[HB] {name} fold {fi:2d}/{len(folds)} hold={np.mean(dg['hold'][-len(seeds):]):+.5f} "
              f"driftC={np.mean(dg['drift_c'][-len(seeds):]):.4f} "
              f"w={np.mean(dg['mean_w'][-len(seeds):]):.3f} "
              f"|A|={np.mean(dg['nA'][-len(seeds):]):.3f} "
              f"atoms={np.mean(dg['atoms'][-len(seeds):]):.2f} "
              f"reb={np.mean(dg['nreb'][-len(seeds):]):.1f} {_t.time()-t0:.0f}s", flush=True)

    DG = {k: (np.asarray(v, float).mean(0).tolist() if len(v) and isinstance(v[0], list)
              else (float(np.nanmean(v)) if len(v) else None)) for k, v in dg.items()}
    DG["n_params"] = nprm
    DG["cfg"] = cfg
    rows = []
    for d in sorted(sc):
        v = c["VALID"][d]
        rows.append(pd.DataFrame({"date": c["dates"][d], "symbol": c["SYM"][d][v],
                                  "score": sc[d][v], "mwg": c["MWG"][d][v],
                                  "fwd1": FWD_B[d][v]}))
    pd.concat(rows, ignore_index=True).to_parquet(OUT / f"lfrm_{name}_scores.parquet",
                                                  index=False)
    (OUT / f"lfrm_diag_{name}.json").write_text(json.dumps(DG, indent=2, default=str))
    print(f"[HB] {name} written, {len(sc)} scored dates", flush=True)
    return sc, DG


def load_scores(path):
    c = ctx()
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"], utc=True)
    pos = {d: j for j, d in enumerate(c["dates"])}
    got = {}
    for dt, g in df.groupby("date", sort=True):
        j = pos.get(dt)
        if j is None or int(c["VALID"][j].sum()) != len(g):
            continue
        row = np.full(c["NMAX"], np.nan)
        row[c["VALID"][j]] = g["score"].to_numpy()
        got[j] = row
    return got


# ============================================================================
# BACKTEST  -- verbatim protocol: top-5 equal weight, hold 1 day, 10 bps/side
# ============================================================================
def make_book(oos, py, yrs):
    c = ctx()
    VALID, SYM, FWD_B, NMAX = c["VALID"], c["SYM"], c["FWD_B"], c["NMAX"]

    def book(get, hyst=0.0):
        gr, to = [], []
        prev, prev_i = set(), None
        for d in oos:
            v = VALID[d]
            s = np.where(v, np.nan_to_num(get(d), nan=-1e9), -1e9)
            if hyst > 0.0 and prev_i is not None:
                # an incumbent survives unless a challenger beats it by `hyst` ranks.
                # measured on MWG: turnover 0.42 -> 0.24, 319x -> 486x.
                bump = np.zeros_like(s)
                keep = np.array([i for i in prev_i if v[i]], dtype=int)
                if len(keep):
                    bump[keep] = hyst
                s = s + bump
            tp = np.argsort(-s)[:TOP_K]
            gr.append(float(np.mean(FWD_B[d][tp])))
            sy = set(SYM[d][tp])
            to.append(len(sy ^ prev) / max(len(sy), 1))
            prev, prev_i = sy, tp
        gr = np.asarray(gr)
        net = gr - np.asarray(to) * COST_BPS / 1e4
        eq = np.cumprod(1 + net)
        dd = 1 - eq / np.maximum.accumulate(eq)
        return {"net_sharpe": float(net.mean() * py / (net.std(ddof=1) * np.sqrt(py))),
                "gross_sharpe": float(gr.mean() * py / (gr.std(ddof=1) * np.sqrt(py))),
                "net_cagr": float(eq[-1] ** (1 / yrs) - 1), "max_dd": float(dd.max()),
                "turnover": float(np.mean(to)), "mult": float(eq[-1]),
                "_eq": eq, "_net": net}
    return book


def aggregate(arms=None, plot=True):
    c = ctx()
    dates, VALID, MWG, NMAX = c["dates"], c["VALID"], c["MWG"], c["NMAX"]
    SC, DG = {}, {}
    for f in sorted(OUT.glob("lfrm_*_scores.parquet")):
        nm = f.name[len("lfrm_"):-len("_scores.parquet")]
        if arms and nm not in arms:
            continue
        g = load_scores(f)
        if g:
            SC[nm] = g
            dj = OUT / f"lfrm_diag_{nm}.json"
            DG[nm] = json.loads(dj.read_text()) if dj.exists() else {}
    if not SC:
        raise SystemExit("no arms found in " + str(OUT))
    order = [a for a in ("lfrm", "static", "lfrm_h1", "lfrm_notsk") if a in SC]
    order += [a for a in SC if a not in order]

    oos = sorted(set.intersection(*[set(v) for v in SC.values()]))
    yrs = (dates[oos[-1]] - dates[oos[0]]).days / 365.0
    py = len(oos) / yrs
    book = make_book(oos, py, yrs)
    rng = np.random.default_rng(7)

    RES = {nm: book(lambda d, n=nm: SC[n][d]) for nm in order}
    RES["MWG rule"] = book(lambda d: MWG[d])
    RES["MWG+hyst"] = book(lambda d: MWG[d], hyst=0.05)
    RES["RANDOM"] = book(lambda d: rng.random(NMAX))
    for nm in order:
        RES[nm + "+hyst"] = book(lambda d, n=nm: SC[n][d], hyst=0.05)

    print(f"\n[HB] OOS {dates[oos[0]].date()} -> {dates[oos[-1]].date()} "
          f"| {len(oos)} days | {yrs:.1f}y | {py:.0f} periods/yr\n", flush=True)
    print(f"{'arm':<16} {'netSh':>7} {'grossSh':>8} {'CAGR':>8} {'maxDD':>7} "
          f"{'turn':>6} {'mult':>10}")
    print("-" * 66)
    for k, v in RES.items():
        print(f"{k:<16} {v['net_sharpe']:>+7.3f} {v['gross_sharpe']:>+8.3f} "
              f"{v['net_cagr']:>+8.1%} {v['max_dd']:>7.1%} {v['turnover']:>6.2f} "
              f"{v['mult']:>10.4g}x")

    # ---- rho vs the hand rule: an arm that re-derives MWG is not new information
    RHO = {}
    for nm in order:
        rr = []
        for d in oos:
            v = VALID[d]
            a = pd.Series(SC[nm][d][v]).rank().to_numpy()
            b = pd.Series(MWG[d][v]).rank().to_numpy()
            if a.std() > 0 and b.std() > 0:
                rr.append(float(np.corrcoef(a, b)[0, 1]))
        RHO[nm] = float(np.mean(rr)) if rr else float("nan")
    print("\n[HB] rho(score, MWG) per date, mean: "
          + "  ".join(f"{k}={v:+.3f}" for k, v in RHO.items()), flush=True)

    # ---- paired block bootstrap on the pre-registered contrasts
    print("\n[HB] paired stationary block bootstrap, 10k resamples, mean block 40d")
    print(f"{'contrast':<28} {'delta':>8} {'95% CI':>22} {'P(d>0)':>8}  verdict")
    print("-" * 82)
    BOOT = {}
    contrasts = []
    if "lfrm" in RES and "static" in RES:
        contrasts.append(("lfrm - static  (LIQUIDITY)", "lfrm", "static"))
    for nm in order:
        contrasts.append((f"{nm} - MWG", nm, "MWG rule"))
    if "lfrm" in RES and "lfrm_notsk" in RES:
        contrasts.append(("lfrm - notsk   (TSK term)", "lfrm", "lfrm_notsk"))
    for lab, a, b in contrasts:
        x, y = RES[a]["_net"], RES[b]["_net"]
        d = RES[a]["net_sharpe"] - RES[b]["net_sharpe"]
        lo, hi, p = block_boot(x, y)
        lo, hi = lo * np.sqrt(py), hi * np.sqrt(py)
        ok = "RESOLVED" if (d >= 0.32 and lo > 0) else (
            "resolved-negative" if (d <= -0.32 and hi < 0) else "NOT RESOLVABLE")
        print(f"{lab:<28} {d:>+8.3f} [{lo:>+8.3f},{hi:>+8.3f}] {p:>8.3f}  {ok}")
        BOOT[lab] = dict(delta=d, lo=lo, hi=hi, p=p, verdict=ok)

    # ---- PRE-REGISTERED PRIMARY: does the membership move?
    print("\n[HB] PRE-REGISTERED PRIMARY -- liquidity diagnostic")
    print(f"{'arm':<12} {'drift_c':>9} {'mean_w':>8} {'ratio':>7} {'drift_b':>9} "
          f"{'|b0|':>7} {'|A|':>7} {'|B|':>7} {'|C|':>7} {'atoms':>7}  verdict")
    print("-" * 100)
    for nm in order:
        d = DG.get(nm) or {}
        if not d:
            continue
        r = (d.get("drift_c") or 0.0) / max(d.get("mean_w") or 1e-9, 1e-9)
        rb = (d.get("drift_beta") or 0.0) / max(d.get("abs_beta0") or 1e-9, 1e-9)
        vd = "LIQUID" if r >= 0.05 else "DEAD"
        if not d.get("cfg", {}).get("liquid", 1):
            vd = "(control, frozen)"
        print(f"{nm:<12} {d.get('drift_c') or 0:>9.4f} {d.get('mean_w') or 0:>8.3f} "
              f"{r:>7.3f} {d.get('drift_beta') or 0:>9.4f} {d.get('abs_beta0') or 0:>7.3f} "
              f"{d.get('nA') or 0:>7.3f} {d.get('nB') or 0:>7.3f} {d.get('nC') or 0:>7.3f} "
              f"{d.get('atoms') or 0:>7.2f}  {vd}  (beta ratio {rb:.3f})")
        d["_ratio_c"], d["_ratio_beta"], d["_verdict"] = r, rb, vd
    for nm in order:
        d = DG.get(nm) or {}
        if d.get("p_feat"):
            print(f"[HB] {nm}: learned p per feature (ret14, ret28, std63) = "
                  + ", ".join(f"{x:.2f}" for x in d["p_feat"])
                  + f" | rule-utility gini {d.get('util_gini', float('nan')):.3f}"
                  + f" | rebirths/train {d.get('nreb', 0):.1f}")

    res = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
           for k, v in RES.items()}
    (OUT / "lfrm_result.json").write_text(json.dumps(
        {"oos_days": len(oos), "years": yrs,
         "start": str(dates[oos[0]].date()), "end": str(dates[oos[-1]].date()),
         "books": res, "rho_vs_mwg": RHO, "bootstrap": BOOT, "diag": DG},
        indent=2, default=str))
    if plot:
        make_plot(RES, order, dates, oos, py)
    return RES


# ============================================================================
# PLOT
# ============================================================================
def make_plot(RES, order, dates, oos, py):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    idx = pd.DatetimeIndex([dates[d] for d in oos])
    style = {"lfrm": ("#2563eb", "-", 2.0, "LFRM (liquid fuzzy rules)"),
             "static": ("#7c3aed", "--", 1.4, "LFRM static (A=B=C=0, control)"),
             "lfrm_h1": ("#0891b2", "-.", 1.3, "LFRM label h=1"),
             "lfrm_notsk": ("#059669", ":", 1.3, "LFRM no TSK"),
             "MWG rule": ("#111827", "-", 2.0, "MWG hand rule"),
             "RANDOM": ("#9ca3af", ":", 1.2, "random")}

    fig, ax = plt.subplots(3, 1, figsize=(13.5, 12.5), sharex=True,
                           gridspec_kw={"height_ratios": [3, 1.15, 1.15]})
    keys = order + ["MWG rule", "RANDOM"]
    for k in keys:
        if k not in RES:
            continue
        col, ls, lw, lab = style.get(k, ("#f59e0b", "-", 1.3, k))
        e = RES[k]["_eq"]
        ax[0].plot(idx, e, color=col, ls=ls, lw=lw,
                   label=f"{lab}  |  netSh {RES[k]['net_sharpe']:+.3f}  "
                         f"CAGR {RES[k]['net_cagr']:+.0%}  {e[-1]:,.0f}x")
        ax[1].fill_between(idx, 0, -(1 - e / np.maximum.accumulate(e)) * 100,
                           color=col, alpha=0.18 if k != "RANDOM" else 0.08)
        ax[1].plot(idx, -(1 - e / np.maximum.accumulate(e)) * 100,
                   color=col, ls=ls, lw=1.0)
        s = pd.Series(RES[k]["_net"], index=idx)
        rs = s.rolling(252).mean() / s.rolling(252).std() * np.sqrt(py)
        ax[2].plot(idx, rs, color=col, ls=ls, lw=lw * 0.8)

    ax[0].set_yscale("log")
    ax[0].yaxis.set_major_formatter(FuncFormatter(
        lambda v, _: (f"{v:,.0f}x" if v >= 1 else f"{v:.2g}x")))
    ax[0].set_ylabel("net equity, log scale (1x start)")
    ax[0].set_title("LFRM vs MWG — DAILY rebalance, top-5 equal weight, 10 bps/side\n"
                    f"purged walk-forward OOS {idx[0].date()} → {idx[-1].date()}  "
                    f"({len(oos)} days), 6 seeds, identical grid for every arm",
                    fontsize=12, loc="left")
    ax[0].legend(loc="upper left", fontsize=8.5, framealpha=0.92)
    ax[0].grid(alpha=0.25, which="both")
    ax[1].set_ylabel("drawdown %")
    ax[1].grid(alpha=0.25)
    ax[2].axhline(0, color="#111827", lw=0.8)
    ax[2].set_ylabel("rolling 252d net Sharpe")
    ax[2].grid(alpha=0.25)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    p = OUT / "lfrm_vs_mwg.png"
    fig.savefig(p, dpi=145, bbox_inches="tight")
    print(f"\n[HB] plot -> {p}", flush=True)
    return p


# ============================================================================
def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "agg"
    arg = sys.argv[2] if len(sys.argv) > 2 else ""
    t0 = _t.time()
    if cmd == "smoke":
        train_arm("smoke", dict(ARMS["lfrm"]), seeds=(42,), n_ep=4, max_folds=2)
    elif cmd == "train":
        for a in [x for x in arg.split(",") if x]:
            train_arm(a, dict(ARMS[a]))
    elif cmd == "agg":
        aggregate([x for x in arg.split(",") if x] or None)
    else:
        raise SystemExit(f"unknown command {cmd!r}")
    print(f"[HB] {cmd} finished in {_t.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
