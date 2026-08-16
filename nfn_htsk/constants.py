"""BTC-BEATER Phase 7.e — NFN-HTSK constants.

Four documented cures for the fuzzy-network curse-of-dimensionality pathology.
EVERYTHING else is imported from Phase 7 / Phase 7.c and asserted equal at import.
Frozen a priori. Zero search.
"""

from __future__ import annotations

import math

from nfn.constants import (
    FILM_HIDDEN,
    FILM_M_DIM,
    HORIZON,
    L1_LAMBDA,
    LISTWISE_COEF,
    LISTWISE_K,
    LOG_EPS,
    MEMBERSHIP_C_INIT,
    MEMBERSHIP_S_INIT,
    MEMBERSHIP_S_MIN,
    N_FEATURES,
    N_INIT_PRIMITIVES,
    N_MEMBERSHIPS,
    N_PRIMITIVES,
    N_RULES,
    NULL_FOLD_IDS,
    NULL_K_EXCEED,
    NULL_MAP_CONCURRENCY,
    NULL_REPLICATES,
    NULL_STOUFFER_Z,
    NULL_TRAIN_SEED,
    OVERLAP_DELTA,
    POS_WEIGHT_TOP,
    SEED_DISP_MAX,
    SEEDS,
    TAIL_IC_DELTA,
)
from nfn.constants_v1 import (
    ADAMW_LR,
    ADAMW_LR_MIN,
    ADAMW_WD,
    COLD_CONTROL_FOLDS,
    CRAFT_MEAN_EPOCH_MIN,
    ES_FLOOR_EPOCH,
    ES_PATIENCE,
    GRAD_CLIP,
    INNER_HOLDOUT_DATES,
    MAX_EPOCHS,
    N_BAG,
    PURGE_EXTRA,
    SWA_K,
    TRAILING_K,
    V0_SEED_DISPERSION,
)

# ---------------------------------------------------------------------------
# Pre-registered criteria — VERBATIM, frozen before any result exists.
# ---------------------------------------------------------------------------

PHASE7E_CRITERION = (
    "NFN-HTSK is LIVE if ALL of: (a) ensemble Δtail-IC(top-half) ≥ +0.010 AND Δoverlap ≥ +0.015 "
    "vs the frozen spread; (b) seed dispersion of tail-IC(top) ≤ 0.010; (c) vol-matched null "
    "passes. PATHOLOGY-CURED (separate, informational label) if mean best_epoch ≥ 8 AND "
    "dead-rule fraction < 0.20 AND seed dispersion ≤ 0.010 — i.e., the documented failure mode "
    "is demonstrably fixed, regardless of performance. If PATHOLOGY-CURED but not LIVE, the "
    "ledger records: 'the neuro-fuzzy family, built and trained exactly as the TSK literature "
    "prescribes, does not exceed the frozen spread on daily price/volume features. Model-side "
    "explanations for the daily ceiling are exhausted; hourly features remain the designated "
    "retry substrate for this identical pipeline.' If not PATHOLOGY-CURED, state which "
    "diagnostic failed. Nothing adopted. Mechanical, no post-hoc adjustment."
)

PHASE7E_LEDGER = (
    "the neuro-fuzzy family, built and trained exactly as the TSK literature prescribes, does "
    "not exceed the frozen spread on daily price/volume features. Model-side explanations for "
    "the daily ceiling are exhausted; hourly features remain the designated retry substrate for "
    "this identical pipeline."
)

PHASE7E_NULL_REGISTRATION = (
    "VOL-MATCHED NULL: folds {5,15,21,24} × 15 within-vol-quintile shuffles, fan-out with "
    "Modal .map (concurrency 40), seed-42 5-init bagged NFN-HTSK (cold per fold, all four cures "
    "active, FCM refit on the shuffled fold's own train window); house bias tolerance; "
    "skill = ≥3/4 above p95 OR Stouffer ≥ 3."
)

# Definitions pinned BEFORE results so the PATHOLOGY-CURED verdict is mechanical.
DEAD_RULE_DEFINITION = (
    "DEAD-RULE FRACTION (pre-registered definition): a rule is DEAD when its firing strength "
    "averaged over the evaluated samples is < 1e-4 — i.e. the rule is never activated by any "
    "sample. dead_rule_fraction = (# dead rules) / N_RULES, computed on the fold's inner-holdout "
    "rows at the selected epoch and averaged over (seed, fold, bag) cells. This is the "
    "literature's 'few rules activate' pathology. It is deliberately NOT the per-sample share of "
    "zeroed rules: HTSK-LN-ReLU zeroes roughly half the rules PER SAMPLE by construction (that "
    "is the cure working, not a defect), so the per-sample share is reported separately as "
    "'sample sparsity' and is never used in a verdict."
)

BEST_EPOCH_DEFINITION = (
    "MEAN BEST_EPOCH (pre-registered definition): the primary selected epoch (argmax of the "
    "3-epoch trailing-mean holdout tail-IC) per (seed, fold, bag) cell, averaged over bags "
    "first, then over seed×fold — identical statistic to the Phase 7.c craft label, and "
    "compared against the Phase 7 v0 best_epoch on the same definition."
)

FCM_TRAIN_ONLY_ASSERT = (
    "FCM STRICTLY TRAIN-ONLY: fuzzy c-means centers are fitted per fold on the inner-train rows "
    "only (the fold train window minus the last 120 dates of inner holdout minus the h+3 purge). "
    "The pipeline asserts max(clustering date) < fold.val_start AND max(clustering date) <= "
    "fold.train_end AND that no clustering row index belongs to the inner holdout or validation "
    "window. Violation raises; the run aborts."
)

# ---------------------------------------------------------------------------
# THE FOUR CURES — the only intentional changes vs Phase 7 / Phase 7.c.
# ---------------------------------------------------------------------------

# Cure 1 — HTSK initialization (Cui/Wu/Xu, arXiv 2102.04271).
# Membership widths scale with the dimensionality entering a rule so that the
# normalized firing strengths do not saturate: s_init = 1.0 · sqrt(d_eff).
HTSK_D_EFF = int(N_INIT_PRIMITIVES)  # primitives entering a rule at init
HTSK_S_INIT = float(MEMBERSHIP_S_INIT) * math.sqrt(float(HTSK_D_EFF))

# Cure 2 — LayerNorm across the rule dimension on the log-space firing vector,
# followed by ReLU (HTSK-LN-ReLU, IEEE TFS 9804236).
LN_ON_FIRING = True
LN_EPS = 1e-5
LN_ELEMENTWISE_AFFINE = True
RELU_ON_FIRING = True

# Cure 3 — DropRule (MBGD-RDA, arXiv 1903.10951). Train only, off at inference.
DROPRULE_P = 0.25

# Cure 4 — FCM rule initialization (FCM-RDpA). k = N_RULES clusters on the
# TRAIN-window feature matrix, strictly per fold, strictly train-only.
FCM_INIT = True
FCM_K = int(N_RULES)
FCM_M = 2.0
FCM_MAX_ITER = 100
FCM_TOL = 1e-5
FCM_MAX_ROWS = 20000  # deterministic subsample cap for the clustering fit
FCM_SEED = 42
# The frozen architecture carries a shared bank of J×K membership anchors, not
# per-rule Gaussians. FCM centers V[k=24, j=33] are mapped onto that bank by
# taking, per feature j, the K=3 empirical quantiles of the 24 cluster
# coordinates {V[:, j]} at FCM_QUANTILES — the data-driven replacement for the
# v0 anchors (-0.67, 0, +0.67), which are exactly the standard-normal quantiles
# at the same probabilities. Sorted ascending so low/mid/high semantics hold.
FCM_QUANTILES = (0.25, 0.50, 0.75)
# Cure 4 says "strictly train-only PER FOLD". The inherited 7.c warm-start also
# initialises c (from the previous fold's SWA weights), so leaving warm-start to
# win would fire FCM on fold 0 of 28 only and the cure would not be tested. The
# anchors are therefore re-applied on every fold on top of the warm state; all
# other warm parameters are preserved and the displacement is recorded per fold.
FCM_REANCHOR_EVERY_FOLD = True

CURES = (
    {
        "id": 1,
        "key": "HTSK_INIT",
        "name": "HTSK initialization",
        "source": "Cui/Wu/Xu, HTSK, arXiv 2102.04271",
        "phase7": f"s_init = {float(MEMBERSHIP_S_INIT)} (dimension-blind)",
        "phase7e": f"s_init = 1.0 · sqrt(d_eff={HTSK_D_EFF}) = {HTSK_S_INIT:.6f}",
    },
    {
        "id": 2,
        "key": "LN_RELU",
        "name": "LayerNorm + ReLU on firing",
        "source": "LayerNorm for TSK, IEEE TFS 9804236",
        "phase7": "r = exp(log_prim @ eᵀ) (raw product t-norm, unnormalized)",
        "phase7e": "r = ReLU(LayerNorm_rules(log_prim @ eᵀ)) before the weighted sum",
    },
    {
        "id": 3,
        "key": "DROPRULE",
        "name": "DropRule",
        "source": "MBGD-RDA, arXiv 1903.10951",
        "phase7": "none",
        "phase7e": f"inverted dropout p={DROPRULE_P} on the rule vector, train only",
    },
    {
        "id": 4,
        "key": "FCM_INIT",
        "name": "FCM rule initialization",
        "source": "FCM-RDpA clustering init",
        "phase7": f"membership centers fixed at {tuple(MEMBERSHIP_C_INIT)}",
        "phase7e": (
            f"centers from per-fold train-only fuzzy c-means, k={FCM_K}, m={FCM_M}; "
            "re-anchored on every fold over the warm-start state"
        ),
    },
)

CURE_KEYS = tuple(c["key"] for c in CURES)

# LayerNorm(elementwise_affine=True) over the R rule dimension adds 2·R params.
N_PARAMS_P7_V0 = 5488
N_PARAMS_EXPECTED = N_PARAMS_P7_V0 + 2 * int(N_RULES)  # 5488 + 48 = 5536

CACHE_VER = "p7ev2"
WORK_DIR = "/data/quant/btcb/phase7e"

# Pathology bars (informational label; the LIVE bars are the Phase-7 ones).
PATHOLOGY_MEAN_EPOCH_MIN = float(CRAFT_MEAN_EPOCH_MIN)  # 8.0
PATHOLOGY_DEAD_RULE_MAX = 0.20
PATHOLOGY_DISPERSION_MAX = float(SEED_DISP_MAX)  # 0.010
DEAD_RULE_EPS = 1e-4

# Phase 7 v0 recorded pathology (informational; re-read from the v0 json at run time).
V0_MEAN_BEST_EPOCH = 5.333333333333333

# ---------------------------------------------------------------------------
# Architecture / craft equality assert. Everything below MUST equal Phase 7
# (architecture) and Phase 7.c (craft). Only the four cures above may differ.
# ---------------------------------------------------------------------------

ARCH_FROZEN_P7 = {
    "N_FEATURES": 33,
    "N_MEMBERSHIPS": 3,
    "N_PRIMITIVES": 198,
    "N_RULES": 24,
    "N_INIT_PRIMITIVES": 3,
    "LOG_EPS": 1e-6,
    "L1_LAMBDA": 1e-3,
    "FILM_HIDDEN": 8,
    "FILM_M_DIM": 3,
    "POS_WEIGHT_TOP": 3.0,
    "LISTWISE_COEF": 0.3,
    "LISTWISE_K": 10,
    "MEMBERSHIP_C_INIT": (-0.67, 0.0, 0.67),
    "MEMBERSHIP_S_MIN": 0.2,
    "HORIZON": 14,
    "SEEDS": (42, 43, 44),
    "NULL_FOLD_IDS": (5, 15, 21, 24),
    "NULL_REPLICATES": 15,
    "NULL_K_EXCEED": 3,
    "NULL_STOUFFER_Z": 3.0,
    "NULL_TRAIN_SEED": 42,
    "TAIL_IC_DELTA": 0.010,
    "OVERLAP_DELTA": 0.015,
    "SEED_DISP_MAX": 0.010,
}

CRAFT_FROZEN_P7C = {
    "ADAMW_LR": 1e-4,
    "ADAMW_LR_MIN": 1e-5,
    "ADAMW_WD": 1e-4,
    "GRAD_CLIP": 1.0,
    "MAX_EPOCHS": 40,
    "ES_FLOOR_EPOCH": 10,
    "ES_PATIENCE": 8,
    "INNER_HOLDOUT_DATES": 120,
    "PURGE_EXTRA": 3,
    "N_BAG": 5,
    "TRAILING_K": 3,
    "SWA_K": 3,
    "COLD_CONTROL_FOLDS": (9, 18, 27),
}

# MEMBERSHIP_S_INIT and MEMBERSHIP_C_INIT are the two knobs cures 1 and 4 touch;
# they are asserted to still hold their Phase-7 values in the SOURCE module, so
# the diff is provably confined to nfn_htsk.
CURED_KNOBS_P7_SOURCE = {
    "MEMBERSHIP_S_INIT": 1.0,
    "MEMBERSHIP_C_INIT": (-0.67, 0.0, 0.67),
}


def _live_arch() -> dict:
    return {
        "N_FEATURES": int(N_FEATURES),
        "N_MEMBERSHIPS": int(N_MEMBERSHIPS),
        "N_PRIMITIVES": int(N_PRIMITIVES),
        "N_RULES": int(N_RULES),
        "N_INIT_PRIMITIVES": int(N_INIT_PRIMITIVES),
        "LOG_EPS": float(LOG_EPS),
        "L1_LAMBDA": float(L1_LAMBDA),
        "FILM_HIDDEN": int(FILM_HIDDEN),
        "FILM_M_DIM": int(FILM_M_DIM),
        "POS_WEIGHT_TOP": float(POS_WEIGHT_TOP),
        "LISTWISE_COEF": float(LISTWISE_COEF),
        "LISTWISE_K": int(LISTWISE_K),
        "MEMBERSHIP_C_INIT": tuple(float(x) for x in MEMBERSHIP_C_INIT),
        "MEMBERSHIP_S_MIN": float(MEMBERSHIP_S_MIN),
        "HORIZON": int(HORIZON),
        "SEEDS": tuple(int(s) for s in SEEDS),
        "NULL_FOLD_IDS": tuple(int(x) for x in NULL_FOLD_IDS),
        "NULL_REPLICATES": int(NULL_REPLICATES),
        "NULL_K_EXCEED": int(NULL_K_EXCEED),
        "NULL_STOUFFER_Z": float(NULL_STOUFFER_Z),
        "NULL_TRAIN_SEED": int(NULL_TRAIN_SEED),
        "TAIL_IC_DELTA": float(TAIL_IC_DELTA),
        "OVERLAP_DELTA": float(OVERLAP_DELTA),
        "SEED_DISP_MAX": float(SEED_DISP_MAX),
    }


def _live_craft() -> dict:
    return {
        "ADAMW_LR": float(ADAMW_LR),
        "ADAMW_LR_MIN": float(ADAMW_LR_MIN),
        "ADAMW_WD": float(ADAMW_WD),
        "GRAD_CLIP": float(GRAD_CLIP),
        "MAX_EPOCHS": int(MAX_EPOCHS),
        "ES_FLOOR_EPOCH": int(ES_FLOOR_EPOCH),
        "ES_PATIENCE": int(ES_PATIENCE),
        "INNER_HOLDOUT_DATES": int(INNER_HOLDOUT_DATES),
        "PURGE_EXTRA": int(PURGE_EXTRA),
        "N_BAG": int(N_BAG),
        "TRAILING_K": int(TRAILING_K),
        "SWA_K": int(SWA_K),
        "COLD_CONTROL_FOLDS": tuple(int(x) for x in COLD_CONTROL_FOLDS),
    }


def assert_only_four_cures() -> dict:
    """Everything except the four cures is byte-identical to Phase 7 / 7.c."""
    mismatches = []
    for label, frozen, live in (
        ("architecture", ARCH_FROZEN_P7, _live_arch()),
        ("craft", CRAFT_FROZEN_P7C, _live_craft()),
    ):
        for k, exp in frozen.items():
            got = live.get(k)
            if got != exp:
                mismatches.append({"scope": label, "key": k, "expected": exp, "got": got})
    src = {
        "MEMBERSHIP_S_INIT": float(MEMBERSHIP_S_INIT),
        "MEMBERSHIP_C_INIT": tuple(float(x) for x in MEMBERSHIP_C_INIT),
    }
    for k, exp in CURED_KNOBS_P7_SOURCE.items():
        if src.get(k) != exp:
            mismatches.append({"scope": "cured_knob_source", "key": k, "expected": exp, "got": src.get(k)})
    if mismatches:
        raise RuntimeError(f"Phase 7.e drifted beyond the four cures: {mismatches}")
    return {
        "passed": True,
        "n_arch_keys": len(ARCH_FROZEN_P7),
        "n_craft_keys": len(CRAFT_FROZEN_P7C),
        "cure_keys": list(CURE_KEYS),
        "n_params_expected": int(N_PARAMS_EXPECTED),
        "htsk_s_init": float(HTSK_S_INIT),
        "htsk_d_eff": int(HTSK_D_EFF),
        "droprule_p": float(DROPRULE_P),
        "fcm_k": int(FCM_K),
    }


assert HTSK_D_EFF == 3
assert abs(HTSK_S_INIT - math.sqrt(3.0)) < 1e-12
assert FCM_K == 24
assert N_PARAMS_EXPECTED == 5536
assert_only_four_cures()

__all__ = [
    "BEST_EPOCH_DEFINITION",
    "CURES",
    "DEAD_RULE_DEFINITION",
    "FCM_TRAIN_ONLY_ASSERT",
    "PHASE7E_CRITERION",
    "PHASE7E_LEDGER",
    "PHASE7E_NULL_REGISTRATION",
    "assert_only_four_cures",
]
