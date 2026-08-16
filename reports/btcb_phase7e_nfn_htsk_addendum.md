# BTC-BEATER Phase 7.e — NFN-HTSK addendum (freeze text, before results)

**BACKTEST AND ANALYSIS ONLY.** Nothing adopted. No schedules, no live components, no product changes. CPU only, zero GPU. Frozen products untouched. Master only — committed directly on master, no branches, no PRs.

This phase supersedes Phase 7.c if 7.c has not completed; either way it inherits the 7.c training craft in full. The architecture is otherwise byte-identical to Phase 7.

## Firewall (verbatim)

> The PI's hand-made formula (gauss-momentum) is quarantined: its rules, ingredients, and structure are NOT provided to the miner, NOT seeded in the population, NOT added as features. The primitive set is exactly the 33 frozen house features — no additions. The only information retained from the falsification run is the reference book's performance numbers, used as the success bar. If the miner independently rediscovers a similar rule, that is a finding, not a leak.

> The PI's hand formula stays quarantined: never seeded, never referenced. Warm-start rules, if any, come ONLY from the Phase-6 RULE-FORGE output bank (assert provenance).

## Death-in-position convention (verbatim)

> A held coin whose data ends is force-exited at its last available close (no better information assumed). The count and PnL impact of such forced exits is reported in every backtest of this project.

## Pre-registered criteria (verbatim, before results)

> NFN-HTSK is LIVE if ALL of: (a) ensemble Δtail-IC(top-half) ≥ +0.010 AND Δoverlap ≥ +0.015 vs the frozen spread; (b) seed dispersion of tail-IC(top) ≤ 0.010; (c) vol-matched null passes. PATHOLOGY-CURED (separate, informational label) if mean best_epoch ≥ 8 AND dead-rule fraction < 0.20 AND seed dispersion ≤ 0.010 — i.e., the documented failure mode is demonstrably fixed, regardless of performance. If PATHOLOGY-CURED but not LIVE, the ledger records: 'the neuro-fuzzy family, built and trained exactly as the TSK literature prescribes, does not exceed the frozen spread on daily price/volume features. Model-side explanations for the daily ceiling are exhausted; hourly features remain the designated retry substrate for this identical pipeline.' If not PATHOLOGY-CURED, state which diagnostic failed. Nothing adopted. Mechanical, no post-hoc adjustment.

## Ledger clause if PATHOLOGY-CURED but not LIVE (verbatim)

> the neuro-fuzzy family, built and trained exactly as the TSK literature prescribes, does not exceed the frozen spread on daily price/volume features. Model-side explanations for the daily ceiling are exhausted; hourly features remain the designated retry substrate for this identical pipeline.

## Null registration (verbatim)

> VOL-MATCHED NULL: folds {5,15,21,24} × 15 within-vol-quintile shuffles, fan-out with Modal .map (concurrency 40), seed-42 5-init bagged NFN-HTSK (cold per fold, all four cures active, FCM refit on the shuffled fold's own train window); house bias tolerance; skill = ≥3/4 above p95 OR Stouffer ≥ 3.

## Diagnostic definitions pinned before the run

The PATHOLOGY-CURED label is mechanical, so its three statistics are defined here, before any result exists.

> MEAN BEST_EPOCH (pre-registered definition): the primary selected epoch (argmax of the 3-epoch trailing-mean holdout tail-IC) per (seed, fold, bag) cell, averaged over bags first, then over seed×fold — identical statistic to the Phase 7.c craft label, and compared against the Phase 7 v0 best_epoch on the same definition.

> DEAD-RULE FRACTION (pre-registered definition): a rule is DEAD when its firing strength averaged over the evaluated samples is < 1e-4 — i.e. the rule is never activated by any sample. dead_rule_fraction = (# dead rules) / N_RULES, computed on the fold's inner-holdout rows at the selected epoch and averaged over (seed, fold, bag) cells. This is the literature's 'few rules activate' pathology. It is deliberately NOT the per-sample share of zeroed rules: HTSK-LN-ReLU zeroes roughly half the rules PER SAMPLE by construction (that is the cure working, not a defect), so the per-sample share is reported separately as 'sample sparsity' and is never used in a verdict.

> FCM STRICTLY TRAIN-ONLY: fuzzy c-means centers are fitted per fold on the inner-train rows only (the fold train window minus the last 120 dates of inner holdout minus the h+3 purge). The pipeline asserts max(clustering date) < fold.val_start AND max(clustering date) <= fold.train_end AND that no clustering row index belongs to the inner holdout or validation window. Violation raises; the run aborts.

## The four cures (frozen a priori, zero search)

| # | cure | source | Phase 7 / 7.c | Phase 7.e |
|---|------|--------|---------------|-----------|
| 1 | HTSK initialization | Cui/Wu/Xu, HTSK, arXiv 2102.04271 | `s_init = 1.0 (dimension-blind)` | `s_init = 1.0 · sqrt(d_eff=3) = 1.732051` |
| 2 | LayerNorm + ReLU on firing | LayerNorm for TSK, IEEE TFS 9804236 | `r = exp(log_prim @ eᵀ) (raw product t-norm, unnormalized)` | `r = ReLU(LayerNorm_rules(log_prim @ eᵀ)) before the weighted sum` |
| 3 | DropRule | MBGD-RDA, arXiv 1903.10951 | `none` | `inverted dropout p=0.25 on the rule vector, train only` |
| 4 | FCM rule initialization | FCM-RDpA clustering init | `membership centers fixed at (-0.67, 0.0, 0.67)` | `centers from per-fold train-only fuzzy c-means, k=24, m=2.0; re-anchored on every fold over the warm-start state` |

HTSK width: s_init = 1.0 · sqrt(d_eff = 3) = 1.732051. The rule LayerNorm affine adds 2·24 = 48 parameters, so n_params goes 5488 → 5536.

Everything else is asserted equal at import and the run aborts on drift: 33 frozen features, cleaned panel, floored PIT top-100 DV, 2.c folds (purge/embargo h+3), h=14, canonical pricing, 3 memberships, 198 primitives, 24 log-space rules, FiLM(8) regime gate, twin tail-aware heads, the loss, and the full Phase 7.c craft (3-epoch trailing-mean selection + SWA over the best 3, ES floor 10, patience 8, cap 40, 5-init intra-fold bagging, warm-start across folds, AdamW 1e-4 cosine → 1e-5, wd 1e-4, clip 1.0, inner holdout last 120 train dates purged, seeds {42,43,44}).

### One interaction resolved explicitly

Cure 4 says the FCM fit is "strictly train-only **per fold**", while the inherited 7.c craft warm-starts each fold from the previous fold's SWA weights — which also carry the membership centers. Letting warm-start win would fire the FCM cure on fold 0 of 28 and the cure would not actually be tested. The anchors are therefore re-applied on every fold on top of the warm state; every other warm parameter is preserved, and the per-fold anchor displacement is recorded and reported so the effect is auditable.

Nothing adopted. Verdicts mechanical, no post-hoc adjustment. Any production change requires a fresh pre-registered phase.

