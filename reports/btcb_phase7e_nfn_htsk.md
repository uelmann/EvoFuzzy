# BTC-BEATER Phase 7.e — NFN-HTSK (the four documented cures)

**BACKTEST AND ANALYSIS ONLY.** Nothing adopted. No schedules, no live components, no product changes. CPU only, zero GPU. Frozen products untouched. Master only.

Supersedes Phase 7.c if 7.c had not completed; the 7.c training craft is inherited in full.

## Firewall (verbatim)

> The PI's hand-made formula (gauss-momentum) is quarantined: its rules, ingredients, and structure are NOT provided to the miner, NOT seeded in the population, NOT added as features. The primitive set is exactly the 33 frozen house features — no additions. The only information retained from the falsification run is the reference book's performance numbers, used as the success bar. If the miner independently rediscovers a similar rule, that is a finding, not a leak.

> The PI's hand formula stays quarantined: never seeded, never referenced. Warm-start rules, if any, come ONLY from the Phase-6 RULE-FORGE output bank (assert provenance).

Firewall grep: passed=`True` config-equality assert=`True` (24 architecture keys + 13 craft keys).

## Death-in-position convention (verbatim)

> A held coin whose data ends is force-exited at its last available close (no better information assumed). The count and PnL impact of such forced exits is reported in every backtest of this project.

## Pre-registered criteria (verbatim, before results)

> NFN-HTSK is LIVE if ALL of: (a) ensemble Δtail-IC(top-half) ≥ +0.010 AND Δoverlap ≥ +0.015 vs the frozen spread; (b) seed dispersion of tail-IC(top) ≤ 0.010; (c) vol-matched null passes. PATHOLOGY-CURED (separate, informational label) if mean best_epoch ≥ 8 AND dead-rule fraction < 0.20 AND seed dispersion ≤ 0.010 — i.e., the documented failure mode is demonstrably fixed, regardless of performance. If PATHOLOGY-CURED but not LIVE, the ledger records: 'the neuro-fuzzy family, built and trained exactly as the TSK literature prescribes, does not exceed the frozen spread on daily price/volume features. Model-side explanations for the daily ceiling are exhausted; hourly features remain the designated retry substrate for this identical pipeline.' If not PATHOLOGY-CURED, state which diagnostic failed. Nothing adopted. Mechanical, no post-hoc adjustment.

### Diagnostic definitions pinned before the run

> MEAN BEST_EPOCH (pre-registered definition): the primary selected epoch (argmax of the 3-epoch trailing-mean holdout tail-IC) per (seed, fold, bag) cell, averaged over bags first, then over seed×fold — identical statistic to the Phase 7.c craft label, and compared against the Phase 7 v0 best_epoch on the same definition.

> DEAD-RULE FRACTION (pre-registered definition): a rule is DEAD when its firing strength averaged over the evaluated samples is < 1e-4 — i.e. the rule is never activated by any sample. dead_rule_fraction = (# dead rules) / N_RULES, computed on the fold's inner-holdout rows at the selected epoch and averaged over (seed, fold, bag) cells. This is the literature's 'few rules activate' pathology. It is deliberately NOT the per-sample share of zeroed rules: HTSK-LN-ReLU zeroes roughly half the rules PER SAMPLE by construction (that is the cure working, not a defect), so the per-sample share is reported separately as 'sample sparsity' and is never used in a verdict.

> FCM STRICTLY TRAIN-ONLY: fuzzy c-means centers are fitted per fold on the inner-train rows only (the fold train window minus the last 120 dates of inner holdout minus the h+3 purge). The pipeline asserts max(clustering date) < fold.val_start AND max(clustering date) <= fold.train_end AND that no clustering row index belongs to the inner holdout or validation window. Violation raises; the run aborts.

## 1 — Config diff vs Phase 7 / Phase 7.c (the four cures, nothing else)

| # | cure | source | Phase 7 / 7.c | Phase 7.e |
|---|------|--------|---------------|-----------|
| 1 | HTSK initialization | Cui/Wu/Xu, HTSK, arXiv 2102.04271 | `s_init = 1.0 (dimension-blind)` | `s_init = 1.0 · sqrt(d_eff=3) = 1.732051` |
| 2 | LayerNorm + ReLU on firing | LayerNorm for TSK, IEEE TFS 9804236 | `r = exp(log_prim @ eᵀ) (raw product t-norm, unnormalized)` | `r = ReLU(LayerNorm_rules(log_prim @ eᵀ)) before the weighted sum` |
| 3 | DropRule | MBGD-RDA, arXiv 1903.10951 | `none` | `inverted dropout p=0.25 on the rule vector, train only` |
| 4 | FCM rule initialization | FCM-RDpA clustering init | `membership centers fixed at (-0.67, 0.0, 0.67)` | `centers from per-fold train-only fuzzy c-means, k=24, m=2.0; re-anchored on every fold over the warm-start state` |

Everything else is asserted equal at import and the run aborts on drift: 33 frozen features, 3 memberships, 198 primitives, 24 log-space rules, FiLM(8) regime gate, twin tail-aware heads, the loss (weighted BCE + listwise top-k CE + L1(e)), the 2.c folds (purge/embargo h+3), h=14, canonical pricing, and the full Phase 7.c craft (3-epoch trailing-mean selection + SWA over the best 3, ES floor 10 / patience 8 / cap 40, 5-init intra-fold bagging, warm-start across folds, AdamW 1e-4 cosine→1e-5, wd 1e-4, clip 1.0, inner holdout last 120 train dates purged by h+3, seeds {42,43,44}).

n_params = `5536` (Phase 7 = 5488, + 48 for the rule LayerNorm affine = expected `5536`). gpu=`False`.

- 2.c pred cache sha256 = `28b0719167fe567d1a32e56bbb7bac77c597affb44b968dd40994ac985843f78` (expected `28b0719167fe567d1a32e56bbb7bac77c597affb44b968dd40994ac985843f78`)
- CMC panel sha256 = `c8062ed5d524584c1369e2dab1a075e51c1e6b7c2ad90982bf810ee76eb11249` readonly_ok=`True`
- seeds = `[42, 43, 44]` bags = `5` folds = `28`
- window `2014-04-19` → `2026-08-13`
- HTSK s_init = `1.732051` (= 1.0·sqrt(d_eff=3))
- VOL-MATCHED NULL: folds {5,15,21,24} × 15 within-vol-quintile shuffles, fan-out with Modal .map (concurrency 40), seed-42 5-init bagged NFN-HTSK (cold per fold, all four cures active, FCM refit on the shuffled fold's own train window); house bias tolerance; skill = ≥3/4 above p95 OR Stouffer ≥ 3.

### FCM train-only guard

Folds clustered = `420`; guard passed on every fold = `True`; max clustering date < val_start on every fold = `True`; mean fit rows = `20000`; mean FCM iterations = `88.8`; converged share = `0.495`; mean FPC = `0.0417`; mean empty clusters = `15.44` of 24.

## 2 — Pathology table (the point of this phase)

Firing-strength distribution on the inner-holdout rows, averaged over cells.

| model | cells | mean firing | log10 mean | norm. entropy | dead-rule frac | sample sparsity |
|-------|-------|-------------|------------|---------------|----------------|-----------------|
| Phase 7 v0 @ epoch 0 | 7 | 1.263e-01 | -0.90 | 0.9111 | 0.0000 | 0.0009 |
| Phase 7.e v2 @ epoch 0 | 420 | 4.418e-01 | -0.36 | 0.7378 | 0.0000 | 0.4480 |
| Phase 7 v0 @ selected epoch | 21 | 3.483e-01 | -0.48 | 0.9593 | 0.0000 | 0.0002 |
| Phase 7.e v2 @ selected epoch | 420 | 4.382e-01 | -0.37 | 0.7379 | 0.0000 | 0.4481 |

`dead-rule frac` is the pre-registered statistic (rules never activated across samples). `sample sparsity` is the per-sample share of zeroed rules — for HTSK-LN-ReLU that is ≈0.5 **by construction** (ReLU after a zero-mean LayerNorm), which is the cure working, not a defect; it is reported and never used in a verdict.

### Head-to-head: v0 vs v1 vs v2

| statistic | Phase 7 v0 | Phase 7.c v1 | Phase 7.e v2 | bar |
|-----------|------------|--------------|--------------|-----|
| mean best_epoch | 5.33 | 9.70 | 7.80 | ≥ 8 |
| best_epoch ≤ 2 share | 0.548 | 0.376 | 0.410 | — |
| dead-rule fraction | 0.0000 | nan | 0.0000 | < 0.20 |
| firing entropy (norm.) | 0.9593 | nan | 0.7379 | — |
| seed dispersion tail-IC(top) | 0.0231 | 0.0077 | 0.0208 | ≤ 0.010 |

Phase 7.c v1 column availability: `True` (Phase 7.c report present on the volume).

## 3 — Hygiene (per seed × fold, bags aggregated)

| seed | fold | sel. epoch (mean) | SWA window | SWA span | 5-init spread | n_holdout | elapsed_s | cache |
|------|------|-------------------|------------|----------|---------------|-----------|-----------|-------|
| 42 | 0 | 6.4 | 16,17,18 | 2.0 | 0.1157 | 120 | 239.9 | 1/5 |
| 42 | 1 | 2.2 | 1,9,10 | 3.6 | 0.1063 | 120 | 194.8 | 1/5 |
| 42 | 2 | 8.6 | 14,15,16 | 3.0 | 0.0375 | 120 | 327.2 | 1/5 |
| 42 | 3 | 10.6 | 1,2,3 | 2.0 | 0.0755 | 120 | 377.8 | 1/5 |
| 42 | 4 | 9.0 | 5,6,7 | 2.4 | 0.0999 | 120 | 399.3 | 1/5 |
| 42 | 5 | 12.4 | 1,2,3 | 2.4 | 0.1111 | 120 | 572.0 | 0/5 |
| 42 | 6 | 10.2 | 1,2,10 | 3.4 | 0.0395 | 120 | 539.2 | 0/5 |
| 42 | 7 | 16.0 | 1,10,11 | 3.6 | 0.0671 | 120 | 799.9 | 0/5 |
| 42 | 8 | 1.2 | 1,2,3 | 2.0 | 0.0633 | 120 | 352.3 | 0/5 |
| 42 | 9 | 3.2 | 3,4,5 | 2.0 | 0.0719 | 120 | 433.8 | 0/5 |
| 42 | 10 | 5.2 | 3,4,5 | 3.6 | 0.0867 | 120 | 569.7 | 0/5 |
| 42 | 11 | 2.0 | 1,2,3 | 3.0 | 0.0255 | 120 | 437.7 | 0/5 |
| 42 | 12 | 12.4 | 33,34,35 | 2.0 | 0.0679 | 120 | 909.0 | 0/5 |
| 42 | 13 | 7.6 | 1,2,3 | 4.0 | 0.0375 | 120 | 705.2 | 0/5 |
| 42 | 14 | 15.8 | 30,31,32 | 2.4 | 0.0890 | 120 | 1168.8 | 0/5 |
| 42 | 15 | 4.4 | 1,2,9 | 4.4 | 0.0323 | 120 | 647.1 | 0/5 |
| 42 | 16 | 8.8 | 1,2,3 | 2.0 | 0.1128 | 120 | 987.0 | 0/5 |
| 42 | 17 | 1.4 | 1,2,3 | 3.4 | 0.0946 | 120 | 573.8 | 0/5 |
| 42 | 18 | 5.8 | 3,11,12 | 4.8 | 0.0203 | 120 | 869.1 | 0/5 |
| 42 | 19 | 11.4 | 12,13,14 | 3.4 | 0.0723 | 120 | 1155.6 | 0/5 |
| 42 | 20 | 4.8 | 1,2,3 | 3.4 | 0.0885 | 120 | 823.4 | 0/5 |
| 42 | 21 | 5.0 | 13,14,15 | 4.8 | 0.0477 | 120 | 882.9 | 0/5 |
| 42 | 22 | 5.8 | 1,2,6 | 3.8 | 0.1168 | 120 | 941.0 | 0/5 |
| 42 | 23 | 4.0 | 3,4,5 | 3.2 | 0.0269 | 120 | 864.2 | 0/5 |
| 42 | 24 | 9.6 | 1,5,10 | 4.8 | 0.0442 | 120 | 1223.9 | 0/5 |
| 42 | 25 | 8.4 | 1,2,3 | 2.0 | 0.0818 | 120 | 1125.5 | 0/5 |
| 42 | 26 | 4.0 | 5,6,7 | 3.4 | 0.1112 | 120 | 905.4 | 0/5 |
| 42 | 27 | 9.6 | 1,9,10 | 4.8 | 0.0402 | 120 | 1303.4 | 0/5 |
| 43 | 0 | 12.0 | 14,15,16 | 3.4 | 0.0615 | 120 | 315.8 | 0/5 |
| 43 | 1 | 10.8 | 1,2,3 | 4.4 | 0.0600 | 120 | 319.5 | 0/5 |
| 43 | 2 | 10.0 | 1,2,3 | 2.4 | 0.0289 | 120 | 340.8 | 0/5 |
| 43 | 3 | 7.8 | 15,16,17 | 2.0 | 0.0842 | 120 | 331.8 | 0/5 |
| 43 | 4 | 2.6 | 1,2,3 | 2.0 | 0.0432 | 120 | 261.7 | 0/5 |
| 43 | 5 | 8.4 | 14,15,16 | 3.2 | 0.1016 | 120 | 415.8 | 0/5 |
| 43 | 6 | 4.8 | 2,3,4 | 3.4 | 0.0618 | 120 | 364.6 | 0/5 |
| 43 | 7 | 4.2 | 1,2,3 | 3.4 | 0.0714 | 120 | 369.5 | 0/5 |
| 43 | 8 | 1.2 | 1,2,3 | 2.4 | 0.0713 | 120 | 319.5 | 0/5 |
| 43 | 9 | 8.4 | 3,4,5 | 4.2 | 0.0612 | 120 | 575.2 | 0/5 |
| 43 | 10 | 15.2 | 13,14,15 | 2.8 | 0.0898 | 120 | 811.0 | 0/5 |
| 43 | 11 | 6.4 | 1,2,3 | 2.8 | 0.0764 | 120 | 544.5 | 0/5 |
| 43 | 12 | 22.8 | 18,19,20 | 2.0 | 0.0325 | 120 | 1132.6 | 0/5 |
| 43 | 13 | 6.8 | 7,8,9 | 3.2 | 0.0582 | 120 | 610.1 | 0/5 |
| 43 | 14 | 8.6 | 1,2,3 | 2.4 | 0.0838 | 120 | 737.8 | 0/5 |
| 43 | 15 | 5.2 | 5,6,7 | 2.4 | 0.0219 | 120 | 606.7 | 0/5 |
| 43 | 16 | 10.8 | 1,2,3 | 4.2 | 0.0365 | 120 | 943.3 | 0/5 |
| 43 | 17 | 6.0 | 1,2,10 | 6.8 | 0.0542 | 120 | 697.5 | 0/5 |
| 43 | 18 | 4.4 | 5,6,7 | 3.6 | 0.0877 | 120 | 666.0 | 0/5 |
| 43 | 19 | 11.4 | 2,4,9 | 3.0 | 0.1028 | 120 | 951.6 | 0/5 |
| 43 | 20 | 5.6 | 1,2,4 | 6.4 | 0.0748 | 120 | 836.1 | 0/5 |
| 43 | 21 | 3.6 | 1,2,7 | 4.6 | 0.0589 | 120 | 701.9 | 0/5 |
| 43 | 22 | 14.0 | 3,4,5 | 2.2 | 0.0205 | 120 | 1419.4 | 0/5 |
| 43 | 23 | 7.2 | 1,2,7 | 5.2 | 0.1017 | 120 | 1007.4 | 0/5 |
| 43 | 24 | 12.2 | 1,2,3 | 4.6 | 0.0619 | 120 | 1252.1 | 0/5 |
| 43 | 25 | 11.0 | 8,9,10 | 3.8 | 0.0673 | 120 | 1200.5 | 0/5 |
| 43 | 26 | 5.6 | 1,3,4 | 4.6 | 0.1198 | 120 | 936.2 | 0/5 |
| 43 | 27 | 6.6 | 4,7,8 | 3.4 | 0.0541 | 120 | 1057.8 | 0/5 |
| 44 | 0 | 10.0 | 1,2,3 | 4.0 | 0.1309 | 120 | 425.9 | 0/5 |
| 44 | 1 | 5.2 | 10,11,12 | 4.4 | 0.0561 | 120 | 365.7 | 0/5 |
| 44 | 2 | 12.8 | 22,24,26 | 3.0 | 0.0523 | 120 | 664.6 | 0/5 |
| 44 | 3 | 4.2 | 1,2,3 | 4.8 | 0.0432 | 120 | 601.4 | 0/5 |
| 44 | 4 | 5.0 | 19,20,21 | 2.0 | 0.1054 | 120 | 606.1 | 0/5 |
| 44 | 5 | 8.2 | 14,15,16 | 3.2 | 0.0435 | 120 | 668.5 | 0/5 |
| 44 | 6 | 13.4 | 38,39,40 | 2.2 | 0.1229 | 120 | 646.1 | 0/5 |
| 44 | 7 | 4.4 | 4,5,6 | 2.6 | 0.0508 | 120 | 440.2 | 0/5 |
| 44 | 8 | 1.0 | 1,2,3 | 2.6 | 0.0463 | 120 | 506.4 | 0/5 |
| 44 | 9 | 12.4 | 20,21,22 | 3.4 | 0.0535 | 120 | 1275.3 | 0/5 |
| 44 | 10 | 7.6 | 25,26,27 | 3.4 | 0.0949 | 120 | 1148.2 | 0/5 |
| 44 | 11 | 3.8 | 2,3,4 | 2.0 | 0.0397 | 120 | 1226.0 | 0/5 |
| 44 | 12 | 12.2 | 30,31,32 | 3.6 | 0.0537 | 120 | 2059.0 | 0/5 |
| 44 | 13 | 14.6 | 5,6,7 | 2.0 | 0.0081 | 120 | 1918.1 | 0/5 |
| 44 | 14 | 12.2 | 2,4,5 | 5.2 | 0.0651 | 120 | 1139.7 | 0/5 |
| 44 | 15 | 8.2 | 1,2,3 | 3.0 | 0.0382 | 120 | 1415.3 | 0/5 |
| 44 | 16 | 3.0 | 1,2,3 | 3.0 | 0.0911 | 120 | 1133.2 | 0/5 |
| 44 | 17 | 6.6 | 2,3,4 | 4.0 | 0.0384 | 120 | 1166.5 | 0/5 |
| 44 | 18 | 1.6 | 3,4,10 | 5.0 | 0.1095 | 120 | 872.2 | 0/5 |
| 44 | 19 | 3.0 | 5,6,7 | 3.0 | 0.0462 | 120 | 853.3 | 0/5 |
| 44 | 20 | 14.2 | 15,17,19 | 2.4 | 0.0584 | 120 | 2926.0 | 0/5 |
| 44 | 21 | 9.8 | 11,15,16 | 4.8 | 0.0381 | 120 | 1319.1 | 0/5 |
| 44 | 22 | 6.0 | 2,3,4 | 4.4 | 0.0656 | 120 | 1004.6 | 0/5 |
| 44 | 23 | 6.6 | 9,10,11 | 3.4 | 0.0668 | 120 | 1118.8 | 0/5 |
| 44 | 24 | 5.4 | 3,4,5 | 4.0 | 0.0568 | 120 | 1648.3 | 0/5 |
| 44 | 25 | 10.0 | 8,9,10 | 3.8 | 0.0499 | 120 | 1837.1 | 0/5 |
| 44 | 26 | 4.2 | 11,12,17 | 4.0 | 0.1558 | 120 | 1235.8 | 0/5 |
| 44 | 27 | 10.4 | 8,9,10 | 5.6 | 0.0789 | 120 | 1936.3 | 0/5 |

## 4 — Judgment grid vs frozen spread

| signal | tail-IC top | NW-t | tail-IC bot | overlap | monster | RankIC | trail-18m tail-IC | n |
|--------|-------------|------|-------------|---------|---------|--------|-------------------|---|
| frozen spread | 0.0684 | 6.07 | 0.1358 | 0.0820 | 0.0576 | 0.1622 | 0.1219 | 2473 |
| NFN v0 ensemble (Phase 7) | 0.0632 | 4.93 | 0.1455 | 0.0747 | 0.0468 | 0.1555 | 0.1186 | 2473 |
| NFN v1 ensemble (Phase 7.c) | 0.0769 | 5.49 | 0.1534 | 0.0800 | 0.0555 | 0.1742 | 0.1163 | 2473 |
| NFN-HTSK seed 42 | 0.0701 | 5.52 | 0.1588 | 0.0782 | 0.0542 | 0.1740 | 0.0908 | 2473 |
| NFN-HTSK seed 43 | 0.0614 | 4.77 | 0.1546 | 0.0778 | 0.0520 | 0.1701 | 0.0777 | 2473 |
| NFN-HTSK seed 44 | 0.0822 | 6.14 | 0.1557 | 0.0802 | 0.0526 | 0.1740 | 0.1060 | 2473 |
| NFN-HTSK ensemble | 0.0744 | 5.60 | 0.1602 | 0.0765 | 0.0484 | 0.1749 | 0.0955 | 2473 |

Seed dispersion tail-IC(top) = `0.0208` (need ≤ 0.010). Δtail-IC = `+0.0060` Δoverlap = `-0.0055` vs the frozen spread.

### Per-cycle tail-IC(top)

| signal | 2019-20 | 2021 | 2022 | 2023 | 2024 | 2025-26 |
|--------|---|---|---|---|---|---|
| frozen spread | 0.0261 | 0.0463 | 0.1106 | 0.0021 | 0.0822 | 0.1217 |
| NFN-HTSK ensemble | 0.0839 | 0.0136 | 0.1031 | 0.0288 | 0.0971 | 0.1022 |

## 5 — Vol-matched null

Design `vol_matched` judged=`tail_ic_top` passed=`False` tail-IC verdict=`PARKED` Stouffer z=`-3.552`.

### tail-IC(top)

| fold | n | null mean | 2·SE | bias_ok | p95 | real | exceeds p95 |
|------|---|-----------|------|---------|-----|------|-------------|
| 5 | 15 | -0.0029 | 0.0065 | True | 0.0123 | 0.0138 | True |
| 15 | 15 | 0.1272 | 0.0044 | True | 0.1396 | 0.0804 | False |
| 21 | 15 | 0.1592 | 0.0213 | True | 0.2331 | 0.1100 | False |
| 24 | 15 | 0.3482 | 0.0083 | True | 0.3733 | 0.3199 | False |

### overlap

| fold | n | null mean | 2·SE | bias_ok | p95 | real | exceeds p95 |
|------|---|-----------|------|---------|-----|------|-------------|
| 5 | 15 | 0.1017 | 0.0029 | True | 0.1090 | 0.1035 | False |
| 15 | 15 | 0.0615 | 0.0028 | True | 0.0695 | 0.0575 | False |
| 21 | 15 | 0.1188 | 0.0097 | True | 0.1440 | 0.0883 | False |
| 24 | 15 | 0.1168 | 0.0044 | True | 0.1280 | 0.1042 | False |

## 6 — Crude-14d books (information only)

| book | total | CAGR | Sharpe | MaxDD | RankIC | n_form | forced |
|------|-------|------|--------|-------|--------|--------|--------|
| frozen_spread | 127.4% | 12.9% | 0.515 | -80.7% | 0.1567 | 177 | 0 |
| nfn_htsk_ensemble | 200.6% | 17.6% | 0.580 | -85.8% | 0.1645 | 177 | 0 |

## 7 — Interpretability

### Top rules (last fold, seed 42 bag 0, by |w|·L1(e))

- **r_7** w=`-0.289` L1(e)=`1.378`: `r_7 = μ_mid(yz_vol_60)^0.51 * (1-μ_mid(idio_vol_60))^0.47 * μ_high(dist_low_90)^0.41`
- **r_3** w=`0.246` L1(e)=`1.404`: `r_3 = μ_mid(dist_high_90)^0.48 * μ_low(dist_high_90)^0.48 * (1-μ_mid(ret_90))^0.44`
- **r_10** w=`0.251` L1(e)=`1.365`: `r_10 = μ_low(close_sma20)^0.52 * (1-μ_mid(close_sma100))^0.46 * μ_high(idio_vol_60)^0.38`
- **r_13** w=`0.249` L1(e)=`1.058`: `r_13 = (1-μ_mid(mcap_rank))^0.38 * (1-μ_mid(dist_low_90))^0.36 * (1-μ_low(yz_vol_14))^0.31`
- **r_22** w=`-0.292` L1(e)=`0.786`: `r_22 = (1-μ_high(dist_low_90))^0.29 * (1-μ_mid(close_sma50))^0.29 * (1-μ_mid(min_ret_14))^0.21`
- **r_19** w=`0.179` L1(e)=`1.237`: `r_19 = μ_high(range_pos_28)^0.44 * μ_high(min_ret_14)^0.43 * μ_high(yz_vol_14)^0.37`
- **r_14** w=`-0.254` L1(e)=`0.769`: `r_14 = (1-μ_mid(close_sma20))^0.26 * μ_low(d_rank_30)^0.26 * (1-μ_high(dist_low_90))^0.25`
- **r_21** w=`0.145` L1(e)=`1.222`: `r_21 = μ_low(ret_14)^0.50 * (1-μ_high(vol_ratio))^0.42 * (1-μ_low(turnover_z30))^0.29`

Realized d_eff (primitives per rule with e > 0.05) at the selected epoch = `3.00` (init d_eff = 3).

### FCM cluster occupancy (last fold, seed 42 bag 0)

| cluster | rows | share |
|---------|------|-------|
| 0 | 0 | 0.0000 |
| 1 | 2 | 0.0001 |
| 2 | 0 | 0.0000 |
| 3 | 0 | 0.0000 |
| 4 | 1 | 0.0001 |
| 5 | 1 | 0.0001 |
| 6 | 1 | 0.0001 |
| 7 | 1 | 0.0001 |
| 8 | 1 | 0.0001 |
| 9 | 0 | 0.0000 |
| 10 | 0 | 0.0000 |
| 11 | 0 | 0.0000 |
| 12 | 1 | 0.0001 |
| 13 | 2 | 0.0001 |
| 14 | 7436 | 0.3718 |
| 15 | 2 | 0.0001 |
| 16 | 1 | 0.0001 |
| 17 | 1 | 0.0001 |
| 18 | 0 | 0.0000 |
| 19 | 1 | 0.0001 |
| 20 | 12545 | 0.6272 |
| 21 | 0 | 0.0000 |
| 22 | 3 | 0.0001 |
| 23 | 1 | 0.0001 |

### Membership movement from init (top-20 features)

| feature | movement | c | s | c_init (FCM) | s_init (HTSK) |
|---------|----------|---|---|--------------|---------------|
| vol_of_vol_30 | 3.1226 | [-0.021061725914478302, -0.035128653049468994, -0.022809328511357307] | [4.849302768707275, 0.24154694378376007, 1.7477173805236816] | [-0.02644604817032814, -0.026294440031051636, -0.026217788457870483] | [1.7320507764816284, 1.7320507764816284, 1.7320507764816284] |
| max_ret_14 | 2.9187 | [-0.005126791540533304, -0.004044141620397568, 0.060829464346170425] | [4.647197723388672, 2.0165412425994873, 0.25490593910217285] | [-0.008726263418793678, -0.008477053605020046, -0.008351050317287445] | [1.7320507764816284, 1.7320507764816284, 1.7320507764816284] |
| min_ret_14 | 1.9972 | [0.10302597284317017, 0.02358221262693405, 0.004952266346663237] | [0.21697652339935303, 3.710310697555542, 1.6709433794021606] | [0.004561468958854675, 0.004622213542461395, 0.004742363002151251] | [1.7320507764816284, 1.7320507764816284, 1.7320507764816284] |
| close_sma20 | 1.8417 | [0.015167046338319778, 0.030506566166877747, -0.0785314068198204] | [3.5664429664611816, 1.9947576522827148, 0.21539796888828278] | [0.007812345400452614, 0.007980337366461754, 0.008065280504524708] | [1.7320507764816284, 1.7320507764816284, 1.7320507764816284] |
| corr_btc_28 | 1.8415 | [0.328881174325943, 0.3289892375469208, 0.32919812202453613] | [0.201846182346344, 0.20184580981731415, 0.2018454670906067] | [0.017593348398804665, 0.017717605456709862, 0.017963390797376633] | [1.7320507764816284, 1.7320507764816284, 1.7320507764816284] |
| ret_90 | 1.7990 | [-0.1047683134675026, 0.017937740311026573, -0.1044316291809082] | [0.2149268537759781, 3.5155487060546875, 0.21493461728096008] | [0.0021917750127613544, 0.0024617251474410295, 0.002598212566226721] | [1.7320507764816284, 1.7320507764816284, 1.7320507764816284] |
| turnover_z30 | 1.7214 | [-0.014127899892628193, -0.034126441925764084, -0.20434041321277618] | [1.9779667854309082, 1.4137022495269775, 0.20997802913188934] | [-0.005008852109313011, -0.00497854920104146, -0.004963234532624483] | [1.7320507764816284, 1.7320507764816284, 1.7320507764816284] |
| d_rank_30 | 1.6428 | [-0.008328239433467388, -0.0021085503976792097, 0.06721080094575882] | [3.343329668045044, 1.0665898323059082, 0.24203553795814514] | [0.023180987685918808, 0.023237401619553566, 0.023348957300186157] | [1.7320507764816284, 1.7320507764816284, 1.7320507764816284] |
| range_pos_28 | 1.6331 | [-0.11972226947546005, -0.11953704804182053, -0.009778459556400776] | [0.2234800159931183, 0.22347599267959595, 1.613348126411438] | [0.004762494005262852, 0.0049498737789690495, 0.005044605117291212] | [1.7320507764816284, 1.7320507764816284, 1.7320507764816284] |
| mom_90_skip14 | 1.5990 | [-0.007181983441114426, -0.09403550624847412, -0.09393223375082016] | [1.888991117477417, 0.22763505578041077, 0.22763743996620178] | [0.0003519182209856808, 0.0005740406922996044, 0.0006863433518446982] | [1.7320507764816284, 1.7320507764816284, 1.7320507764816284] |
| beta_btc_60 | 1.5971 | [0.015706626698374748, 0.10192441940307617, 0.009810298681259155] | [1.5203553438186646, 0.21786260604858398, 1.8531631231307983] | [0.01901705004274845, 0.019022036343812943, 0.01902456022799015] | [1.7320507764816284, 1.7320507764816284, 1.7320507764816284] |
| mcap_rank | 1.5668 | [-0.18965457379817963, -0.12475455552339554, -0.18953721225261688] | [0.23802460730075836, 1.520925760269165, 0.23802292346954346] | [-0.11683925241231918, -0.1167617067694664, -0.11672250926494598] | [1.7320507764816284, 1.7320507764816284, 1.7320507764816284] |
| vol_ratio | 1.5553 | [-0.0043019684962928295, 0.08165320754051208, -0.024186579510569572] | [2.5231964588165283, 0.24665167927742004, 1.737786054611206] | [0.011699349619448185, 0.011798668652772903, 0.01184888742864132] | [1.7320507764816284, 1.7320507764816284, 1.7320507764816284] |
| log_mcap | 1.5524 | [-0.03963247314095497, 0.04449549317359924, 0.04458151385188103] | [1.7385940551757812, 0.23493708670139313, 0.2349344938993454] | [-0.010816864669322968, -0.010771152563393116, -0.010680721141397953] | [1.7320507764816284, 1.7320507764816284, 1.7320507764816284] |
| dist_ath | 1.5504 | [-0.009307446889579296, -0.009120251052081585, -0.04317058250308037] | [0.22191181778907776, 0.22191277146339417, 0.9644745588302612] | [-0.04960791394114494, -0.04943013936281204, -0.049340274184942245] | [1.7320507764816284, 1.7320507764816284, 1.7320507764816284] |
| yz_vol_14 | 1.5499 | [-0.017877822741866112, -0.010035975836217403, -0.039988160133361816] | [2.0413310527801514, 1.336057186126709, 3.2612671852111816] | [-0.019703680649399757, -0.019461115822196007, -0.019338475540280342] | [1.7320507764816284, 1.7320507764816284, 1.7320507764816284] |
| log_age | 1.5380 | [0.05338029935956001, 0.11461371183395386, 0.05363740026950836] | [0.22226062417030334, 1.0693174600601196, 0.2222602665424347] | [0.081590436398983, 0.08165600150823593, 0.08178571611642838] | [1.7320507764816284, 1.7320507764816284, 1.7320507764816284] |
| amihud_14 | 1.5183 | [-0.03031826764345169, -0.030236953869462013, -0.03019222617149353] | [0.21694625914096832, 0.21694260835647583, 0.21693867444992065] | [-0.02717115357518196, -0.027077212929725647, -0.027029724791646004] | [1.7320507764816284, 1.7320507764816284, 1.7320507764816284] |
| ret_14 | 1.5149 | [0.009923762641847134, -0.02949162758886814, 0.011742142029106617] | [0.6971281170845032, 0.7525039911270142, 0.21777097880840302] | [0.01090973149985075, 0.011076634749770164, 0.011161028407514095] | [1.7320507764816284, 1.7320507764816284, 1.7320507764816284] |
| ema12_ema26 | 1.5112 | [-0.01201587449759245, 0.04879209026694298, 0.04891679808497429] | [0.7057260274887085, 0.2595406770706177, 0.2595658004283905] | [0.009875980205833912, 0.010122333653271198, 0.010246898978948593] | [1.7320507764816284, 1.7320507764816284, 1.7320507764816284] |

## 8 — Mechanical verdicts

- **NFN-HTSK PARKED**
- clause (a) deltas: `False` ΔIC `+0.0060` (bar +0.010) Δov `-0.0055` (bar +0.015)
- clause (b) seed dispersion: `False` `0.0208` (bar ≤ 0.010)
- clause (c) vol-matched null: `False` `PARKED`
- failed clauses: `['a', 'b', 'c']`

- **PATHOLOGY-CURED = `False`**
  - mean best_epoch `7.80` ≥ 8 → `False`
  - dead-rule fraction `0.0000` < 0.20 → `True`
  - seed dispersion `0.0208` ≤ 0.010 → `False`
  - failed diagnostics: `['mean_best_epoch', 'seed_dispersion']`

Mechanical, no post-hoc adjustment. Nothing adopted.

## Plain language

NFN-HTSK PARKED (failed clauses=a,b,c). PATHOLOGY-CURED=False (failed diagnostics=mean_best_epoch,seed_dispersion): mean best_epoch 7.802380952380952 (bar ≥8), dead-rule fraction 0.0 (bar <0.20), seed dispersion 0.020808505542811488 (bar ≤0.010). Ensemble vs frozen: Δtail-IC=0.006007753279438047 Δoverlap=-0.005503886417756204. Seed dispersion v0→v2: 0.023081138810684305 → 0.020808505542811488. Vol-matched null passed=False. Nothing adopted.

## Notes

- Elapsed s=`18278.6`. GPU=`False`.
- Frozen spread is the 2.c cache (not retrained).
- Phase 7 v0 firing at the selected epoch is reconstructed exactly from the Phase-7 per-fold metas (trained c, s and exponents) — v0 was not retrained.
- Crude 14d CAGR/MaxDD is an information check only.

COMBO, SPREAD-LS BOOK-HYBRID, LONG-TIDE, and BTC-BEATER v1 untouched.

---

## 9 — Post-run analysis (added after the mechanical verdicts; changes no number and no verdict)

Everything above is the frozen, mechanical output. This section interprets it. It was written
after the verdicts were computed, alters none of them, and introduces no new threshold.

### 9.1 The premise of this phase is falsified by its own measurement

Phase 7.e was commissioned on the hypothesis that Phase 7's symptoms were "the documented
curse-of-dimensionality failure mode of TSK-family fuzzy networks: with many inputs the
normalized firing strengths saturate, few rules activate, consequent gradients vanish".

Measured directly on Phase 7 v0's own trained parameters (memberships c, s and exponents e
recovered from the v0 per-fold metas — v0 was **not** retrained), over 1,296,000
per-sample x rule firing values at the selected epoch:

| v0 firing statistic | measured | what saturation would look like |
|---|---|---|
| dead-rule fraction (mean firing < 1e-4) | **0.0000** | large |
| normalized firing entropy | **0.9593** | near 0 |
| median firing strength | **0.310** | ~1e-5 or below |
| minimum firing strength | 5.76e-06 | many exact zeros / underflow |
| share below the 1e-4 dead-rule threshold | **0.000** | most of the mass |

**Phase 7 v0 was not saturated and had no dead rules.** Its firing distribution is well spread
with median 0.31 (see the firing histogram). The symptoms named in the brief (best_epoch 1-2,
seed dispersion 0.023) were real and are reproduced here, but the mechanism attributed to them
was not present in this network. The likely reason the standard TSK pathology does not appear:
this architecture never normalizes the firing vector (no softmax over rules) and already
operates in log space, so the two conditions the HTSK papers require for saturation are absent
by construction.

### 9.2 The Phase 7.c craft alone cleared both movable bars; the four cures pulled them back

| statistic | v0 (Phase 7) | v1 (Phase 7.c craft only) | v2 (Phase 7.e craft + 4 cures) | bar |
|---|---|---|---|---|
| mean best_epoch | 5.33 | **9.70 PASS** | 7.80 FAIL | >= 8 |
| seed dispersion tail-IC(top) | 0.0231 | **0.0077 PASS** | 0.0208 FAIL | <= 0.010 |
| dead-rule fraction | 0.0000 | n/a | 0.0000 PASS | < 0.20 |
| ensemble tail-IC(top) | 0.0632 | **0.0769** | 0.0744 | vs frozen 0.0684 |

Phase 7.c completed while this phase was running, so its column is populated from its own
report rather than left unavailable. On the pre-registered PATHOLOGY-CURED definition,
**v1 would have passed both movable diagnostics; v2 fails both.** Adding the four literature
cures on top of the identical craft made stability worse, not better, and left tail-IC slightly
below v1.

### 9.3 Mechanism: cure 4 was degenerate on this data, and the run measured it

The FCM diagnostics explain the v1 -> v2 regression without appeal to chance:

| FCM diagnostic | measured | interpretation |
|---|---|---|
| mean fuzzy partition coefficient | **0.04166674** | the theoretical minimum is 1/k = 1/24 = 0.04166667 |
| excess over the minimum | **7.4e-08** | the partition is maximally fuzzy to 7 decimals |
| non-empty clusters per fold | **8.56 of 24** | 15.4 clusters never win an assignment |
| fits converged within 100 iters | 0.495 | half wander on a flat objective |
| resulting anchor spread (high - low) | **0.00208** | the frozen v0 anchors span **1.34** |

The fuzzy partition coefficient sat on its theoretical floor: **fuzzy c-means found no cluster
structure whatsoever** in the 33-dimensional standardized cross-section. With all 24 centers
collapsed onto essentially one point, the per-feature quantile mapping onto the frozen J x K
anchor bank produced three anchors separated by ~0.002 instead of the frozen 1.34 - roughly
640x narrower. Under sigma((z - c)/s) with s = 1.732 that makes the low / mid / high
memberships of every feature nearly identical, i.e. cure 4 destroyed the membership bank's
resolution and then re-imposed that on 405 of 420 fold-cells.

This is a property of the data, not a coding fault: standardized cross-sectional
price/volume features are one heavy-tailed blob, not 24 clusters. The degeneracy guard written
into `nfn_htsk/fcm.py` fires only below a span of 1e-6 and so did not trip at a span of 0.002;
loosening it after seeing this result would be precisely the post-hoc adjustment the
pre-registration forbids, so it was left alone and the effect is reported instead.

**Consequence for attribution.** The mechanical verdict stands as written. But the statement
"the four documented cures do not help" is **confounded**: one of the four was degenerate on
this substrate, so cures 1-3 (HTSK width, LayerNorm+ReLU, DropRule) were never tested cleanly
in isolation. Any follow-up that wants a clean read on the HTSK training craft should run
cures 1-3 without cure 4.

### 9.4 One documented remedy from the same source was not in this phase

The survey that motivated this phase bundles four remedies in its first recommendation:
HTSK width initialization, LayerNorm+ReLU on the firing, **Uniform Regularization**
(arXiv 1908.00636), and DropRule; FCM initialization is its *second*, separate recommendation.
The brief for Phase 7.e substituted FCM init for Uniform Regularization. UR is specifically the
documented remedy for rule collapse and dominant rules - the failure mode the dead-rule
diagnostic measures, and the one that turned out to be absent here anyway. It is recorded as
not tested.

### 9.5 What the numbers do and do not license

- **Do not** read this as "the neuro-fuzzy family was built exactly as the literature prescribes
  and still fails". Cure 4 was degenerate, so the prescription was not cleanly applied.
- **Do** read it as: the Phase-7 symptoms were a *training-craft* problem, not the documented
  TSK saturation pathology; Phase 7.c's craft corrections fixed the diagnostics on their own;
  and none of the NFN variants clears the frozen spread on the pre-registered bars.
- The vol-matched null fails hard for v2 (Stouffer z = -3.55, 1 of 4 folds above p95), so the
  small positive tail-IC delta (+0.0060, below the +0.010 bar) carries no evidence of skill.
- Because PATHOLOGY-CURED is False, the pre-registered ledger clause is **not** triggered. The
  criteria require, in that case, only that the failed diagnostics be named: **mean best_epoch
  (7.80 < 8) and seed dispersion (0.0208 > 0.010)**.

### 9.6 Chart note

The firing-strength histogram and the best_epoch histogram were regenerated after the run from
the same saved parameters: the first now plots the true per-sample x rule firing distribution
(1,296,000 values per arm) instead of the distribution of per-cell means, and the second is
density-normalized so v0 (n=84) and v2 (n=420) are comparable and v1 is included. No metric,
threshold or verdict was recomputed.
