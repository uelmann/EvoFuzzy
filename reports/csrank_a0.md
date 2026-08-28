# CSRANK A0 — Poh context-aware listwise ranker

**BACKTEST AND ANALYSIS ONLY.** Nothing adopted. Frozen products untouched.

## Protocol (verbatim)

> Walk-forward 18-fold listwise ranker on a point-in-time top-50 crypto universe. Soft Spearman IC loss. No LambdaRank/NDCG. No hyperparameter search on test folds. Five seeds; report mean and std. Each step vs its own vol-matched null. A1 (CS z-score, zero extra params) runs first and alone.

## Config

- step=`a0` encoder=`gru` stage2=`attention` stage4=`False` head=`linear`
- d_model requested=`64` used=`64` n_params=`30721` (budget < 100000)
- lookback=`60` h=`1` n_folds=`18` seeds=`[42, 43, 44, 45, 46]`
- PIT top-`50` trailing-30d median dollar volume (mcap fallback)
- features=`['ret_1', 'ret_5', 'ret_10', 'ret_21', 'yz_vol_20', 'range_norm', 'vol_norm']`
- loss=soft Spearman IC (tau=1.0); not LambdaRank/NDCG

## Seed-mean metrics (mean ± std across seeds)

| metric | mean ± std |
|---|---|
| rankic_mean | 0.0992 ± 0.0017 |
| rankic_nw_t | 16.5381 ± 0.1829 |
| n_folds_positive | 18.0000 ± 0.0000 |
| sharpe_gross | 0.7374 ± 0.1739 |
| sharpe_net | 0.2483 ± 0.1773 |
| maxdd | -0.3802 ± 0.0394 |
| turnover_ann | 40.1218 ± 2.1298 |
| beats_own_null | **YES** (5/5 seeds) |
| null RankIC mean | 0.0741 ± 0.0017 |
| null RankIC p95 | 0.0767 ± 0.0015 |

### Decile mean CS-demeaned forward return (low score → high)

| decile | mean ± std |
|---|---|
| D0 | -0.0029 ± 0.0004 |
| D1 | -0.0003 ± 0.0003 |
| D2 | 0.0012 ± 0.0003 |
| D3 | 0.0013 ± 0.0003 |
| D4 | 0.0013 ± 0.0003 |
| D5 | 0.0017 ± 0.0002 |
| D6 | 0.0019 ± 0.0002 |
| D7 | 0.0018 ± 0.0006 |
| D8 | 0.0023 ± 0.0003 |
| D9 | 0.0014 ± 0.0006 |

### Beats own null? **YES**

Null design: signal-side vol-matched shuffle of scores within date × vol quintile, 15 replicates, no retrain. A seed beats the null if its OOS mean RankIC exceeds that seed's null p95. The step beats its own null if at least 4/5 seeds do.

Published A0 reference bar (not a substitute for this protocol's A0): RankIC 0.0803, NW-t 7.80.

## Per seed

| seed | RankIC | NW-t | folds+ | Sharpe net | turnover_ann | beats null |
|---|---|---|---|---|---|---|
| 42 | 0.0984 | 16.51 | 18/18 | -0.0654 | 41.03 | True |
| 43 | 0.1010 | 16.68 | 18/18 | 0.3356 | 42.20 | True |
| 44 | 0.0988 | 16.24 | 18/18 | 0.2824 | 36.67 | True |
| 45 | 0.0971 | 16.59 | 18/18 | 0.3388 | 41.05 | True |
| 46 | 0.1010 | 16.68 | 18/18 | 0.3503 | 39.65 | True |

## Universe entries / exits

mean n=49.99 mean enter/day=0.769 mean exit/day=0.768 enter events=3503 exit events=3453

## Addendum (frozen before results)

# BTC-BEATER — CSRANK Poh (2021) + RankGLU (Xiao 2026) freeze addendum

**Status:** FROZEN before results. Cross-sectional listwise ranker with a shared temporal encoder, permutation-equivariant asset-axis attention, optional Poh context re-encoding, optional RankGLU head.
**Scope:** BACKTEST AND ANALYSIS ONLY. No schedules, no live components, no product changes. Master only. CPU only. Zero GPU.
Frozen COMBO `v2.0-combo-final`, SPREAD-LS BOOK-HYBRID, LONG-TIDE (official long), and BTC-BEATER v1 (record-only) are **untouched**. Frozen 2.c / 4.b / 4v2 / FORGE caches are not mutated. The specified feature family is NOT the frozen 33 Stage-S columns.

This phase produces a **record**, not a product. Nothing is adopted. Any production change requires a fresh pre-registered phase.

## Protocol (verbatim)

> Walk-forward 18-fold listwise ranker on a point-in-time top-50 crypto universe. Soft Spearman IC loss. No LambdaRank/NDCG. No hyperparameter search on test folds. Five seeds; report mean and std. Each step vs its own vol-matched null. A1 (CS z-score, zero extra params) runs first and alone.

## Death-in-position convention (verbatim)

> A held coin whose data ends is force-exited at its last available close (no better information assumed). The count and PnL impact of such forced exits is reported in every backtest of this project.

## Architecture (frozen)

1. Shared-weight temporal encoder per asset (GRU or dilated TCN). Embedding `e_i ∈ R^d`, d default 64. If total parameters exceed 100,000, reduce d before dropping stages.
2. Multi-head self-attention on the asset axis (2–4 heads). **Permutation-equivariant:** no ticker embedding, no positional encoding on the asset axis. Variable universe via attention mask. Unlisted names are not imputed as zeros.
3. Linear preliminary score; top-K and bottom-K (K=8) for context.
4. Optional second attention: every asset attends only to the top-K ∪ bottom-K context. The mid-distribution is not used as key or value. Config flag disables this stage.
5. Optional RankGLU head (Xiao et al. 2026): linear path + gated nonlinear correction through a bottleneck of 8–16, residual. Config flag replaces it with a linear head.

## Ablation ladder (one change per step)

- **A1 first and alone.** Stage 2 replaced by per-date CS z-score of the embeddings (zero extra parameters).
- **A0** GRU + CS attention + linear head (no RankGLU, no stage 4). Published reference bar RankIC 0.0803, NW-t 7.80 is not a substitute for this protocol's measured A0.
- If attention does not beat z-score clearly and stably across seeds (A0 mean RankIC > A1 mean, and A0 mean − A0 std still > A1 mean, and A0 has at least as many positive folds), **stop**. Do not search extra variants.
- **A2** winner + RankGLU.
- **A3** A2 + stage 4 on.
- **A4** A3 with the other temporal encoder.

## Loss, folds, null

- Loss = negative mean soft Spearman IC. Not LambdaRank. Not NDCG.
- 18 expanding folds, disjoint test windows, purge/embargo `h + 3`, inner val for early stopping only.
- Target = CS-demeaned forward log-return, default h=1.
- Five seeds `{42,43,44,45,46}`. Report mean and std. A single-seed best is invalid.
- Book: dollar-neutral long-short on the extreme 5/5 names, Barroso–Santa-Clara vol scaling to 15% (63-day lagged std, leverage cap 2), 10 bps costs, annualised one-way turnover reported separately.
- Own null = signal-side vol-matched shuffle of scores within date × vol quintile, 15 replicates, no retrain. A step beats its own null if ≥4/5 seeds have RankIC > that seed's null p95.

## Integrity

- Features at t use only data through t. Unit test: corrupting bars after t must not change features at t.
- No survivorship: delisted names remain in the PIT universe until their last available date; late listings do not appear before they exist. Unit test covers both.
- Permutation-equivariance unit test: permute the asset axis of the input, the output permutes within numeric tolerance.

Mechanical, no post-hoc adjustment. Nothing adopted.

