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
