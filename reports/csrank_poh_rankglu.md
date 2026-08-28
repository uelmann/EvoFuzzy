# CSRANK ablation — Poh (2021) + RankGLU (Xiao 2026)

**BACKTEST AND ANALYSIS ONLY.** Nothing adopted.

A1 ran first and alone. Later steps run only if registered in this table.

| step | RankIC | NW-t | folds+ | Sharpe gross | Sharpe net | maxDD | turnover_ann | beats own null |
|---|---|---|---|---|---|---|---|---|
| a1 | 0.0976 ± 0.0017 | 16.39 ± 0.24 | 18.00 ± 0.00 | 0.5312 ± 0.1764 | 0.0348 ± 0.1600 | -0.4577 ± 0.0590 | 40.82 ± 1.53 | **YES** |
| a0 | 0.0992 ± 0.0017 | 16.54 ± 0.18 | 18.00 ± 0.00 | 0.7374 ± 0.1739 | 0.2483 ± 0.1773 | -0.3802 ± 0.0394 | 40.12 ± 2.13 | **YES** |

## A0 vs A1 (does attention beat CS z-score?)

**NO** — A0 RankIC 0.0992±0.0017 vs A1 0.0976; mean-std 0.0975 vs A1 mean; folds+ 18.0 vs 18.0; higher=True stable=False folds=True

If NO, the ladder stops. RankGLU (A2) and Poh stage 4 (A3) are not run. Attention is not adding a stable cross-asset interaction beyond normalisation.

Published A0 reference bar: RankIC 0.0803, NW-t 7.80.

STOP_LADDER=TRUE
REASON=A0 RankIC 0.0992±0.0017 vs A1 0.0976; mean-std 0.0975 vs A1 mean; folds+ 18.0 vs 18.0; higher=True stable=False folds=True

## Equity (same 5/5 LS book, 10 bps, Barroso–Santa-Clara 15%, lev cap 2)

Mean of the five seed paths, start=1. No retrain; rebuilt from saved scores.

| step | mean net last | mean gross last | mean-net maxDD |
|---|---|---|---|
| a1 | 0.959 | 1.684 | -0.425 |
| a0 | 1.224 | 2.124 | -0.359 |

Charts: `charts/csrank_a1_equity.png`, `charts/csrank_a0_equity.png`, `charts/csrank_a0_vs_a1_equity.png`.
Gross is positive; 10 bps and ~41/year turnover eat most of A1 and a large part of A0. The RankIC stop rule is unchanged: attention does not beat z-score stably. Nothing adopted.
