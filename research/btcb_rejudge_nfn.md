# Re-judgement of the cached NFN arms on the repaired metric

**ANALYSIS ONLY.** No arm retrained, no threshold changed, nothing adopted.
Three quantities that had never been computed for these arms.

## 1. Is NFN v1's RankIC gain real?

Paired per-date delta versus the frozen spread, Newey-West lag 14, 2473 dates:

| arm | ΔRankIC | NW-t | Δoverlap(top) | NW-t | Δasymmetry | NW-t |
|---|---|---|---|---|---|---|
| NFN v1 (7.c) | **+0.0120** | **+2.69** | −0.0016 | −0.38 | −0.0305 | −4.66 |
| NFN v2 (7.e) | **+0.0126** | **+2.72** | −0.0051 | −1.15 | −0.0305 | −4.75 |

The RankIC gain is real and positive at t≈2.7 — but **below the Harvey-Liu-Zhu hurdle of
3.0–3.4** that applies given ≥7 phases of arms tested on this panel. Verdict: **suggestive,
not established.** On the tail it is flat (overlap t=−0.38) and significantly **worse** on
asymmetry (t=−4.66).

## 2. Every arm is a loser-detector, including the production signal

| arm | RankIC | top-decile overlap | **bottom-decile overlap** | asymmetry |
|---|---|---|---|---|
| frozen spread | 0.1622 | 0.0817 | **0.2929** | −0.2112 |
| NFN v1 | 0.1742 | 0.0801 | **0.3217** | −0.2416 |
| NFN v2 | 0.1749 | 0.0765 | **0.3182** | −0.2417 |

The production signal catches **29.3% of the realised bottom decile and 8.2% of the top**.
The NFN arms are *better* loser-detectors still (0.322) and no better at winners. Asymmetry is
strongly negative for every arm, with t ≈ −22 to −26. This is not a defect of one model; it is
what the data supports.

## 3. The fitted-null baseline kills the overlap comparisons — including R1

84 cells (28 folds × 3 within-date label shuffles), LightGBM, early stopping on shuffled labels:

| statistic | fitted null mean | fitted null p95 | E[k/n] chance |
|---|---|---|---|
| top-decile overlap | **0.1109** | **0.1674** | 0.0942 |
| RankIC | 0.0095 | 0.0797 | — |

RankIC behaves correctly under the null (mean 0.0095 ≈ 0), which validates the null build.
**Top-decile overlap does not**: a model that has learned nothing scores 0.1109, well above
`E[k/n]` = 0.0942, because any score that puts extreme values on extreme-volatility names
inherits above-chance winner capture.

Consequences, all decisive:

- **Every real arm scores BELOW the fitted-null overlap mean**: frozen 0.0817, v1 0.0801,
  v2 0.0765 versus 0.1109.
- **`dist_high_90` (the R1 headline) scores 0.1459, below the fitted-null p95 of 0.1674.**
  Its advertised "+0.0527 versus chance 0.0929" was measured against `E[k/n]`, which is the
  wrong reference for a fitted model. **R1 is dead as specified** and must not be run on that
  justification.
- `PHASE4V2_OVERLAP_NULL_CENTER = 0.10` is wrong twice over: the chance rate is 0.0942, and the
  correct reference for a *fitted* arm is 0.1109.

## 4. What this settles

- The neuro-fuzzy architecture is **not** the failure. It produced the best whole-list ranker in
  the programme (+0.0120 RankIC, t=+2.69), which the old battery could not see because
  `tail_ic_top` conflates ranking with tail capture.
- The neuro-fuzzy architecture is **not** the solution either. It buys nothing on the tail.
- No arm in this programme — production included — beats a label-shuffled model at picking
  winners. The right tail is not being captured by anything, and the honest reading is that at
  h=14 on daily price/volume it is not there to capture.
- The measured information is in the **left** tail, by a factor of ~3.6× in overlap
  (0.29 vs 0.08), and the ledger already records short-leg Sharpe 1.637 versus long-leg 0.770.
