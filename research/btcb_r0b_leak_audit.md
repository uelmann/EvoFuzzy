# R0b — Plain-shuffle null audit (Phase 4 v2, fold 24)

**ANALYSIS ONLY.** No threshold changed, no verdict revised, nothing adopted.

## Question

The research corpus flagged one unexplained anomaly: Phase 4 v2's **plain** within-date label
shuffle — which preserves no volatility structure — still produced inflated null means
(fold 24 = +0.2313, 25/25 replicates positive, t = +16.40) against a random-score control of
−0.0003 ± 0.012. The proposed explanation was a checkpoint-selection leak: the null arm choosing
its stopping point against true, unshuffled returns.

## Result 1 — the proposed mechanism does not exist in the arm where the anomaly was measured

`btcb/model.py:388-393` shuffles **both** `inner_tr` and `inner_ho`, and `dvalid` is built from
the shuffled `inner_ho` (line 399). LightGBM early stopping therefore already scores on shuffled
labels. The checkpoint leak is real in the **NFN** arm (`nfn/train.py:222`, `nfn_htsk/train.py:172`
pass unshuffled `pack.excess` to `_mean_tail_ic`) but **not** in the Phase 4 v2 LightGBM arm.

The isotonic asymmetry (`btcb/model.py:442`) is real but **cannot** affect any judged number:
isotonic regression is a monotone map fitted globally, so it leaves every within-date rank
unchanged, and every judged metric (tail-IC, overlap, monster, RankIC) is rank-based.

## Result 2 — tie-breaking is real, is a genuine defect, and is NOT the explanation

Both selections in the judged metric resolve ties by row order: `_half_ic` uses
`rank(ascending=False, method="first")` and `_decile_ids` uses `nlargest`
(`btcb/oracle_ladder2.py:138, 57`). Frames arrive sorted by `(date, id)`, and CMC `id` is
assigned by listing order, so ties are silently resolved into an age/size/low-volatility bet.

Degenerate scores through the house metric on fold 24's real cross-sections:

| score (zero return information) | tail-IC top | overlap | RankIC |
|---|---|---|---|
| constant (all ties) | nan | **0.1587** | nan |
| id ascending (pure row order) | **0.1962** | 0.1587 | **0.1649** |
| random continuous | 0.0255 | 0.0879 | 0.0006 |

Coin-id order alone reproduces essentially the frozen spread's whole-list RankIC (0.1649 vs
0.1622), and its across-fold profile (24: 0.196, 21: 0.158, 15: 0.088, 5: −0.010) tracks the
published null means (0.2313, 0.1828, 0.0280, −0.0111).

**But retraining says the effect is small.** Five plain-shuffle null replicates per fold,
identical metric, ties resolved by row order versus at random:

| fold | as coded | random tie-break | difference |
|---|---|---|---|
| 24 | +0.0027 | +0.0096 | 0.007 |
| 21 | +0.0099 | +0.0115 | 0.002 |
| 15 | −0.0476 | −0.0440 | 0.004 |
| 5 | −0.0305 | −0.0308 | 0.000 |

Tie-breaking is worth ~0.007, not 0.23. **Hypothesis rejected.** The defect should still be
fixed (it makes any degenerate score score like a size factor), but it did not cause the
anomaly.

## Result 3 — the published inflation does not reproduce

An independent clean reimplementation of the same design — same 33 features, same folds, same
90-day inner holdout, joint within-date permutation of the label, LightGBM with early stopping
on the shuffled holdout — gives a **well-behaved** null:

| fold | reproduced plain-shuffle null | published (Phase 4 v2) |
|---|---|---|
| 24 | **+0.0027** | +0.2313 |
| 21 | **+0.0099** | +0.1828 |
| 15 | −0.0476 | +0.0280 |
| 5 | −0.0305 | −0.0111 |

Against R0b's pre-registered kill criterion ("fold-24 null mean must fall below +0.05"), the
reproduction lands at **+0.0027**. A correctly implemented plain-shuffle null on this data
scores ~0, as it should.

**What this establishes:** the inflation is a property of the Phase 4 v2 *implementation*, not
of the shuffle design, and not of leakage in the fold construction — a clean rebuild on the same
folds and features shows no contamination. **What it does not establish:** which line of the
Phase 4 v2 path produces +0.2313. That requires running the original code path and diffing it
against this reproduction, and is the remaining open item.

## Result 4 — a new problem, and it undercuts the R1 recommendation

Top-decile **overlap** of a model fitted to pure noise, versus a random continuous score:

| fold | fitted-null overlap | random continuous | inflated? |
|---|---|---|---|
| 24 | 0.1411 | 0.0879 | yes |
| 21 | 0.1219 | 0.0928 | yes |
| 15 | 0.0891 | 0.1038 | no |
| 5 | 0.0852 | 0.1123 | no |

On two of four folds a model that has learned nothing scores overlap 0.12–0.14 — not from ties
(the low-tie replicates score just as high). The chance baseline for a **fitted** model is
therefore fold-dependent and can sit well above `E[k/n]`.

**Consequence:** the headline R1 number — `dist_high_90` overlap 0.1459 "against chance 0.0929" —
is measured against the wrong reference. It must be re-measured against a **fitted-null overlap
distribution per fold**, not against `E[k/n]`. On fold 24 the fitted-null baseline alone is
0.1411. R1 should not proceed until this baseline is established.

## Status

- Checkpoint-leak hypothesis: **rejected for the Phase 4 v2 arm** (mechanism absent), real but
  bounded in the NFN arm.
- Tie-breaking defect: **confirmed as a defect, rejected as the cause** (~0.007).
- Isotonic asymmetry: **confirmed harmless** for rank-based metrics.
- Published +0.2313: **not reproduced**; open item.
- Fitted-null overlap inflation: **new finding**, blocks R1 as currently specified.
