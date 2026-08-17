# BTC-BEATER: Why It Doesn't Work, and What To Do

**Verdict in one sentence:** you have been running a whole-list ranker, judging it with a whole-list metric wearing a tail costume (`tail_ic_top` correlates +0.96 with RankIC and −0.02 with actual winner capture), against a benchmark it is 70% correlated with by construction, on a data perimeter that contains loser-information and volatility but almost no winner-*direction* information — and the one candidate that breaks all four of those problems simultaneously has never been tested.

---

## 0. Adjudication: which layer is the problem

The evidence, not priors, assigns weight as follows.

| Layer | Verdict | The number that decides it |
|---|---|---|
| **METRIC** | **Primary cause. Decisive.** | Across 36 (fold × fixed-score) cells: Pearson(`tail_ic_top`, RankIC) = **0.9586**, Spearman = **0.9812**; Spearman(`tail_ic_top`, monster) = **−0.0246**. The judged statistic is whole-list RankIC and is rank-orthogonal to winner capture. On fold 24, the score with the *highest* `tail_ic_top` (−vol, 0.3848) captures **1.1%** of top-3 winners; the score with the *lowest* (+vol, −0.1665) captures **27.5%**. |
| **MODEL / OBJECTIVE** | **Real, second-order, specific.** | The model's within-vol-quintile overlay is **large but sign-unstable**: +0.0565 tail-IC on fold 5 (the one fold it wins), −0.0799 / −0.0680 / −0.1188 on folds 15/21/24. Magnitude is 5.7×–11.9× the 0.010 decision bar. Separately: `p_top` has RankIC −0.008 while `−p_bot` carries **96.4%** of the spread's RankIC — the "twin head" is one head. |
| **DATA / INFORMATION** | **Real and binding for winner *direction*; NOT binding for top-decile *capture*.** | All 33 features carry **0.00498 bits** about the top-decile label = **1.0%** of its 0.499-bit entropy; best achievable top-decile AUC **0.5754**; best of 528 additive pairs (0.5450) is *worse* than the best single (0.5558). Right-tail feature separation mean \|AUC−0.5\| = **0.040** vs **0.119** for the left tail (3.0×). 62.1% of the winner's +0.3113 14d excess arrives on **one day** (+0.1934); label rank-autocorr at lag 14 = **+0.0166**. *But*: the perimeter's achievable top-decile overlap is **0.143–0.149** vs chance 0.0929 vs the frozen spread's **0.0932**. There is +0.050 of overlap the production signal is not collecting. |
| **TEST / NULL** | **Three real defects. None flips the verdict. One unexplained residual.** | Defects: bias clause is `abs(mean − mean) <= bias_lim` (`btcb/phase4b.py:170`) — executed, always True, `n_violate` = 0 in every vol-matched phase since 4.b; arms differ in isotonic calibration and warm-start (`nfn/train.py:180,252-253`; `nfn_htsk/train.py:223-224`; `nfn_htsk/nulls.py:50`); Stouffer divides by between-replicate sd (permutation sensitivity) not date-sampling SE. Correcting them moves Stouffer −3.55 → −4.55 (paired SE) or → −2.05 (unpaired NW). **Sign does not flip either way.** |

**The layer that is *not* the problem: fold selection.** Verified and refuted — see §2.

---

## 1. Why it doesn't work — the five findings that survive adversarial verification

### 1.1 The judged metric is not a tail metric (METRIC — decisive)

`tail_ic_top` restricts to the model's own top half and computes Spearman there. Three independent measurements say it is RankIC in disguise:

- Across 36 (fold, fixed-score) cells: r = 0.9586 with RankIC, Spearman −0.0246 with monster capture.
- Range restriction accounts for most of the level: the frozen score scores **0.16318** on a *random* half (≈ its whole-list RankIC 0.16223) but **0.06899** on its own top half. 58% of the apparent "tail deficit" is the conditioning, not tail blindness.
- The conditioning choice is arbitrary and larger than the bar: judged delta (NFN − frozen) is **−0.01071** on own-half, **+0.00500** on a common (frozen) half, **−0.00262** on a random half. Swing 0.0157 > the +0.010 acceptance bar.

**The clincher is internal to the ledger:** in Phase 7, under the *identical* vol-matched null, same run, same data, `monster` returned **GREEN at Stouffer z = +7.039** while `tail_ic_top` returned **PARKED at z = −2.235**. Same null. Different metric. Opposite verdict. The null is not what has been killing the phases — the metric is.

**Consequence:** every "the point estimate improved but clause (c) failed" phase was optimising a whole-list quantity while claiming to work on the tail, and being judged on a quantity that mechanically rewards the low-vol tilt (see §1.3).

### 1.2 The battery is a *magnitude* battery, and passing it loses money (METRIC — decisive)

Independently reconstructed: an LGBM trained on the **top-decile label** (never tried in-repo — `grep y_top10` across `btcb/`, `nfn/`, `nfn_htsk/` returns nothing) **PASSES** the house's own clause (c) at Stouffer z = **+5.40** (exceed 3/4) on overlap and **+5.27** on tail-IC, where the twin-quintile production objective FAILS at z = **+0.47** (exceed 0/4). Reconstruction fidelity: fold-24 spread tail-IC 0.3239 vs published 0.3199; fold-21 0.1096 vs 0.1100.

And then it loses money:

| | frozen spread | top-decile-label arm |
|---|---|---|
| Spearman vs **signed** excess | +0.1560 | **−0.0289** |
| Spearman vs **\|excess\|** | −0.2498 | **+0.1210** |
| top-decile overlap | 0.0969 | 0.1482 |
| **bottom**-decile overlap | 0.0535 | **0.1799** |
| **asymmetry (top − bottom)** | **+0.0434** | **−0.0317** |
| crude 14d CAGR (same code, 10bps/side) | **18.3%** | **1.6%** |
| MaxDD | −74.1% | **−88.6%** |

The registered clauses (a) and (c) can be passed by a pure volatility forecaster. This is the single most important fact for pre-registration going forward: **a metric pass is not adoption evidence.**

### 1.3 The production signal is ~70% a low-volatility bet, and volatility predicts tail *membership*, not tail *sign* (MODEL/OBJECTIVE)

Mean per-date rank correlation of the frozen spread with `yz_vol_30_raw` = **−0.7040**, negative on **100.0%** of 2,473 dates. The NFN-HTSK real model is worse: **−0.8207 to −0.8473**. Phase 4.b's own report records −0.6765 for the spread, −0.7979 for TWIN-RANK — measured and never acted on.

Why that caps the tail:

| vol quintile | q1 | q2 | q3 | q4 | q5 |
|---|---|---|---|---|---|
| P(realized **top** decile) | 0.0839 | 0.0684 | 0.0877 | 0.0989 | **0.1246** |
| P(realized **bottom** decile) | 0.0381 | 0.0331 | 0.0560 | 0.1018 | **0.2303** |
| mean 14d excess | −0.0102 | −0.0152 | −0.0238 | −0.0337 | **−0.0688** |

Volatility is a two-sided axis. Maximising RankIC forces the score onto the low-vol side (which is correct for mean return), and that mechanically forfeits the +0.040 of top-decile overlap available to a high-vol tilt. The model places **57.6%** of its top-decile picks in vol quintile 1 and **5.1%** in quintile 5. Clause (a)'s joint demand — tail-IC *and* overlap both up — is close to self-contradictory on this perimeter, because on the vol axis they move in opposite directions.

**This is a genuine objective conflict, not a capacity failure.** No model class inside `Stage-S` resolves it, because it is a property of the target, not the estimator.

### 1.4 The vol-matched null is a *fitted low-volatility benchmark*, correctly implemented, correctly reporting (TEST — mis-named, not broken)

Verified to machine precision:

- `_shuffle_labels` (`nfn/train_v1.py:41-62`, `nfn/train.py:157-176`) permutes jointly within (date, vol quintile). Measured on the real pack, 1,995 date×bucket cells: max \|Δ cell mean\| = **1.19e-07** for y_top/y_bot/excess, and **exactly 0.0** for the twin target y_top−y_bot. Within-cell Spearman(original, shuffled) = **+0.0045**.
- Bucket recovery is not "almost perfect", it is **exact**: the Stage-S feature `yz_vol_30` is the within-date z-score of the bucketing variable `yz_vol_30_raw`, so per-date bucket agreement = **1.000000** across all 3,370 dates.
- A retrained null replicate (7.c, fold 24, seed 101) reproduced the cached value **bit-for-bit** (0.40281493189486545) and its OOS score has per-date Spearman with `yz_vol_30_raw` of **−0.9587**. The null *is* an inverted volatility ranker.
- A zero-parameter −vol signal reproduces the nulls across three phases: r = 0.990 (7.c), 0.904 (7.e), 0.961 (4v2).

So "null beats real" reads: **the production signal loses to a fitted low-vol factor on a metric that rewards low-vol loading.** That is a benchmark comparison, not a no-skill test — and it is what the pre-registration `PHASE4B_NULL_REGISTRATION` literally says it is ("the null mean per fold becomes the structural reference level"). The verdict has been over-read for four phases.

**Decisive corroboration that this is a metric problem and not a null problem:** apply a *signal-side* conditional permutation to the same H0 — hold each fixed OOS score constant and permute `excess_h14` within date × vol-quintile, 15 shuffles:

| score | real | null mean | Δ | z |
|---|---|---|---|---|
| frozen spread | 0.0684 | 0.0403 | **+0.0281** | **+9.93** |
| −yz_vol_30 | 0.0789 | 0.0742 | +0.0046 | +3.69 |
| 5-level vol step | 0.0807 | 0.0803 | **+0.0004** | **+0.33** |

The frozen spread clears its own vol-matched null by **6× the margin of the one-liner and 70× the step function** — and the step function, which by construction has *zero* information beyond the vol quintile, correctly scores z = +0.33. The retrain-based null and the signal-side null **disagree in sign**, because the retrain null gets to re-fit a *cleaner, de-noised* vol map than the real model's own vol component (it overshoots the model's between-quintile projection by **+0.028 to +0.124** on folds 15/21/24). The retrain design answers "is this model a better vol-map estimator than a model that fits only vol?" The signal-side design answers the question you actually registered.

### 1.5 The right tail is genuinely thin — but the ceiling is +0.050 of overlap above where you are, not zero (DATA)

Winner *direction* at h=14 from daily price/volume is close to unlearnable:

- Total MI of all 33 features about the top-decile label: **0.00498 bits = 1.0%** of H(y) = 0.49907.
- Best top-decile AUC from all 33 via LGBM: **0.5754**. Best single feature: **0.5558**. Best of 528 additive pairs: **0.5450** — *worse than the best single*. Effective rank of the perimeter: **12.35 of 33** (12 features have R² > 0.90 on the other 32).
- Winners are single-day events (62.1% of the move on one day, +0.1934) with no persistence (lag-14 rank autocorr **+0.0166**; P(top decile at t+14 \| top decile at t) = 0.169 vs 0.10 base).
- Positioning block (funding/OI/basis/taker) is **dead**: ΔAUC **+0.0014**, Δoverlap **+0.0006** full OOS; on the 2021+ coverage window ΔAUC +0.0006, Δoverlap **−0.0011** against a +0.015 bar. Best positioning MI (dOI_30) = 0.51 mbit = 0.10% of H(y), **ten times less than the best price feature**. Backfilling 85%→100% coverage cannot change this.

**But the perimeter is not exhausted.** Achievable top-decile overlap from the 33 features is **0.1429–0.1492** against a chance rate of **0.0929** and the frozen spread's **0.0932**. There is +0.050 of overlap sitting unused. The naive way to collect it (train on the decile label) collects *magnitude* and loses money (§1.2). Exactly one candidate collects it with the right sign — see R1.

---

## 2. What the verification pass killed — dropped or restated explicitly

These claims appear in the forensic corpus and **must not be repeated**:

| Claim | Status | Correction |
|---|---|---|
| "Fold 24 is the strongest low-volatility regime in the sample" | **REFUTED** | Fold 24's cross-sectional median 30d vol = 1.051, **rank 19 of 28 ascending**. The lowest-vol fold is 15 (0.649) and its null mean is *lower*. What is rank 1/28 is the **payoff to the low-vol factor** (its own tail-IC 0.368), which is uncorrelated with the vol *level* (Spearman +0.051 across 28 folds). |
| "The four null folds {5,15,21,24} are adversely selected" | **REFUTED** | The parent set was frozen in commit c08e4cc (2026-08-14) under a **plain** shuffle, two days *before* the vol-matched design existed (8c6f42b, 2026-08-16). The only post-hoc choice — dropping {0,9} — ranks **5th of 15** possible drops by resulting vol loading and discarded the 3rd-most vol-loaded fold. The same edit *loosened* the bar (5/6→3/4, 25→15 replicates). Failure reproduces off-set: on the 24 non-null folds the frozen spread beats vol-only on **15/24, mean delta −0.0015**. Only **10/28** folds clear the p95-equivalent bar, so an *unbiased* 4-fold draw fails clause (c) with probability **0.867**. |
| "The frozen spread is monotonically ANTI-correlated with top-decile membership / worse than random at picking winners" | **REFUTED** | On the tradeable (Binance-listed) perimeter, top-decile overlap = **0.09441** vs chance E[k/n] = **0.09299** — *at* chance, marginally above. Not monotone (b0 − b1 = **+0.01185**, bootstrap CI95 [+0.00266, +0.02320], p = 0.008 *in the model's favour*). The deficit exists only on the wider untradeable universe (−0.01088, CI95 [−0.02077, +0.00061], **p = 0.059**) and 78% of it is removed by vol-neutralisation. On every looser winner definition the model beats random: top half 0.601 vs 0.500; **top quintile — its actual training target — 0.217 vs 0.201**; P(beat BTC) 0.412 vs 0.379 (t = +2.20); mean 14d excess −0.0130 vs −0.0315 (t = +3.45). |
| "Overlap 0.0820 and monster 0.0576 sit below coin-flip baselines of 0.0894/0.0887" | **RESTATED** | The chance value is **E[k/n]**, which is perimeter-dependent: 0.0929 unrestricted (mean n = 96.9), 0.0930 Binance-restricted (mean n = 63). `PHASE4V2_OVERLAP_NULL_CENTER = 0.10` (`btcb/constants.py:594`) is wrong by +0.0071 = 47% of the overlap bar. **Monster's chance rate on the tradeable perimeter has never been measured** — do not quote the 0.0576-vs-0.088 gap until it is. |
| "The within-quintile residual — the only thing the null destroys — is worth almost nothing" | **REFUTED, inverted** | On identical cross-sections, an oracle on the destroyed within-quintile residual scores tail-IC **0.694–0.855** vs **0.108–0.276** for the preserved between-quintile axis (2.6–7.2×), and monster **0.694–0.996** vs **0.106–0.341** (2.9–9.2×). On fold 24 the shuffle destroys the component holding **97%** of the monsters and keeps the one holding **11%**. |
| "The vol-matched shuffle preserves MORE than 100% of the model's judged skill" | **REFUTED** | Preservation cannot exceed what is preserved. The null **overshoots** the model's own between-quintile projection by +0.028 to +0.124 — it is a cleaner cold re-estimate, not a preserved copy. The pure between-quintile axis accounts for 20% / 292% / 20% of the null-vs-real gap on folds 15/21/24 and **loses outright on fold 5**. |
| "The model loses to a one-line vol baseline; re-baseline the battery on −yz_vol_30" | **RESTATED — do not act on it** | The raw arithmetic is exact (−yz_vol_30: 0.0789/0.0980/0.1723 vs spread 0.0684/0.0820/0.1622). But under the vol-matched null the ordering **reverses decisively** (§1.4), the spread carries strictly more within-vol-quintile information (**+0.0698, t = 29.7** vs +0.0508, t = 19.0; paired diff +0.0190, block-bootstrap CI excludes 0 at L = 28 and L = 126), and a 50/50 rank blend beats **both** components on tail-IC (0.0854) and RankIC (0.1796). **Do not re-baseline on inverse volatility.** |
| "ORACLE LADDER 2: 166.8pp is recoverable tail information" | **RESTATED** | `tail_pp` is a **linear extrapolation of a strongly convex curve** through only two calibrated points, extended 43% of the way to zero overlap. That `tail_pp` (166.8) exceeds the total gap (104.4) and that "unexplained" goes negative (−10.9) are symptoms of the extrapolation, not findings. The defensible claim is interpolated: lifting overlap 0.092 → 0.160 at unchanged RankIC moves the crude book from 13.9% to ~118% CAGR. **Stop quoting 166.8pp as a target.** |
| "The null's checkpoint-selection leak is the best explanation of the central fact" | **DEMOTED, but keep the fix** | The leak is real and code-cited (`nfn/train.py:222`, `nfn_htsk/train.py:172` pass unshuffled `pack.excess` to `_mean_tail_ic`; null `selected_epoch_mean` 27.3/27.3/4.1/18.1 vs real 7.80). But it cannot be the main story: on fold 24 the null (0.4086) lands within **0.006** of a zero-parameter continuous −vol ranker (0.4027), and on fold 21 the 7.e null (0.1592) lands **below** the analytic vol ranker (0.3123). Worth ≤0.006–0.06, not the verdict. |

**One ledger defect resolved:** the two conflicting frozen-spread baselines (0.0637/0.0944/0.1223 vs 0.0684/0.0820/0.1622, both "n=2473") differ because the first applies `restrict_eval_frame`'s **Binance-listed filter** (mean n = 63) and the second does not (mean n = 96.9). Reproduced exactly: 0.09441 vs the ledger's 0.09440625421215797. **Adopt the Binance-restricted perimeter everywhere** — it is the tradeable one — and restate every historical number against it.

---

## 3. The one thing nobody has explained

Phase 4 v2 used the **plain** within-date shuffle (`btcb/phase4v2.py:767`, default mode, `btcb/model.py:624`), which preserves **no** vol→label loading whatsoever. It still produced inflated nulls on the same folds:

| fold | 0 | 5 | 9 | 15 | 21 | 24 |
|---|---|---|---|---|---|---|
| plain-null mean | +0.0113 | −0.0111 | **+0.1410** | +0.0280 | **+0.1828** | **+0.2313** |
| replicates positive | 14/25 | — | **25/25** | — | **25/25** | **25/25** |
| t vs 0 | +1.01 | −1.27 | **+13.29** | +2.67 | **+15.32** | **+16.40** |

Meanwhile an **information-free random per-date score** on fold 24 scores **−0.0003** and **−0.0037**, sd 0.012 — the estimator is unbiased there. A model trained on labels containing zero information scoring +0.2313 with 25/25 replicates positive is a **19-sigma anomaly** relative to that control. Nothing in the vol story explains it, because the plain shuffle preserves no vol structure.

**The only hypothesis on the table that fits:** the null arm's epoch/SWA/isotonic selection is scored against the **true, unshuffled** forward returns. That would explain both the plain-shuffle inflation *and* why the inflated plain-nulls track the low-vol factor perfectly (Spearman +1.000 with fold vol premium over 6 folds; Pearson +0.963 with the analytic low-vol tail-IC) — selecting a checkpoint on real returns selects for the vol factor.

**This is the one leakage-shaped residual left in the entire corpus and it is one day of work to settle.** See R0b.

---

## 4. Should the vol-matched null be changed? Yes — in four specific ways, none of which weakens it

The integrity risk is real and named correctly: changing the test after four years of failures is exactly how a programme fools itself. Here is the discipline.

### What to change

**(1) Rename it. Zero threshold change, zero integrity risk.**
It is a **fitted low-volatility benchmark**, not a null. Verdict vocabulary changes from `PARKED / CONTAMINATED` to `BEATS-VOL / TIES-VOL / LOSES-TO-VOL`. Every past verdict is restated in that vocabulary in the ledger. This changes no number and no decision — it stops four phases of over-reading.

**(2) Fix the vacuous bias clause. This *tightens* the test — a fix that can only make passing harder is not goalpost-moving.**
`btcb/phase4b.py:170`: replace `abs(mean - mean) <= bias_lim` with `abs(mean - center) <= bias_lim` where `center` is the **analytic vol-only benchmark's** value on that fold, measured and pre-registered:

| fold | 5 | 15 | 21 | 24 |
|---|---|---|---|---|
| continuous −vol | −0.0212 | 0.0931 | 0.3123 | 0.3848 |
| 5-level vol step | 0.0106 | 0.0889 | 0.2584 | 0.3252 |

Under this, 7.c fold 24's null mean of 0.4086 — which is *above* the ceiling the retained information can deliver — correctly registers as **contaminated reference**, which it currently cannot.

**(3) Add a second, genuinely no-skill reference. This *adds* a gate.**
Random per-date scores over the same dates: tail-IC ≈ **0.0000** (measured −0.003 ± 0.012 on fold 24), overlap **0.0929** (per-date E[k/n], not 0.10), monster ≈ 0.088. This is the reference against which contamination is detectable at all — and it is what would have caught §3.

**(4) Replace the *retrain* null with a *signal-side* conditional permutation as the primary, keeping the retrain version as a secondary diagnostic.**
Hold the frozen OOS score fixed; permute `excess_h14` within (date × vol-decile); B = 999; p = (b+1)/(B+1). This is the named design for this H0 (Berrett, Wang, Barber & Samworth, JRSS-B 82(1):175-197; Holdout Randomization Test, arXiv:1811.00645) and it removes **all three** documented arm asymmetries at once by having only one arm — no warm-start difference, no isotonic difference, no checkpoint-selection leak, no cold/warm mismatch, no seed-42-vs-ensemble mismatch. It also costs zero retraining, so B = 999 is affordable where B = 15 (minimum attainable p = 1/16 = 0.0625) is not.

Also: raise the stratification from 5 quintiles to deciles (coarse 5-bin stratification leaves within-bin vol variation the null cannot exploit but the real model can, biasing *toward* false GREEN); run on **all 28 folds**, not 4 (only 10/28 clear the bar; a 4-fold draw is under-powered even with zero selection); and replace the Stouffer √k pooling with a stationary-bootstrap over date blocks of mean length ≥ 2h = 28 days.

### What NOT to change

**Do not weaken the vol-matched comparison and do not re-baseline on inverse volatility.** The signal is 70% a low-vol bet on 100.0% of dates; it *should* lose to a low-vol benchmark on a vol-loaded metric, and that is information.

### The safeguards — six rules, pre-register all of them

1. **Arm-independent justification.** The metric change is justified by a property measurable with **no model fitting and no arm verdict**: Pearson(`tail_ic_top`, RankIC) = 0.9586, Spearman(`tail_ic_top`, monster) = −0.0246 over 36 fixed-score cells. **Publish that table first, before any arm is re-judged.** This is the difference between fixing an instrument and moving a goalpost.
2. **Discrimination check, not a rescue check.** The replacement must still *fail* things known to be null. The signal-side design does: vol-step z = **+0.33**, −vol z = +3.69, spread z = +9.93. If a proposed replacement passes everything, it is a rescue device — reject it.
3. **Re-run every past arm and publish demotions.** Including the Phase 2.c frozen spread itself. **If the new battery demotes nothing, it is not an instrument.**
4. **Both batteries in the ledger, forever.** Old and new verdicts on every future phase.
5. **Metric passes are not adoption.** Adoption requires a **Binance-executable, cost-charged P&L improvement**. The proof this rule is necessary: the top-decile-label arm passes clauses (a) and (c) and delivers CAGR 1.6% / MaxDD −88.6% versus 18.3% / −74.1%.
6. **Multiplicity ledger + phase budget.** Count every arm ever run on this panel (≥7 phases), apply Romano-Wolf stepdown or Hansen SPA across them, and use a Harvey-Liu-Zhu t-hurdle of **3.0–3.4**, not p < 0.05. Pre-commit to **three** further phases; if none clears, the right-tail programme closes.

---

## 5. Recommendations, ranked by expected value per unit effort

### **R0 — Repair and re-register the battery. DO THIS FIRST.**

**Mechanism:** everything in §4, plus: primary tail gate becomes **top-decile overlap** (centre = per-date E[k/n] = 0.0929, not 0.10) **AND asymmetry = top-decile overlap − bottom-decile overlap** (bar +0.015, the only leg that is adequately powered: paired SE 0.00492, MDE 0.0122 < 0.015). `tail_ic_top` is demoted to a reported diagnostic with **no bar** — its MDE is 0.0291 against a 0.010 bar, giving a **19.7% false-pass rate for a true-zero arm** and 50% power at the registered effect. Clause (b) changes from range-of-3-seeds ≤ 0.010 (which requires sd ≤ 0.0059 against an observed 0.01045; E[range] = 0.0177, i.e. near-unpassable by construction) to **sd over ≥10 seeds ≤ 0.010**. All metrics reported additionally **vol-neutral** (per date, residualise score and excess on vol rank; adding 1.00·h·σ²/2 zeroes the vol–excess relation exactly, −0.1758 → −0.0006 over 2473 dates), so a vol-only model scores 0 by construction.

**Expected effect (source):** no alpha. Effect is on **verdicts**. Two arms are immediately re-adjudicated: Phase 7 `monster` (already GREEN at z = +7.039 under the unmodified null) and Phase 4 v2 **LambdaRank**, which cleared *both* registered deltas (Δtail-IC **+0.0164**, Δoverlap **+0.0230**) with a **positive** Stouffer z = +1.348 and died on a bias check that we now know was judged against a plain-shuffle null inflated to +0.2313 on fold 24. **"RANK head BARREN" is not established — restate it as UNJUDGED.**

**Effort:** 2–3 days.

**Kill criterion:** recompute Spearman(`tail_ic_top`, monster) and Pearson(`tail_ic_top`, RankIC) across **all 28 folds × ≥8 fixed scores**. If \|Spearman with monster\| > 0.5 **or** Pearson with RankIC < 0.80, the metric is not misnamed, the re-registration is unjustified, and it is reverted in full.

### **R0b — One-day audit: the plain-shuffle inflation (§3)**

**Mechanism:** re-run one Phase 4 v2 plain-shuffle null cell on fold 24 with (i) `_mean_tail_ic` fed the **shuffled** excess, (ii) isotonic fitted on shuffled labels in the null arm, (iii) early stopping scored on shuffled inner-holdout labels.

**Expected effect:** if the null mean collapses from +0.2313 toward the random-score control (−0.003 ± 0.012), the checkpoint-selection leak is confirmed and **every null-based verdict since Phase 4 is void and must be re-run**. If it does not collapse, there is genuine contamination in the fold construction and that becomes the top priority ahead of all modelling.

**Effort:** 1 day. **This is the highest-information-per-hour item in the whole plan.**

**Kill criterion:** null mean on fold 24 must fall below **+0.05** (4 sd above the random control). If it lands in [0.05, 0.15], the leak explains part of it and a full leakage audit of `make_expanding_folds` / purge-embargo is triggered. If it stays above 0.15, stop all modelling and audit for leakage.

### **R1 — Pre-registered replication of `dist_high_90` on the Binance perimeter. THE FIRST ACTUAL EXPERIMENT.**

**Mechanism:** distance from the 90-day BTC-denominated high. A proximity-to-breakout measure, constructionally near-orthogonal to the vol axis. It is the **only** measured candidate that combines near-ceiling top-decile capture with the *right* sign.

**Expected effect (source — in-house measurement, `il_a5/a12/a13`):** top-decile overlap **0.1459** vs frozen spread 0.0932 (Δ +0.0527, bar +0.015) against a perimeter ceiling of 0.1429–0.1492 and chance 0.0929 — i.e. it collects essentially all the available overlap. Asymmetry **+0.0259** (top 0.1459 > bottom 0.1200) — it does *not* have the magnitude-forecaster signature. Vol-matched null (60 shuffles): overlap real 0.1459 vs null 0.0987 / p95 0.1017, **z = +26.1**; tail-IC z = +12.9. Mean 14d excess of picks **+2.76%** vs +1.90%. Crude book on CMC prices, 10bps/side: CAGR **90.8%** / MaxDD −77.9% / Sharpe 0.682 vs the same code's 18.3% / −74.1% / 0.516 for the frozen spread. External corroboration: FORGE's census used `dist_high_28` as its most-frequent primitive (×137); CTREND (Fieberg et al., JFQA 60:3116, 2025) builds the same indicator family and gets top-100 H−L 3.39%/wk (t = 4.49), long-leg dominated (H +3.79%, L −0.39%).

**Effort:** 3–5 days. The feature already exists; the work is the Binance replay, the new battery, and the multiplicity correction.

**Kill criteria — all four pre-registered, all four binding:**
1. **Multiplicity.** It was selected post-hoc from 33 features on OOS AUC. Apply Romano-Wolf stepdown across all 33. Its vol-matched-null one-sided p must survive at family-wise α = 0.05.
2. **Money, on Binance.** Net of 10bps/side on Binance executable prices, CAGR must beat the frozen spread's Binance number (13.9%) by **≥ +15pp** AND MaxDD must not exceed **−80%**.
3. **Asymmetry.** (top-decile overlap − bottom-decile overlap) **≥ +0.015** on the full frame and ≥ 0 on **≥ 20 of 28** folds.
4. **No lookback tuning.** If it passes on CMC and fails on Binance, record **PRICE-SOURCE-DEPENDENT** and kill. **Do not re-tune the lookback (28/60/90/120) to rescue it.** That is precisely how this becomes a 34th overfit feature.

### **R2 — Unbundle the twin head; test `p_top` for the long leg. Cheap, and expected to fail.**

**Mechanism:** `p_top` has RankIC −0.008 and per-date correlation with vol of **−0.008** (orthogonal), while `−p_bot` carries **96.4%** of the spread's 0.156 RankIC and 0.683 of the vol tilt. Spread vs `−p_bot` per-date corr 0.848; spread vs `p_top` 0.114. Subtracting a dead head from a live head adds noise. `p_top` alone gets overlap **0.1394** / monster **0.1359** vs the spread's 0.0820 / 0.0576.

**Pre-register the suspicion, not the hope:** `p_top`'s profile (high overlap, ~zero RankIC) is the exact profile of known magnitude proxies on this frame — `uncertainty` = p_top+p_bot gets overlap 0.153 / monster 0.217 with RankIC **−0.13**; raw `ret_14` gets overlap 0.158 / monster 0.204 with RankIC **+0.009**. The honest prior is that `p_top` is a volatility forecaster in disguise.

**Effort:** 2 days — everything is cached at Phase 2.c.

**Kill criterion:** asymmetry (top-ov − bottom-ov) of `p_top` must be **≥ +0.015** on the full frame and ≥ 0 on **≥ 20/28** folds. If ≤ 0, record **MAGNITUDE-ONLY**, delete the "route p_top to the long leg" idea permanently, and do not revisit it in a later phase under another name.

### **R3 — Intraday realized-variance decomposition. The highest-value DATA move, honestly budgeted.**

**Mechanism:** the entire volatility block of Stage-S is Yang-Zhang from **daily OHLC** (`btcb/phase4b.py:43-48` resolves to `yz_vol_30`). Lee & Wang (JFQA 60(4) 2025, 1859–1890, doi:10.1017/S002210902400022X, open access; 100 coins, Kaiko 15-min bars) show on essentially your universe that total realized variance predicts weekly returns at **t = −7.77** (adj R² 0.115) while **volatility from daily returns on the same coins is insignificant (t = −0.86)** — they explicitly reproduce Liu-Tsyvinski-Wu's null with daily data. At the **two-week** horizon (Table 6, exactly h = 14): positive-jump variance **−2.693 (t = −5.05)**, jump-robust variance **−0.169 (t = −2.19)**. Build RS+/RS−, SJV, RSK, UPSHARE, and an intraday MAX from Binance 15-min klines.

**Expected effect, honestly:** this improves the **vol axis** — the thing you already have — not winner direction. The signed decomposition (RS+/RS−) is the only construction that encodes return *asymmetry*, which is mechanically what a direction-of-tail signal needs and which daily OHLC cannot express. But: none of the source papers reports precision@k or top-decile capture, and the crypto realized-moment evidence is next-**day**, not h=14. Amaya et al. (JFE 118(1):135-167) realized-skewness weekly decile spread is **19 bps/week gross** in US equities. **Do not budget a tail fix from this.**

**Effort:** high — 15-min klines for ~171 symbols × 8 years, PIT alignment, new feature pipeline.

**Kill criteria — two stages:**
- **Stage 1 (cheap, no null):** the block must lift top-decile overlap by **≥ +0.010** AND asymmetry by **≥ +0.010** vs the 33-feature baseline on the tradeable perimeter, walk-forward. **If Stage 1 fails, kill. No per-feature rescue attempts.**
- **Stage 2:** full repaired battery.
- **Horizon kill:** if Δoverlap at h=1 is ≥ +0.02 but decays to < +0.005 by h=14, record **HORIZON-DECAYED** and stop. **Do not re-tune h to fit the signal.**

### **R4 — CTREND as an estimator change (not a feature change).**

**Mechanism:** Fieberg, Liedtke, Poddig, Walker & Zaremba, JFQA 60 (2025) 3116–3153, doi:10.1017/S0022109024000747. Four specific differences from your pooled LightGBM, each a tail-protecting prior: (i) rank-transform every indicator to [−0.5, 0.5]; (ii) a **separate univariate Fama-MacBeth cross-sectional regression per indicator**; (iii) combine by **sign-constrained (θ ≥ 0) elastic net**, then **simply average** the survivors rather than θ-weight them; (iv) fit on a **rolling 52-week window** with **value-weighted** least squares, not expanding folds with equal-weighted loss.

**Expected effect (source):** their Table 8 Panel A, **Top100 column** (100 largest coins — your universe): H−L **3.39%/wk (t = 4.49)**, α_LTW 2.19% (t = 3.53), monotone quintiles, **long-leg dominated** (H +3.79%, L −0.39%). Net of 50/60bps: 1.90%/wk. Breakeven TC 1.25%, turnover 68%/wk. **This falsifies the strong reading of "PRICE-VOLUME TAIL CEILING"** — a price/volume-only signal does produce a monotone, long-leg-heavy right tail in exactly this universe. **Caveats to pre-register:** weekly horizon not 14d; quintiles not deciles; value-weighted not equal; they report no precision@k.

**Effort:** medium — 1 week.

**Kill criterion:** on the identical 28 folds, the CTREND-style estimator on the **existing 33 features** must produce Δtop-decile overlap **≥ +0.015** AND Δasymmetry **≥ +0.010** vs the frozen spread. If Δoverlap < +0.005, the estimator change buys nothing on this perimeter, the "TRANSLATION" verdict is falsified for this route, and it closes.

### **R5 — Reweight the product toward the leg where the information actually is.**

**Mechanism:** the measured information is in the **left** tail. Feature separation: mean \|AUC−0.5\| **0.119** (bottom decile) vs **0.040** (top decile) — 3.0×, with 16 of 19 features separating losers better. Best left-tail feature `idio_vol_60` AUC **0.7377**; best right-tail feature `max_ret_14` AUC **0.5587**. The spread's local IC is **0.1086** in its most-disliked bucket vs 0.018–0.039 elsewhere — it is a **loser-detector**. Its picks land in the realized bottom decile **0.0345** of the time vs 0.0929 random: **2.7× disaster avoidance**, which the current battery does not measure at all. The ledger already records **universe−short Sharpe 1.637** (mean share 0.76) vs **long−universe 0.770** (0.24).

Seven phases have attacked the half of the distribution the data does not see, while the half it does see delivers Sharpe 1.637.

**Effort:** low — 3 days on cached predictions.

**Kill criterion:** net of Binance perp funding and borrow, and with an explicit short-squeeze stress (worst 5 days), the short-tilted book must beat the current book's Sharpe by **≥ +0.30** with **no worse MaxDD**. If the 1.637 is a gross number that does not survive funding, record **GROSS-ONLY** and close.

---

## 6. Closed permanently — with the number that closes each

| Line | Closing number |
|---|---|
| **Positioning block (funding/OI/basis/taker)** | ΔAUC **+0.0014**, Δoverlap **+0.0006** full OOS; 2021+ window ΔAUC +0.0006, Δoverlap **−0.0011**, vs +0.015 bar. Positioning alone AUC 0.5133. Best MI (dOI_30) 0.51 mbit = 0.10% of H(y). **Coverage was never the constraint.** *(Three of the five literature investigations recommended this as the next fork. They are wrong; the measurement exists and is negative.)* |
| **More hand-crafted daily price/volume features** | Effective rank **12.35 of 33**; best of 528 additive pairs (0.5450) **worse** than best single (0.5558); 12 features have R² > 0.90 on the other 32. The space is spanned. |
| **DIR / focal / class-balanced / logit adjustment** | Post-hoc logit adjustment is a per-class additive shift = monotone transform ⇒ cross-sectional precision@k **unchanged by construction**. In-house DIR arm: Δtail-IC **−0.0142**. Record as a theoretically predicted null, not an empirical surprise. |
| **EVT-for-tails (GBEX / ERF / EQRN)** | Built for τ→1 extrapolation; their own authors report no advantage at τ = 0.8–0.9. Top-decile-of-100 is τ = 0.90, inside the data range. |
| **Another model class on Stage-S (TabM, RealMLP, transformers, NFN, HTSK, FORGE)** | Perimeter's top-decile AUC ceiling from **all 33 features** is 0.5754 (MI = 1.0% of H(y)). Best published tabular-DL gain over tuned GBDT is parity + ensembling, **+0.002–0.005 IC** (TabM arXiv:2410.24210; RealMLP arXiv:2407.04491; TabArena arXiv:2506.16791) — below your bar. **Closed unless the perimeter changes.** |
| **Knockoffs as a factor-mining gate** | FORGE returned 0/1 pass. FDR control cannot manufacture power; with zero discoveries there is nothing to filter. *(The CRT machinery is worth importing — into the null, per R0, not into the miner.)* |
| **Per-regime retraining** | ~176–270 effective independent observations total at h=14 (the equity tables already report n = 176). Three regimes ⇒ 60–90 per regime against 33 features. **Refused on power grounds without being run.** |
| **`tail_ic_top` as an acceptance gate** | r = 0.9586 with RankIC; MDE 0.0291 vs a 0.010 bar; 19.7% false-pass for a true-zero arm. Diagnostic only, no bar. |

---

## 7. The honest ceiling, and the stop rule

**Is the right tail predictable from daily price/volume?** Two different questions with two different answers, and conflating them is what has cost seven phases.

- **Winner *direction* at h=14: no, and the number is 1.0%.** All 33 features carry 0.00498 bits about the top-decile label out of 0.49907 bits of entropy. Best achievable AUC 0.5754. 62.1% of the winner's move is a single day (+0.1934) and the label has zero persistence (lag-14 rank autocorr +0.0166). **No state variable observed at daily frequency forecasts a +19.3% single-day idiosyncratic jump fourteen days ahead.** Any future proposal framed as "predict which name will be a top-decile 14-day winner" should be refused on this number alone.
- **Top-decile *capture* with the right sign: yes, by ~+0.050 of overlap, and you are collecting none of it.** Ceiling 0.1429–0.1492; chance 0.0929; frozen spread **0.0932**. The reason you collect none of it is not the data — it is that the RankIC objective forces a −0.70 vol tilt onto a target whose top decile is high-vol (P(top decile \| q5) = 0.1246 vs 0.0684 at q2). That is a **model/objective** failure sitting on top of a real data ceiling.

**Programme stop rule, pre-register it now:** if **R1** (`dist_high_90` on Binance with all four kill criteria) and **R3 Stage 1** (intraday block) both fail, the right-tail programme **closes**. Effort redirects to R5 (the short leg, where the measured information is: 0.119 vs 0.040 feature separation, Sharpe 1.637 vs 0.770) and to construction/exposure work on the existing signal. No fourth model class, no fifth feature family, no re-tuned lookback.

---

## 8. What to do Monday morning

**In this order, and do not start R1 until R0 and R0b are published:**

1. **R0b (1 day).** Re-run one Phase 4 v2 plain-shuffle null cell on fold 24 with the null's checkpoint/isotonic/early-stopping selection fed **shuffled** labels. This settles the only unexplained anomaly in the entire corpus. If the +0.2313 does not collapse below +0.05, stop everything else and audit for leakage.
2. **R0, step 1 only (half a day).** Publish the arm-independent metric table — Pearson(`tail_ic_top`, RankIC) and Spearman(`tail_ic_top`, monster) over 28 folds × ≥8 fixed scores — **before touching any registration**. That table is the entire integrity case for changing the battery. If it does not replicate, nothing else in this memo proceeds.
3. **R0, remainder (2 days).** Re-register per §4 and §5-R0, re-run all past arms through both batteries, publish the full table **including demotions**, and restate the ledger on the Binance-restricted perimeter with E[k/n] centres.
4. **R1 (3–5 days).** `dist_high_90`, Binance prices, four pre-registered kills.

The single most important line in this memo: **the same vol-matched null, on the same Phase 7 run, returned GREEN at z = +7.04 on `monster` and PARKED at z = −2.24 on `tail_ic_top`.** The null was never the thing that was broken.