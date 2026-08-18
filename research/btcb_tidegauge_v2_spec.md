# SPECIFICATION — TIDE-GAUGE v2 (TG2)
## The exposure layer, fitted on the active line, judged against a feature-permutation fitted null

---

## 0. Adjudication

**The judges converged.** All three ranked TIDE-GAUGE first, all three ordered the same build sequence (falsify the premise → ship the zero-parameter grid ensemble → treat the fitted arm as optional), and all three rejected DEEP-TIDE outright. All three independently rejected the cash state in HELM and DEEP-TIDE as an unauthorised mandate change that manufactures a correlation improvement out of a levered short-BTC bet. I adopt all of that.

**Where they disagreed, and what I overrode:**

| Item | Judge position | Ruling |
|---|---|---|
| Build the fitted arm at all? | J1: cancel A2 (proven underpowered). J2/J3: build a modified head. | **Build it, but restructured and re-scoped as a measurement, not a product candidate.** J1's power argument is correct for a *superiority* test and I accept it in full; A2 is not authorised to make a superiority claim. It is authorised to answer a different, resolvable question: *does a head fitted to real relative-line features beat the same head fitted to block-permuted features?* That is a null-clearance question, it resolves at this sample size, and after the exact-surrogate result below it costs ~17 CPU-hours instead of 20+. |
| Head capacity | J2: import HELM's 127 params. | **Overridden. 5 parameters.** 127 parameters against ~5–6 independent regime episodes is DEEP-TIDE's error at a smaller scale. |
| Shrinkage to the grid ensemble | TIDE-GAUGE: soft penalty λ_shr, calibrated on fold 0. | **Overridden. Hard 50/50 convex blend, frozen a priori.** Removes a calibrated hyperparameter (researcher DoF), bounds the downside exactly, and — the non-obvious part — raises ρ(A2, A1) above 0.995, which cuts the paired SE from ~0.15 to ~0.048 and is the single largest power gain available. Shrinkage here is a *statistical-power* device, not just risk control. |
| Fitted-null construction | TIDE-GAUGE N3 (destroy z→δ, ambiguous whether Ḡ is recomputed). J3 flagged the hole. | **Overridden. Use HELM's N1 construction:** circular-block-permute the *feature matrix* z (63d blocks) within fold, leave Ḡ, δ, and the panel untouched, refit end to end. The null replicate is then "A1 plus a head fitted to noise features" — exactly the object A2 must beat. |
| Efficacy feature | TIDE-GAUGE z5 = EWMA of whole-list RankIC. | **Overridden.** Replaced with EWMA of realised **top-10 capture**. The house measured RankIC and capture decoupled (+0.959 vs −0.025); z5 imported the uninformative half. |
| Surrogate fidelity | TIDE-GAUGE: corr ≥ 0.95 over 200 random paths. | **Overridden. Replaced by an exactness proof** (§4). A correlation gate over a broad random population says nothing about local gradient fidelity where the optimiser converges. |
| Sample window | All three designs computed Lo SEs at T = 10y. | **Overridden. T = 6.88y** (first OOS 2019-10-01 per `PHASE2_CYCLES`, panel end ~2026-08). Every t-statistic in all three documents is inflated by 1.21×. |
| "2,500 effective observations" | TIDE-GAUGE's stated central statistical property. | **Struck from the record.** Effective independent 14-day ON observations = 1734 × 0.192 / 14 = **23.8**, inside ~5–6 distinct altseason episodes. |
| HLZ t > 3.0 | J1/J2 treat as binding; J3 and HELM call it vacuous. | **Adjudicated: vacuous as a standalone test, retained as a reported diagnostic.** At T = 6.88y, t = 3.0 requires relative Sharpe **1.94** (solve SR² = (9/6.88)(1+SR²/2)). Nothing in the literature or in-house is near it. Resolution is HELM's: bound the *claim*, not lower the *bar*. |

**Adopted from the losing designs:** HELM's KILL-0 information audit of the exposure target, its 4× cost sweep, its pre-committed claim ceiling, and its 2-state honesty test. DEEP-TIDE contributes nothing but its codebase audit (3/3 verified defects), which is now a Stage-0 prerequisite.

---

## 1. What TG2 is, in one paragraph

The cross-sectional ranker and the entire book construction are frozen byte-identical. TG2 replaces the binary hand gate (`btcb/timing.py::regime_on_off` — three asserted constants over two series, trained by no loss) with a continuous exposure scalar ã(t) ∈ [0,1] that multiplies the slot weight in `run_long_tide`. ã is the 50/50 blend of (A1) a zero-parameter average over the incumbent gate's own 60-point design grid, and (A2) a 5-parameter sign-constrained logistic head on four features of the **alt-minus-BTC active line**, fitted by walk-forward expanding folds directly on the net-of-cost Sharpe of that line. The premise the whole thing rests on — that the gate buys +0.59 of relative Sharpe — is tested first and can kill the phase before any model is written.

---

## 2. Architecture, shapes, parameter count

### 2.1 Frozen (zero parameters changed)
- Stage-S 33 features, twin-head LightGBM, `spread = P(top) − P(bot)`, production RankIC 0.162.
- `run_long_tide`: h = 14 slot ladder, K = 10, `k_enter=10 / k_stay=20`, blowoff r7 > 0.50, `NAME_CAP = 0.10`, forced delist exits, `ALT_BPS = 10`, `BTC_BPS = 2`, BTC park.
- `make_expanding_folds(dates, horizon=14)`: USABLE_FROM 2017-09-30, MIN_TRAIN_CALENDAR_DAYS 730, VAL 90, STEP 90, purge h, embargo h+3. ~27 folds.

### 2.2 One structural change to the backtester: the always-fill ladder
The slot ladder is filled every date regardless of exposure; ã scales the deployed weight and the residual goes to BTC. Under the incumbent, an OFF period *empties* slots, so re-entry treats all names as new (`k_enter=10`); under always-fill, names persist and re-entry uses `k_stay=20`. This is a real behavioural change and it is disclosed, not hidden. It is what makes §4 true. Validity gate G3 below requires `|Sharpe(A0′) − Sharpe(A0)| ≤ 0.10`, where A0′ = the incumbent binary gate run on the always-fill ladder. **All arms are judged on the always-fill ladder against A0′.** A0 (production) is reported for continuity only.

### 2.3 A0 — incumbent
ON iff (EW-top50-alt/BTC ratio > 90d SMA) AND (breadth of PIT-100 above own 50d SMA > 0.50), 5-day OFF hysteresis. Duty cycle 19.2%. Three constants. Zero fitted parameters.

### 2.4 A1 — grid ensemble. **0 parameters.**
Enumerate G = {breadth_thr ∈ (0.40, 0.45, 0.50, 0.55, 0.60)} × {off_hyst ∈ (3, 5, 8, 13)} × {ratio SMA ∈ (60, 90, 120)} = **60 designs**. A0 is a member.

$$\bar g(t) = \tfrac{1}{60}\sum_{k=1}^{60} \mathbb{1}[\text{gate}_k \text{ ON at } t] \in [0,1]$$

Nothing is selected, so A1 carries **zero multiplicity debt**. This is the design's floor and the most likely thing here to help live rather than in backtest: a gate decaying from 1.69 to 0.16 is the signature of a knife-edge hand-tuned threshold triple drifting off its optimum, and enumerate-and-average is the standard fix (CTREND's own 55,296-design nonstandard-errors study is the template: the Lo test is significant in only 79% of designs).

### 2.5 A2 — the fitted head. **5 parameters.**

Active line: `δ(t) = log(1 + r_altEW50(t)) − log(1 + r_BTC(t))`, from the naked always-ON sleeve.

Features, all date-level, one row per date, expanding-window z-scored using only data ≤ t−1 with min 500 days, winsorised ±4, polarity fixed a priori so larger ⇒ more alt exposure:

| | definition | family / source |
|---|---|---|
| z₁ | EWMA_hl21(δ) / RV63(δ) | fast active trend, vol-scaled — Shu & Mulvey active-return construction |
| z₂ | EWMA_hl63(δ) / RV63(δ) | slow active trend |
| z₃ | −EWM-downside-deviation_hl21(δ) | Shu/Yu/Mulvey jump-model feature; matches the measured left-tail asymmetry (mean \|AUC−0.5\| 0.119 vs 0.040) |
| z₄ | EWMA_hl30 of realised **top-10 capture** (mean 14d excess of the 10 names held − mean 14d excess of PIT-100), lagged **h+3 = 17 trading days**, built from the **frozen walk-forward-OOS** `spread` | Sanderink realised-efficacy family, capture half not the RankIC half |

Deliberately **not** included: breadth and the ratio/SMA statistic, because the incumbent's entire family is already the shrinkage prior Ḡ — the head's job is *incremental* information, and letting it re-fit the prior's own inputs would make the null uninterpretable.

Head:

$$w = \operatorname{softplus}(v) \in \mathbb{R}^4_{\ge 0},\quad v \in \mathbb{R}^4,\ \beta_0 \in \mathbb{R} \;\Rightarrow\; \textbf{5 parameters}$$
$$a(t) = \sigma\!\left(w \cdot z(t) + \beta_0\right) \in (0,1)$$

Smoother, frozen: `ã_raw(t) = (1−κ) ã_raw(t−1) + κ a(t)`, κ = 1/3 (5-day pole, matched to the incumbent's 5-day hysteresis; Nystrup/Madsen/Lindström's switch penalty as an inductive bias).

**Hard blend (frozen, ω = 0.5):**
$$A(t) = 0.5\,\bar g_s(t) + 0.5\,\tilde a_{\text{raw}}(t), \qquad \bar g_s = \text{same }\kappa\text{ smoother applied to } \bar g$$

**Deadband:** the traded exposure only updates when `|A(t) − A_traded(last)| > 0.05`. This caps order fragmentation (judge 2's objection: continuous exposure moves alt executions from ~330 days to potentially every day, in smaller clips crossing a wider relative spread).

Deployed: `w_slot = (B_max · A_traded(t) / h) / len(pick)`, then the existing name-cap clip on the tranche sum, residual to BTC. `B_max = 1.0`.

### 2.6 Parameter budget vs sample

| Arm | params | effective independent 14d ON obs | independent regime episodes | params / episode |
|---|---|---|---|---|
| A0 | 3 (asserted, unfitted) | 23.8 | ~5–6 | 0.5 |
| A1 | **0** | 23.8 | ~5–6 | 0 |
| A2 | **5** | 23.8 | ~5–6 | ~1.0 |
| HELM (rejected) | 127 | 23.8 | ~5–6 | ~23 |
| DEEP-TIDE (rejected) | 1,361 | 23.8 | ~5–6 | ~250 |

One parameter per independent regime episode is the ceiling, not a comfortable budget. Half of A2's parameter space is removed by the softplus sign constraint, and the hard blend halves the reachable deviation.

---

## 3. Where this is state of the art, and where I chose survivability over it

Defensible SOTA content: (i) fitting the regime layer on the **active** (alt-minus-BTC) return series rather than on BTC or on the cross-section — Shu & Mulvey, JPM 51(3), 2025, IR 0.44 net of 5bps vs a 0.05 baseline on the structurally identical factor-vs-market problem; (ii) the objective defined on the **realised, cost-netted portfolio line** rather than an asset-level label — Lim/Zohren/Roberts' architecture-controlled ablation orders binary classification 0.300 < MSE 0.669 < return 1.165 < Sharpe 2.804, and the current system sits on the worst rung; (iii) an explicit **switch penalty** — Nystrup/Madsen/Lindström; (iv) a **fitted, volatility-clustering-preserving null** as the reference distribution — Cederburg et al., whose null *expected* 66/103 wins from a no-skill overlay where the data delivered 53 and the naive null read p = 0.84.

**Where SOTA and survivability conflict, and my choice:**

- DeMiguel/Martín-Utrera/Uppal (JF 2024) is the strongest result in the corpus (joint estimation 0.940 → 1.062 net OOS, p = 0.006, alpha t = 3.637) and it says the exposure must be estimated **jointly** with the cross-sectional portfolio, not bolted on. TG2 is **sequential**: the ranker is frozen. **I am knowingly deviating from the best-supported architectural finding in the corpus.** Reason: joint re-estimation puts the working −0.61 → +0.19 leg at risk against a measured 0.00498-bit / AUC-0.5754 ceiling, on 27 folds of ~24 effective ON observations. DeMiguel's result is on 9 factors × 528 months with a highly persistent volatility process. Survivability wins.
- Set-transformer / end-to-end differentiable-book architectures (DEEP-TIDE) are SOTA-by-citation and fail the sample-size test by two orders of magnitude. The closest methodologically honest analogue — arXiv:2607.00475, an end-to-end differentiable-Sharpe policy on a 16-asset universe with walk-forward, costs, stationary bootstrap and Bonferroni — concluded the model "matches, rather than significantly beats, 1/N" (P = 0.59, t ≈ 2 against a 2.69 hurdle). That is the correct prior. Rejected.

---

## 4. The enabling lemma: the surrogate is exact, not approximate

**Claim.** Under the always-fill ladder, the slot pick sets `{pick(t, k)}` are functions of the frozen scores, `_picks` hysteresis, the blowoff filter and delisting only — they do **not** depend on ã. Therefore for any exposure path ã, the realised book weights, returns, turnover and costs are computable in closed form from a single precomputed always-ON run:

$$W_{i,t}(\tilde a) = \min\!\Big(\text{NAME\_CAP},\; \tfrac{B_{\max}}{h}\sum_{j=0}^{13} \tilde a(t-j)\,\tfrac{\mathbb{1}[i \in \text{pick}(t-j, k_j)]}{|\text{pick}(t-j,k_j)|}\Big),\quad w_{\text{BTC},t} = 1 - \textstyle\sum_i W_{i,t}$$

The name-cap clip is nonlinear but deterministic and cheaply reproduced. This replaces TIDE-GAUGE's "surrogate fidelity corr ≥ 0.95" gate with a bit-equality assertion (gate G2), removes the CMA-ES-on-exact-runs fallback entirely, and cuts the phase's compute by roughly 3×. It is the reason A2 is affordable at all.

**This lemma is the first thing to verify, and it is falsifiable.** If any code path in `run_long_tide` makes picks weight-dependent, the lemma fails and A2 must be refit with a derivative-free optimiser at ~50× the cost — at which point A2 is cancelled per J1's argument.

---

## 5. Loss

Per fold, with `r_i,t` Binance-executable simple returns, `r_B,t` BTC, `κ_alt = 10e−4`, `κ_btc = 2e−4`:

$$R_t(\theta) \;=\; \sum_i W_{i,t-1}(\theta)\, r_{i,t} \;+\; \Big(1-\sum_i W_{i,t-1}(\theta)\Big) r_{B,t} \;-\; \sum_i \kappa_i \big|W_{i,t}(\theta) - W_{i,t-1}(\theta)\big|$$

$$x_t(\theta) \;=\; \log\!\big(1+R_t(\theta)\big) \;-\; \log\!\big(1+r_{B,t}\big) \qquad \text{(THE PRODUCT METRIC)}$$

$$\boxed{\;\mathcal{L}(v,\beta_0) \;=\; -\sqrt{365}\,\frac{\operatorname{mean}_t x_t}{\operatorname{std}_t x_t + \varepsilon} \;+\; \lambda_{\text{turn}}\,\operatorname{mean}_t\!\sum_i \big|W_{i,t}-W_{i,t-1}\big| \;+\; \lambda_2 \sum_{k=1}^{4} w_k^2 \;}$$

subject to `w = softplus(v) ≥ 0`.

**Frozen a priori, never swept:** `λ_turn = 2.0`, `λ_2 = 0.1`, `κ = 1/3`, `ω = 0.5`, deadband 0.05, `ε = 1e−8`, `h = 14`, `B_max = 1.0`, costs at repo constants. **There is not a single tuned hyperparameter in A2.** (TIDE-GAUGE had λ_shr calibrated on fold 0; the hard blend eliminates it. HELM had λ_J on a 3-point grid.)

**What this optimises that `BCE(top, pw=3) + BCE(bot) + 0.3·ListNet@10 + 1e−3·L1` does not:**
1. **Magnitude.** A +300% winner and a +6% winner carry identical quintile labels; `x_t` is a return.
2. **Exposure.** Nothing in the current system optimises *when* to be exposed. This is the +0.59 leg.
3. **Risk adjustment against BTC.** `std_t(x)` penalises exposure that adds variance without mean — the only term anywhere in the system that resists holding alts when δ is noise.
4. **Costs inside the objective**, not as a post-hoc deduction. The failure mode to guard against is arXiv:2607.00475's LSTM, gross 0.50 → net 0.33 purely on turnover.

**Degeneracy analysis (the classic Sharpe-loss exploit).** Lim's 2.804 arm won by realising vol 0.016 vs 0.046 — a structurally smaller book. That exploit does not exist here: the objective is on the **relative** line, so shrinking to all-BTC drives `mean(x) → −turnover_cost`, scoring ≈ 0, strictly worse than any working solution. The hard 50/50 blend to Ḡ additionally forbids it. No `L_deploy` hinge is needed; the K7 deployment-band gate is insurance, not the defence.

**Absent from the loss and from every acceptance clause:** `tail_ic_top` (+0.959 with whole-list RankIC, −0.025 with winner capture; Phase 7 returned `monster` z = +7.039 and `tail_ic_top` z = −2.235 on the same run), whole-list RankIC, nDCG@10, top-decile AUC, top-decile overlap vs E[k/n], the house vol-matched null. Also absent: any ListNet term (DEEP-TIDE re-imported one; it is a component of the diagnosed-defective loss).

---

## 6. Training protocol

- **Folds:** `make_expanding_folds` verbatim. ~27 expanding folds, 90-day OOS blocks, purge 14d, embargo 17d, first OOS 2019-10-01. The 27 OOS blocks concatenate into one exposure path. **No full-sample fit is ever produced, not even for diagnostics.**
- **Within fold:** 20 stationary-bootstrap resamples of the train window (mean block 21d, seeds fixed from SEED=42) × 5 random restarts, L-BFGS on 5 parameters (~150–250 evaluations to convergence). Deployed `a(t)` = **median** across the 20 members. Bootstrap-over-data, not seed-averaging: seed averaging reduces seed variance, which is not the dominant term.
- **Standardisation:** expanding, train-dates only, min 500 days. **Must not** reproduce `nfn/regime.py:90-93`, which computes `mu = float(out[c].mean())` over the full sample before z-scoring the date-level inputs — a verified lookahead leak sitting directly on the exposure feature path.
- **Model selection:** none. There is no early stopping, no inner holdout, no hyperparameter grid. **Must not** reproduce `nfn/train.py:221-222`, which early-stops on `_mean_tail_ic` — the banned metric — read from `pack.excess`, the *unshuffled* array, even when `shuffle_labels=True`. That makes every historical null percentile from that code a fitted-with-a-peek null, biased upward.
- **Maturity lag:** z₄'s 17-day lag is enforced in **trading days**, and `spread` must be the walk-forward-OOS prediction. Re-audit `btcb/longtide.py:239` — `drop_duplicates(["date","id"], keep="last")` after sorting by `fold_id` keeps the prediction from the *latest* fold, i.e. the one trained on more data. For any date appearing in more than one fold's output that is a leak vector.

---

## 7. Evaluation protocol

### 7.1 Metrics (all on the exact always-fill book, net, pooled OOS 2019-10-01 → end)

**Primary:** relative-line Sharpe vs BTC.
**Reported, never a gate on its own:** MaxDD; daily corr(book, BTC); R²(book, BTC); beta of the relative line; mean deployment `mean(A)`; annualised turnover; count of alt-trading days; per-cycle table over `PHASE2_CYCLES` with Lo SEs; cost sweep at 1× / 2× / 4× repo bps.

### 7.2 Nulls

| id | construction | what it answers | draws |
|---|---|---|---|
| **N0** | circular block permutation of the incumbent ON/OFF sequence preserving **both** the 19.2% duty cycle and the ON-block length distribution | Does A0 beat "a rule that is mostly OFF"? Equal-weight alts sit at −0.61, so any mostly-OFF rule beats the baseline for free. | 5,000 |
| **N0b** | TSH drift null: ON iff trailing-365d mean δ > 0 | Did the gate learn timing or drift? Requires no predictability whatsoever. | 1 |
| **N1** | circular block-permute the feature matrix z (63d blocks) **within fold**; Ḡ, δ, panel untouched; refit A2 end to end | Does a head on real features beat a head on noise features? Null centres near A1, which is the correct reference. | 200 |
| **N2** | studentized stationary bootstrap on the **paired daily difference** series (mean block 21d) | Δ(A1−A0′), Δ(A2−A1), Δ(A2−A0′) | 10,000 |

### 7.3 The hurdle, adjudicated

At T = 6.88y, a standalone Lo t = 3.0 requires relative Sharpe **1.94**. The incumbent's +0.78 is **t = 1.79**. A standalone HLZ hurdle is not strict here, it is unsatisfiable, and unsatisfiable hurdles get quietly abandoned. Resolution:

- **Binding gate:** clear the N1 fitted null at p < 0.025.
- **Reported alongside:** paired bootstrap t for every Δ, and the standalone Lo t.
- **Pre-committed claim ceiling.** A pass licenses exactly one sentence: *"TG2 beats its own fitted null and all three no-skill gate baselines under a pre-registered protocol."* It does **not** license the word alpha, and it does not license a superiority claim over the incumbent.

**Power, stated in advance.** Memmel paired variance `V = 2(1−ρ) + ½(SR₁² + SR₂² − 2ρ²SR₁SR₂)` at SR = 0.78:

| ρ(arm, benchmark) | V | SE(ΔSharpe) at T=6.88 | ΔSR needed for t = 3.0 |
|---|---|---|---|
| 0.90 | 0.316 | 0.214 | 0.64 |
| 0.95 | 0.159 | 0.152 | 0.46 |
| 0.98 | 0.064 | 0.097 | 0.29 |
| **0.995 (A2 vs A1, hard blend)** | **0.016** | **0.048** | **0.145** |

Forecast Δ(A2 − A1) is +0.00 to +0.08. Even at the best-case pairing the experiment is short of a t = 3 superiority result by a factor of ~2. **This is disclosed before the run, not discovered after it.** The hard blend is what makes the shortfall a factor of 2 rather than a factor of 6.

---

## 8. CPU budget

| item | CPU | wall (16 vCPU) |
|---|---|---|
| Stage 0: three code fixes + dedup audit | 0.5 h | 0.5 h |
| Stage 0: N0 (5,000 draws, surrogate) + N0b | 3 min | 3 min |
| Stage 0: information audit of z₁–z₄ vs y_gate, 1,000-draw block bootstrap | 2 min | 2 min |
| Stage 0: decay test (Ledoit-Wolf + stationary bootstrap) | seconds | — |
| Stage 0: exactness proof G2 (200 random ã paths, exact `run_long_tide` vs surrogate) | 15 min | 2 min |
| Stage 1: A1 (60 gates, vectorised) + K1 evaluation | 5 min | 5 min |
| Stage 2: A2 full pipeline fit (27 folds × 20 bootstraps × 5 restarts, L-BFGS on 5 params, closed-form book) | 5 min | 5 min |
| Stage 2: N1, 200 replicates | **17 h** | **65 min** |
| N2, cost sweep, per-cycle tables, charts | 10 min | 2 min |
| **Total** | **< 20 CPU-h** | **< 2 h** |

Memory: the surrogate operates on a precomputed T × 14 × 10 slot-name index plus a T × ~120 return matrix, under 50 MB resident. Artifacts to `btcb/tg2/` on the `quant-baseline` volume. CPU-only throughout; no operation here has a GPU-preferring shape. For calibration this is roughly one-tenth of a single transformer phase.

---

## 9. Pre-registered kill criteria

Written and sha256-frozen into `btcb/constants.py::TG2_CRITERION` **before any performance number is computed**. Single-shot. No re-running with different constants, no "best of three" reporting.

### Validity gates (failure voids the run; fix and repeat — these do not kill the design)
- **G1** `exposure_feature_lookahead`: perturb all data at times > t, require `max |Δz(t)| < 1e-10` for all four features; explicitly asserts the 17-trading-day lag on z₄.
- **G2** `surrogate_exactness`: 200 random ã paths, `max |Sharpe_surrogate − Sharpe_run_long_tide| < 1e-9`. Not a correlation gate.
- **G3** `ladder_equivalence`: `|Sharpe(A0′) − Sharpe(A0)| ≤ 0.10` and `|MaxDD(A0′) − MaxDD(A0)| ≤ 3.0 pp`. Above that, the always-fill change is material and must be reported as a separate finding before any arm is judged.
- **G4** `seed_determinism`: refit twice, `max |Δã| < 1e-10`.

### Stage 0 — premise. Failure kills the entire workstream including A1.
- **K0a** A0's relative-line Sharpe must exceed the **95th percentile of N0**. If it does not, "the gate buys +0.59" is an artifact of a mostly-OFF rule beating a −0.61 baseline, and the correct deliverable is that report and nothing else.
- **K0b** A0 must exceed **N0b (TSH drift)** by ≥ +0.15. If it cannot beat "hold alts when their trailing-365d mean excess is positive" — a rule requiring no predictability at all — the gate learned drift, not timing, and all three candidate designs are void.
- **K0c** At least one of z₁–z₄, or an L2-logistic on all four, must reach walk-forward AUC ≥ 0.53 against `y_gate(t) = 1{Σ_{u=t+1..t+14} δ_u > 0}` with a 95% circular-block-bootstrap lower bound strictly above 0.50. **The 0.00498-bit ceiling is a statement about the cross-sectional top-decile label and bounds nothing about the aggregate exposure decision. Nobody has measured it. It costs 2 minutes.** Failure ⇒ A2 is not built; publish the negative.
- **K0d** (informational, does not kill) Report the Ledoit-Wolf and stationary-bootstrap Sharpe-difference test on 2021-22 vs 2023-26. My arithmetic says it returns **t ≈ 0.87**. If so, the project's stated justification changes from "recover the decay" to "reduce drawdown and remove threshold fragility," **and that change is entered in the ledger before any arm result is seen.**

### Stage 1 — A1 ships if all hold; otherwise A0 stands
- **K1a** Sharpe(A1) > Sharpe(A0′) and > N0 p95.
- **K1b** MaxDD(A1) not worse than A0′ by more than 3.0 pp.
- **K1c** No cycle in `PHASE2_CYCLES` where A1's relative Sharpe is below A0′'s by more than 0.30.
- **K1d** Alt-trading days ≤ 2× A0′; annualised turnover ≤ 2× A0′; K1a–K1c still hold at 4× costs.

### Stage 2 — A2. Killed if ANY holds. Killed ⇒ ship A1.
- **K2** Sharpe(A2) does not exceed the **97.5th percentile of N1** (200 feature-permuted refits). The reference is the fitted null, never A0′ and never E[chance].
- **K3** Paired bootstrap point estimate Δ(A2 − A1) ≤ 0. (Non-inferiority is not sufficient to ship a fitted arm over a zero-parameter one; if it only ties, ship the one with no parameters.)
- **K4** MaxDD(A2) worse than A0′ by more than 3.0 pp.
- **K5** Sharpe(A2) does not exceed N0b (TSH) by ≥ +0.15.
- **K6** Sharpe(A2) on **2024-01-01 → end** is below A0′'s on the same window. The workstream exists because of recent behaviour; an arm that improves only 2021-22 is dead.
- **K7** `mean(A)` outside `[0.5×, 2.0×] mean(A0′ deployment)`, or `RMS(A − Ḡ_s) > 0.35`.
- **K8** Any of K2–K7 fails at **4× repo costs** (40 bps alt / 8 bps BTC one-way).

### Pre-registered publishable non-results
- **P1** If N1's 97.5th percentile exceeds A1's Sharpe by more than +0.25, the objective is unfalsifiable at this sample size. Record and stop.
- **P2** If K0c fails, record that the aggregate exposure decision is as uninformative as the cross-sectional one. That is currently unknown and is worth more than a ninth fitted arm.

---

## 10. What this will NOT fix

### 10.1 Correlation to BTC — it will not fix it, and here is the arithmetic

The PI's complaint ("the equity curve is too correlated with bitcoin") is answered with arithmetic, not a model. The quoted corr 0.79–0.80 / beta 0.73–0.83 / R² 0.62–0.64 are properties of the **naked alt sleeve**, not of the shipped LONG-TIDE curve. For a fully-invested long-only book that is `d` in alts and `1−d` in BTC, with σ_alt/σ_BTC ≈ 1.4 and ρ(alt, BTC) ≈ 0.71 (Coinbase Institutional H1-2024):

| mean alt deployment `d` | corr(book, BTC) | relative Sharpe of that configuration |
|---|---|---|
| 0.192 (**LONG-TIDE today**) | **0.983** | +0.78 |
| 0.40 | 0.930 | — |
| 0.60 | 0.860 | — |
| 1.00 (equal-weight alts, always on) | **0.710** | **−0.61** |

Three consequences:
1. **The shipped equity curve's daily correlation to BTC is ~0.98, not 0.79.** A book parked in BTC 81% of days *is* BTC 81% of days.
2. **0.71 is a hard floor** under this mandate. It is reached only by being 100% in alts always, which costs the entire product.
3. **TG2 moves correlation from ~0.98 to ~0.96–0.97.** Mechanism: continuous exposure raises the count of partial-deployment days, so mean `d` rises slightly and the mixture is less concentrated at `d = 0`. That is the whole effect. It is not what was asked for.

The only levers that materially move it are a **non-BTC parking asset** (cash/stables — a mandate change) or **timing BTC itself** (precisely the overlay family Cederburg falsifies: expected 66/103 wins from a no-skill null, observed 53, p = 0.01). **Both HELM and DEEP-TIDE answer the correlation complaint with a cash state. On a BTC-relative line, cash is a levered short-BTC position.** Their forecast MaxDD improvements (−73.2% → −50%/−62%) and correlation improvements (→ 0.62–0.72) come entirely from that bet, whose skill has never been demonstrated on this panel, and both designs put the correlation target inside their own training loss so that passing the criterion proves only that the optimiser converged. **I decline both. This is a decision for the PI, not for the modelling layer.**

**Recommended metric restatement, with the honest caveat.** Report R²(daily book, BTC) and beta of the relative line. Note that at `d = 0.192` the relative line's beta to BTC is already `d(ρ·σ_A/σ_B − 1) = 0.192 × (0.994 − 1) ≈ −0.001` — essentially zero. So even the movable metric is already at its target. The correct message is: *the alt sleeve is not the problem; the BTC parking position is the product.*

### 10.2 Everything else it will not fix
- **It will not recover the 2021 relative Sharpe of 1.69.** Long-only crypto funds went 0-for-15 positive in 2025 (avg −15.3% vs BTC −6.3%); the 130-fund VisionTrack composite made +40% against BTC's +120% in 2024; BTC dominance held 55–62% through 2024-25, the highest sustained range since 2020. The decay is shared with the entire peer set.
- **It will not improve MaxDD.** The book is in BTC ~81% of days, so its drawdown *is* BTC's drawdown (−73.2% vs −76.4%). Jump-model drawdown gains in the literature are on drifting indices where the benchmark is cash; here the benchmark also crashes. Expect −70% to −76%.
- **It will not produce a multiplicity-clearing alpha claim.** Nothing at T = 6.88y will.
- **It does not price market impact, and this is the largest unpriced risk in the whole backtest.** At `NAME_CAP = 0.10` and $50M AUM a full position is $5M. Median ADV for names ranked 50–100 in the PIT top-100 is order $10–50M, so one position is 10–50% of a day's volume, and the 10 bps assumption is optimistic by roughly 5–15× at institutional size. The 4× cost sweep is a partial answer; a measured ADV-conditioned cost model is a separate phase and should be scheduled.
- **It does not price PIT-universe reconstitution-forced exits or single-name gap risk.** At a 10% cap one −60% overnight print costs 6% of NAV, and 2025 supplied several.
- **It does not test lag-2 execution.** With 62.1% of a winner's 14d excess arriving on one day, a lag-2 robustness arm is warranted and is not in this phase.

---

## 11. Build order, with stop conditions

| # | Deliverable | Stop condition |
|---|---|---|
| **1** | Fix the three verified defects: `nfn/regime.py:90-93` (full-sample z-score on the exposure feature path), `nfn/train.py:221-222` (epoch selection on `_mean_tail_ic` read from unshuffled `pack.excess`), `btcb/phase4b.py:170` (`abs(mean − mean) <= bias_lim`, identically true). Audit `btcb/longtide.py:239` dedup. | If the `train.py` defect is confirmed, **every historical null percentile produced by that code path is invalid** and must be re-derived before being cited in any comparison. |
| **2** | Always-fill ladder + closed-form surrogate. Run G2 (exactness) and G3 (ladder equivalence). | **G2 fails ⇒ A2 is cancelled** (per J1's power argument, a derivative-free refit at ~50× cost is not worth it). G3 fails ⇒ report the ladder change as its own finding first. |
| **3** | **Stage 0: K0a, K0b, K0c, K0d.** ~4 CPU-hours total. | **K0a or K0b fails ⇒ the entire workstream ends here and the falsification is the deliverable.** K0c fails ⇒ A2 is not built; A1 may still proceed. |
| **4** | **Stage 1: A1**, K1a–K1d. | K1 fails ⇒ A0 stands unchanged; report and stop. |
| **5** | **Stage 2: A2** fit + N1 (200 replicates) + N2. | K2–K8 as written. Modal pre-registered outcome: **A2 fails K2 or K3 and A1 ships.** |
| **6** | Report: per-cycle table with Lo SEs, cost sweep, correlation arithmetic §10.1, claim ceiling. | — |

**The single highest-value hour of compute in this entire package is step 3.** K0a, K0b and K0c together cost under 10 CPU-minutes of actual computation and can void not just this design but all three candidates. None of them has ever been run.

---

## 12. The flat answer on cross-sectional models

**No trainable cross-sectional model will beat the current product, and it is not close.** The numbers:

- All 33 features carry 0.00498 bits about the top-decile label = **1.0%** of its 0.499-bit entropy. Best achievable AUC 0.5754; best single feature 0.5558; best of 528 additive pairs 0.5450 — *worse* than the best single. Effective rank 12.35 of 33.
- The ranker leg is worth **+0.19** of relative Sharpe (equal-weight −0.61 → ranked-no-gate +0.19). Everything above that is the gate.
- The only published long-only decile-level ablation of loss/target redesign is Poh et al. Exhibit 4: heuristic 1.130 → best learning-to-rank 1.238, **+9.6%**. The advertised 3× is a short-leg artifact (LambdaMART decile-1 Sharpe collapses to 0.075 vs the heuristic's 0.582) and a long-only product cannot monetise it. The 110-name controlled loss ablation gives 0.664 → 0.753, **+13%**.
- Apply +10% to +13% to a +0.19 leg: **ΔSharpe = +0.02 to +0.03.**
- Paired SE on this window is 0.048 (best case) to 0.152. Detecting +0.025 at t = 2 requires 15 to 150 years of data.

The expected effect of the best-supported cross-sectional intervention in the literature is **4× to 6× smaller than the measurement noise floor of this panel**, on a leg where eight in-house architectures (25M transformer, GRU, three TSK/HTSK variants, evolutionary miner, LambdaRank ndcg@10, fuzzy product stack, funding/OI/basis block at ΔAUC +0.0014) have already died. Any further phase spent on the cross-section is a draw from a fitted-null distribution. **Freeze it. Spend it. Do not re-open it without new data — not a new function class.**

---

## 13. Honest expected effect

| metric | A0′ (incumbent) | A1 (0 params) | A2 (5 params) | detectable? |
|---|---|---|---|---|
| relative Sharpe vs BTC | +0.78 (t = 1.79) | +0.78 to +0.88, pt +0.82 | +0.80 to +0.90, pt +0.84 | **No.** Needs Δ ≥ 0.145 (A2 vs A1) / 0.46 (vs A0′). |
| MaxDD | −73.2% | −70% to −76% | −70% to −76% | No |
| corr(book, BTC) | 0.98 | 0.97 | 0.96–0.97 | Directionally, yes; materially, no |
| mean alt deployment | 0.192 | 0.19–0.24 | 0.19–0.28 | — |
| P(point estimate beats A0′) | — | ~0.70 | ~0.60 | — |
| P(clears its binding gate) | — | ~0.55 (K1 full set) | **~0.25 (K2)** | — |

The value of this phase, in expected-value order: **(1)** the Stage-0 falsification, which for ~10 CPU-minutes can void a decomposition that four documents and three judges have all built on without testing; **(2)** A1, a free variance reduction with an a priori justification that needs no significance test and removes the knife-edge threshold dependence that is the most likely mechanical cause of the observed decay; **(3)** the correlation arithmetic in §10.1, which is the actual answer to the actual complaint; **(4)** A2, a ~25% shot at a null-clearing measurement of whether the exposure decision carries incremental learnable information at all.

If that ordering is unacceptable to the PI, the honest response is not a bigger model. It is that the product's remaining degrees of freedom are the **mandate** (a non-BTC parking asset), the **data** (liquidity microstructure — bid-ask spread, turnover volatility — and on-chain new-address-to-price, the families that survive crypto multiple-testing corrections and that Stage-S does not contain), and the **size** (the cost model is 5–15× light at institutional AUM). None of those is a loss function.