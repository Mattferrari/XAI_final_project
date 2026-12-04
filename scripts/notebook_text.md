# Explainable prediction of intraoperative hypotension (VitalDB)

**Question.** We predict intraoperative hypotension (MAP < 65 mmHg for ≥ 60 s) 5 min ahead from the numeric monitor
signals, and use XAI to answer: *does the model anticipate hypotension or does it just read the current MAP?* and *do
topological (TDA) features add anything once the selection bias of the negatives is removed?*

**Stakeholder:** the anesthesiologist. An alarm that only repeats "the MAP is already low" adds nothing for them.

This notebook **does not retrain anything**: it imports the code from `src/` and loads the results produced by
`python scripts/run_all.py --all`. It follows the narrative data → models → XAI → actions → critique.
%%
## 1. Data and experimental design

- 800 VitalDB surgeries with an arterial line and at least 60 min of valid MAP. MAP, SBP, DBP, HR and SpO₂ signals at
  2 s, with artifact cleaning (`src/preprocess.py`).
- One sample every 30 s, with a 10-min observation window before *t* (all features come from it) and
  label = "an event starts in (t, t + 5 min]". Moments that are already hypotensive or in recovery (15 min after an
  event) are excluded.
- **Scenario A** (as in the literature): negatives with MAP_now > 75 and MAP > 75 over the whole horizon.
- **Scenario B** (corrected): all samples in the gray zone 65 ≤ MAP_now ≤ 75, with **MAP_now matched** between
  classes in 1-mmHg bins.
- Patient-level split 70/15/15. 20 % prevalence in val and test of both scenarios so that AUPRC values are comparable
  (the natural prevalence is shown below).
%%
**Visual check of the labeling** on 3 real cases. The gray line is the cleaned MAP; the **vertical red bands** are
hypotension events, and the **horizontal yellow band** is the gray zone (65–75 mmHg). Each sample is drawn at its
time t at the height of its MAP_now: **filled dots = scenario A**, **hollow squares = scenario B**; red = positive,
blue = negative. Positives cluster just before each event. All squares lie inside the yellow band, and every red square
coincides with a red dot, because B positives are also A positives. A negatives (blue dots) are always above 75, and B
negatives (blue squares) are inside the gray zone. There are no samples inside an event or in the 15 min after it.
%%
**Why A is "easy".** Being positive does not depend on MAP_now: it requires an event (MAP < 65 for ≥ 60 s) to start
in the next 5 min. But in A negatives are only accepted with MAP > 75, so a sample with MAP_now ≤ 75 that is *not*
followed by an event is excluded from the set. Result: in A, every remaining sample with MAP_now ≤ 75 is positive, and
reading the current MAP is enough to be right. In B, matching leaves exactly 4 negatives per positive in each MAP_now
bin and the means coincide, so the current MAP can no longer separate the classes.
%%
## 2. Models and evaluation

There are four models: the MAP threshold (score = −MAP_now, in practice equivalent to HPI), L2 logistic regression,
LightGBM and LightGBM + TDA. Hyperparameters are chosen on validation and LightGBM is trained with 5 seeds. The 95 %
CIs come from a **patient-level** bootstrap with 1,000 replicates. The alarm threshold is chosen on validation for a
sensitivity ≈ 0.80; *FA/h* are false alarms per monitored hour, counting each 30-s evaluation (upper bound, alarms
are not grouped).
%%
**Reading the matrix:**

1. **"Paper-style" result (A→A):** LightGBM reaches AUROC ≈ 0.96, but the *current-MAP threshold* already gives
   ≈ 0.92. Almost all the performance is the current MAP.
2. **In the gray zone (test B)** the MAP threshold stays at 0.50 by construction. The model trained as in the
   literature (A→B) drops to ≈ 0.63, and with the threshold chosen on A it **raises the alarm on 100 % of the
   samples** (sensitivity 1.00, PPV = prevalence).
3. **Training on hard cases (B→B)** gives ≈ 0.655 [0.61–0.70]. There is a real but modest signal, and about 10 false
   alarms per evaluated hour in the gray zone.
4. **TDA adds nothing:** B+TDA ≈ 0.661 vs 0.655, with almost identical CIs. It is a null result.
%%
**Overfitting.** In the first run, the B LightGBM chosen only by validation AUROC had 0.889 on train vs 0.671 on val.
Now, among the configurations within 0.005 of the best validation AUROC, the one with the smallest train−val gap is
chosen (see `RESULTS.md`). Model A has practically no gap. In B a gap of ~0.10 remains with the validation AUROC at
its maximum; logistic regression, which cannot overfit much, has a gap of ~0.03 and a *lower* val. The variation
across seeds is minimal (SD ≤ 0.004).
%%
**Calibration.** The B models are well calibrated on B. Model A, applied to B, predicts ~0.9–1.0 for *all* samples
(Brier ≈ 0.76): it has learned that "gray zone = hypotension". On A, it also underestimates on test because it was
trained with the natural prevalence (~5 %) and is evaluated at 20 %.
%%
## 3. Global XAI: what does each model look at?

**Central figure.** It shows the share of the mean |SHAP| taken by each feature.

- **Model A:** the current MAP takes ~38 % (and the minimum MAP, the mean and the % of time < 70 add more MAP
  level). Applied to the gray zone, **~69 %** of its explanation is the current MAP, a variable that does not
  discriminate there. SHAP *explains why it fails*.
- **Model B:** the current MAP drops to ~0.5 %. The **DBP slope over the last 2 min**, the minimum MAP of the window,
  the 2-min SBP slope and the mean pulse pressure dominate. The model moves from reading the *level* to reading the
  *trend*.
%%
**Beeswarm and dependence.** In model A, the current MAP has a block of SHAP values from +6 to +8 log-odds for
MAP ≤ 75: this is the shortcut, an almost deterministic step. In B, low values (blue) of the 2-min DBP slope, i.e. a
*falling* DBP, push towards the alarm. A high pulse pressure also pushes towards it.
%%
**ALE (own implementation) vs PDP.** Blood pressures are highly correlated, so PDP evaluates the model on impossible
combinations (for example, MAP_now = 90 with MAP_min = 60). ALE only moves each sample within its bin. For the current
MAP in model A, PDP overestimates the step relative to ALE. For the slopes of model B, both curves almost coincide.

In model B, a **DBP falling faster than ~−1 mmHg/min over 2 min** raises the probability by up to ~+12 percentage
points relative to a stable DBP. If the window already touched MAP < 65 (a "near event" of < 60 s), the risk rises by
~+3 pp. TDA has small effects, below 2 pp.
%%
**Permutation importance (validation)** agrees on the essentials: in A the current MAP dominates (AUROC drop ≈ 0.15
when it is permuted; the rest < 0.01). In B, the 2-min DBP slope, the minimum MAP and the pulse pressure.
%%
## 4. Local XAI: three cases from test B

The case with the median score within each group is taken (extremes tend to be artifacts):

- **Anticipated hit (TP):** the largest contribution is "minimum MAP = 49". It comes from a stretch with a data gap
  around −1 min, probably a blood draw or a line flush. The hit may be due to an **artifact**, and only the local
  explanation reveals it.
- **False alarm (FP):** the DBP falls for 2–5 min and then the MAP recovers. With these data we do not know whether
  the anesthesiologist intervened. A "false alarm" may be a real risk that was **treated in time**.
- **Missed (FN):** the fall starts after *t* and the window had no precursor. No model based only on the window can
  anticipate it.
%%
## 5. Actionable use of the explanations

### 5.1 Model improvement: detecting a shortcut (before and after)

SHAP on model A reveals that its performance is the current MAP, a shortcut created by the selection bias of the
negatives. **Action:** retrain with matched gray-zone negatives (B). **Before and after on the hard cases (test B):**
AUROC 0.628 → 0.655, universal alarm (sens 1.00, PPV 0.20) → sens 0.85 with PPV 0.24, and Brier 0.76 → 0.15. The
discrimination gain is small, but the gains in calibration and in alarm behavior are large.
%%
### 5.2 Model improvement: removing redundant features

Using the **validation** SHAP ranking, B is retrained with the top-k features. With **5 features** (2-min DBP slope,
minimum MAP, 2-min SBP slope, mean pulse pressure and 5-min DBP slope) the AUROC equals that of the 34-feature model.
A 5-variable model can be explained to the anesthesiologist. TDA is also discarded: it improves neither the AUROC
(section 2) nor ROAR (section 6).
%%
### 5.3 Recommendations for the anesthesiologist (hypotheses to be validated)

1. **In the gray zone (65–75 mmHg), look at the trend over the last 2 min rather than the level, especially for the
   diastolic pressure.** A DBP falling > 1 mmHg/min is the strongest risk marker of this model.
2. **A wide pulse pressure with a falling diastolic pressure** fits vasodilation (a drop in vascular resistance),
   the typical mechanism of anesthetic-induced hypotension. Clinical hypothesis: it would benefit from a vasopressor
   sooner than from fluids. This is a conjecture that the model *cannot* confirm, because the interventions are
   unknown.
3. **A "near event"** (MAP < 65 for less than 60 s in the last 10 min) increases the immediate risk.
4. **Alarms based on the current MAP (including HPI in practice) add nothing in the gray zone.** With the best model
   there are about 10 false alarms per evaluated hour in the gray zone: it is not usable as a standalone alarm, at most
   as a trend indicator.
%%
## 6. Evaluation and critique of the explanations

**Randomization (Adebayo et al.):** with permuted labels and the model retrained from scratch, the sum of |SHAP|
drops ~9× in A and ~4× in B, the AUROC stays around 0.5 and the ranking stops correlating with the real one (ρ ≈ 0.2
and 0.06). The explanations depend on what was learned: **they pass the test**. Even so, the random model still has
|SHAP| > 0 because it fits noise: a non-zero |SHAP| alone proves nothing.
%%
**Remove and retrain (ROAR).** In A, removing the current MAP costs only 0.007 AUROC, because the minimum MAP, the
mean and the % of time < 70 replace it. In B, removing the top-1 (2-min DBP slope) costs nothing, because the SBP and
MAP slopes replace it. The top-10 together do cost (0.654 → 0.617, vs ~0.657 when removing 10 at random). **Lesson:
SHAP measures what *this* model depends on, not which information is *indispensable*.** With redundant features,
importance is split arbitrarily among them.
%%
**Stability and agreement.**
- Across seeds, the global ranking is very stable (ρ 0.92–0.98, the top-5 almost identical). **Local** explanations
  are less so (median ρ ≈ 0.83 and 10th percentile ≈ 0.72): the detail of a given waterfall depends on the seed.
- SHAP vs permutation: ρ ≈ 0.6–0.66, with a shared top-5 of 60–80 %. They agree on the first features and differ in
  the tail. For example, permutation puts a TDA feature (total H1 persistence of HR) in the top-5 of B+TDA and SHAP
  does not. Permuting creates out-of-distribution combinations among correlated variables.
%%
**Underspecification: the most important critique.** The 30 LightGBM configurations tried on A are
indistinguishable on validation A (0.961–0.965), but on validation B they range from ~0.49 to ~0.64, with no
correlation between rankings. Shallow trees (3 leaves, almost additive) keep some signal on B; deep ones fall to
chance. With a biased validation protocol, **the choice of model and its explanations depend on arbitrary details**.
A SHAP audit of the chosen model would not have detected the problem without an evaluation set designed for it (B).
%%
## 7. Limitations and risks of misinterpretation

- **Unobserved interventions:** the model does not know whether a vasopressor or fluids were given. Some of the
  "false alarms" may be prevented hypotension, and some features (for example, a recent rise of the MAP) may reflect
  treatments rather than physiology.
- **SHAP ≠ causality:** "falling DBP → risk" is an association of the model, not the effect of intervening on the
  DBP. An anesthesiologist should not read the waterfall as "what to treat".
- **Scale of the explanations:** SHAP is in log-odds and ALE in probability. A +0.2 SHAP in B corresponds to a few
  percentage points. Without that translation, a clinician will overestimate the effect.
- **Artifacts:** the best example of a hit relies on a minimum value that is probably an artifact. Local
  explanations must always be shown together with the raw signal.
- **Generalization:** a single hospital and only non-cardiac surgery; the event definition is fixed (65 mmHg, 60 s)
  and the prevalence has been set artificially to 20 %.
- **TDA:** the null result holds for this configuration (2-s resolution, d = 3, τ = 10 s, 10-min windows). It does
  not rule out that TDA on high-resolution waveforms could help.
%%
## 8. Extension: one model for every scenario (N) and more powerful models

A and B are **experimental designs** to unmask the shortcut. But the model that would be used in the operating room
has to work with any patient. That is why we add **scenario N**: all valid samples, without selecting negatives, at
the natural prevalence (≈ 3 %) and with the same patient split. A and B are subsets of N, and when rebuilt they come
out identical to the saved ones.

We also try **more powerful** models: an MLP on the features and two networks on the **raw signal** of the 10-min
window (1D CNN and GRU), which learn their own features. Every model is trained on A, B and N and evaluated on every
test set, and also on two bands of the N test: the natural gray zone (65–75, not matched) and MAP > 75.
%%
**Reading the matrix.**
- **The networks do not win.** In the matched gray zone (test B), GRU, CNN and MLP stay at 0.62–0.65 vs 0.655 for
  LightGBM. No paired difference is significant (GRU − LightGBM = −0.002 [−0.026; 0.020]). The GRU had 0.70 on
  validation, but on test it is the same: this is the optimism of selecting on validation.
- **The general model (N)** reaches 0.85 on the natural test (MAP threshold: 0.80) and 0.71–0.72 in the natural gray
  zone, where it beats the B specialist (+0.049 [0.022; 0.076]). In the matched gray zone the B specialist wins
  slightly (−0.034 [−0.058; −0.008]).
- **Specialists break outside their band.** The CNN trained on B gets 0.27 on test A: an inverted ranking, because it
  never saw MAP > 75.
- **In real use**, model N gives ~19 false alarms per hour at sensitivity 0.8, and only ~1 in 9 alarms is true. A
  global AUROC of 0.85 hides a much worse performance exactly where it matters.
%%
**What does the general model look at?** With MAP > 75, the current MAP weighs 16 %, and in the gray zone 29 %. The
model combines level and trend, and in the gray zone it relies *more* on the level. At natural prevalence this is
legitimate: within 65–75, the closer to 65, the higher the risk (the MAP threshold gives 0.656 there). But it is
exactly what scenario B neutralizes.
%%
**Integrated Gradients of the CNN (own implementation in `src/deep.py`).** IG splits the difference
f(x) − f(baseline) among every signal and every moment of the window. The baseline is the train mean. We check
completeness: the error is ~0.02 in logit vs differences of 1–3.
- CNN-N concentrates the attribution on the last minute and on the MAP: it mostly reads the recent level.
- CNN-B spreads it more over the window. The peak at the initial edge (−10 min) is almost certainly an artifact of the
  convolution padding.

**Randomization sanity check.** The IG map of the trained network is quite similar to that of the same network with
random weights in the gray zone of CNN-N (ρ = 0.60). Part of the structure of the map is imposed by the architecture
and the input, not by what was learned. Explanations of networks on raw signals need this control.

**Attribution by signal (fig. 34).** CNN-B and LightGBM-B perform the same, but they do not "look" at the same
things: the CNN spreads attribution towards HR and SpO₂, and LightGBM concentrates on the DBP. This is another sign
that equally good models can give different explanations (underspecification).
