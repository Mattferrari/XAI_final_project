# Experiment log

## Milestone plan

| Day | Milestone | Done when… | Status |
|---|---|---|---|
| 1 | Environment, download, cleaning, windows, labels, split | A and B tables built, sanity tests pass, check figure | Done |
| 2 | Classical + TDA features, models, metrics | Experiment matrix with bootstrap CIs in `results/metrics/` | Done |
| 3 | Global and local XAI | SHAP (A vs B), ALE, permutation, local cases | Done |
| 4 | Evaluation of the explanations | Randomization, ROAR, stability, agreement between methods | Done |
| 5 | Notebook, README, clean-up | Repo reproducible from scratch | Done |
| 6–7 | Report (Matteo) | Support with figures, tables and numbers | Done (submitted separately as PDF) |

Work order: first end to end with ~20 cases, then scale to ~800.

---

## 2026-11-14 — Environment setup

- System Python: 3.14.5 (too new to guarantee ripser/shap/lightgbm wheels on Windows).
  **Decision:** venv with `uv` and Python 3.12.13 in `.venv/` (conda is not installed).
- Hardware: RTX 5070 Laptop (8 GB), 20 logical cores. The whole pipeline runs on CPU.
- Libraries tested on Windows: lightgbm 4.7.0, shap 0.54.1, ripser 0.6.15, vitaldb 1.7.2 — all work.
- VitalDB tracks verified: `Solar8000/ART_MBP`, `ART_SBP`, `ART_DBP`, `HR`, `PLETH_SPO2`.
  3,724 cases have all five tracks. Case 1 at 2 s: 5,772 samples, ~6 % NaN per track.
- Note: `vitaldb.find_cases` is marked as deprecated (it still works); it is used and the case list is cached.

## 2026-11-14 — Day 1: data, cleaning, labeling (development with 20 cases)

- Download: 1.6–1.8 s per case. ~10 % of the candidates are rejected for having < 60 min of valid MAP.
- With 20 cases there are ~5,700 candidate samples (~250 positive). TDA costs **~116 ms per window and signal**.
  **Decision:** TDA is only computed for the final rows of scenario B, where it is used (B ± TDA ablation). Computing
  it for all samples of A would cost about 50 min and add nothing to the research questions.
- **Cleaning decision (our addition):** the check figure showed flush or blood-draw spikes (MAP up to ~200 and sharp
  drops of a few seconds) that the pulse-pressure rule does not detect. A **causal** spike rule was added: NaN if
  |x − median of the previous 60 s| > 30 mmHg. After applying it the figure is clean and the events do not change.
- **Labeling decision (our addition):** samples with > 20 % missing MAP in the *horizon* are also excluded, because
  without data we cannot assert that no event happens.
- Scenario A: train at natural prevalence; val and test subsampled to 20 %. Scenario B: MAP_now matching in 1-mmHg
  bins with 4 negatives per positive in every split (20 % prevalence; if a bin does not have enough negatives, the
  positives of that bin are subsampled).
- TDA "long H1 bar" threshold: 75th percentile of H1 lifetimes over 1,000 *training* windows of B (global, not per
  diagram, so that the count is not trivially ~25 % of the bars).
- Sanity tests (`tests/test_sanity.py`): 7 of 7 pass (no temporal leakage in classical features or TDA, disjoint
  splits, identical MAP_now histograms in B, exclusions and labels checked against the recomputed events).
- Known limitation: interpolation of gaps ≤ 10 s uses the first valid value after the gap. If the gap touches the end
  of the window, that value can be up to 2 s after *t*. The effect is negligible and is documented.
- Figure: `results/figures/00_labeling_check.png`.

## 2026-11-14 — Full dataset (800 cases)

- 888 candidates downloaded; 88 rejected for having < 60 min of valid MAP → **800 cases**; 793 contribute samples.
  Monitored hours: train 2,076 h, val 396 h, test 423 h.
- 192,061 candidate samples; 7,901 positive.
- Natural prevalence (before subsampling): A 5.3 % (train), 5.7 % (val), 5.8 % (test); B 10.0 %, 9.3 % and 11.0 %.
- Final tables: A train 104,638 (5,578 positives, natural prevalence), A val 5,365 and A test 6,250 (20 %);
  B train 17,480 (3,496 positives), B val 3,510 and B test 3,780 (756 positives), all matched on MAP_now and at 20 %.
- TDA: 24,770 windows (B rows) × 2 signals in **23.6 min** with 19 processes (more than the ~7 min estimated: the
  per-case split is unbalanced). Long H1 bar threshold = 0.2145.
- The 7 sanity tests also pass on the full dataset.

## 2026-11-14 — Day 2: models and experiment matrix (`results/metrics/main_metrics.csv`)

### First run (discarded because of overfitting)
- LightGBM selection = maximum validation AUROC. Model B: num_leaves 63, min_child 20, 47 trees →
  **AUROC 0.889 on train vs 0.671 on val**: overfitted, and the assignment requires a main model that is not.
- In that run model A (num_leaves 31, 145 trees) gave A→B AUROC = **0.490** [0.453–0.531] on test B.

### Decision: anti-overfitting selection rule
- Among the configurations within 0.005 of the best validation AUROC, the one with the **smallest train−val gap** is
  chosen. The grid is extended towards more regularization (num_leaves 3–63, min_child 50–800, λ up to 50) and 30
  trials are run.
- Result: A train 0.968 vs val 0.963 (gap 0.005). B train 0.766 vs val 0.669 (gap 0.097, previously 0.218). B+TDA
  0.782 vs 0.675. B logistic regression: 0.686 vs 0.658. The remaining gap in B looks structural (weak signal,
  heterogeneity between patients): the val is still at its maximum (0.672 vs the best possible, 0.676).

### Test results (95 % CI, patient-level bootstrap, 1,000 replicates; test prevalence 20 %)

| Train→Test | Model | AUROC | AUPRC | Sens | PPV | FA/h |
|---|---|---|---|---|---|---|
| —→A | MAP threshold | 0.921 [0.885–0.948] | 0.877 | 0.79 | 0.79 | 2.5 |
| A→A | Logistic reg. | 0.941 [0.915–0.961] | 0.889 | 0.77 | 0.88 | 1.3 |
| A→A | LightGBM | 0.961 [0.946–0.974] | 0.921 | 0.78 | 0.93 | 0.7 |
| —→B | MAP threshold | 0.503 [0.467–0.542] | 0.201 | 0.73 | 0.20 | 11.3 |
| A→B | Logistic reg. | 0.536 [0.496–0.580] | 0.225 | 0.98 | 0.21 | 14.8 |
| A→B | LightGBM (val A threshold) | 0.628 [0.594–0.661] | 0.295 | 1.00 | 0.20 | 15.6 |
| A→B | LightGBM (val B threshold) | 0.628 | 0.295 | 0.78 | 0.24 | 9.7 |
| B→B | Logistic reg. | 0.628 [0.574–0.680] | 0.311 | 0.81 | 0.23 | 10.6 |
| B→B | LightGBM | 0.655 [0.609–0.697] | 0.327 | 0.85 | 0.24 | 10.7 |
| B→B | LightGBM + TDA | 0.661 [0.613–0.706] | 0.331 | 0.84 | 0.24 | 10.5 |

(The exact figures, F1, F2, Brier and the CIs of every metric are in `main_metrics.csv`.)

**Reading:**
1. **The "paper" result is almost all current MAP:** the MAP threshold already gives 0.921 on A; LightGBM only adds
   +0.04.
2. **In the matched gray zone, the current MAP is useless (0.503, by construction)**, and model A with the threshold
   chosen on A raises the alarm on 100 % of the B samples (sens 1.00, PPV = prevalence). Its calibration on B is
   disastrous (Brier 0.763; it predicts ~0.9–1.0 for everything). In A, every sample with MAP ≤ 75 was positive: the
   model learned "gray zone = hypotension".
3. **Training on B** raises the gray-zone AUROC to 0.655 [0.61–0.70]. There is a real but modest signal, with ~10
   false alarms per evaluated hour in the gray zone (each 30-s evaluation counts as one alarm, without grouping them:
   it is an upper bound). The gain over logistic regression (0.628) is within the CIs.
4. **TDA adds nothing:** 0.661 vs 0.655, with almost identical CIs. Per seed: 0.655 ± 0.004 vs 0.653 ± 0.003. Null
   result; it is documented and not "fixed".
5. Per-seed stability of the metrics: AUROC SD ≤ 0.004 in every model (`per_seed_metrics.csv`).

### A→B sensitivity to the hyperparameters (`sensitivity_A_configs_on_B.csv`, figure 04)
- The 30 configurations of model A are **indistinguishable on val A (0.961–0.965)**, but on val B they range from
  **0.485 to 0.637**. The correlation between both rankings is not significant (Spearman 0.25; p = 0.18). 3-leaf
  trees (almost additive) keep some signal on B (~0.62–0.64); deep ones fall to chance.
- Interpretation: *underspecification* (D'Amour et al., 2022). The biased validation protocol cannot be used to choose
  between models that behave very differently on the hard cases. That is why the A→B of the first run (0.490) and of
  the final one (0.628) differ so much.

## 2026-11-14 — Day 3: global and local XAI (`results/metrics/xai/`)

- TreeSHAP additivity is verified: base + Σ SHAP = mean log-odds of the ensemble (max error ~1e-14).
- **SHAP ranking (share of mean |SHAP|):**
  - Model A on test A: MAP_now 38 %, MAP_min 9 %, MAP_frac_below70 7 %, …
  - Model A applied to test B: **MAP_now 69 %**. Model A keeps reading the level in the gray zone, where it does not
    discriminate.
  - Model B on test B: **DBP_slope2 24 %, MAP_min 13 %, SBP_slope2 13 %, PP_mean 12 %**, DBP_slope5 7 %;
    MAP_now 0.5 %.
- In the beeswarm of A, MAP_now ≤ 75 receives +6 to +8 log-odds: the shortcut is directly visible.
- **ALE (own implementation) of model B:** DBP_slope2 < ~−1 mmHg/min → up to +12.5 pp of probability relative to a
  stable DBP. MAP_min < 65 in the window → +2.7 pp (step at 65). TDA has effects < 2 pp. PDP overestimates the MAP_now
  step in model A (0.76 vs 0.63 with ALE); for the slopes of B, ALE and PDP almost coincide.
- **Permutation importance (val):** in A, MAP_now causes an AUROC drop of 0.155 and all others < 0.006. In B:
  DBP_slope2 0.042, MAP_min 0.015, PP_mean 0.012.
- **Local cases** (median score of each group, threshold 0.14 = sens 0.80 on val B): TP case 5100 (mostly explained
  by MAP_min = 49, which comes from a stretch with a gap, possible artifact); FP case 1752 (the DBP falls for 2–5 min
  and then the MAP recovers: intervention?); FN case 2331 (the fall starts after t, with no precursor).
- **Decision:** the 3 most important features of B (DBP_slope2, MAP_min, SBP_slope2) are added to the ALE figure,
  because the ones in the briefing (MAP_slope5, SI_now) are secondary in B.

## 2026-11-14 — Day 4: evaluation of the explanations

- **Randomization** (permuted labels, model retrained from scratch, 3 repeats): sum of |SHAP| real vs random: A 3.68
  vs ~0.40 (×9), B 0.98 vs ~0.27 (×4). Spearman of the ranking with the real one: A 0.20, B 0.06. Test AUROC ~0.48 and
  ~0.53. → The explanations **pass** the test.
- **ROAR (with retraining):** A: top-1 (MAP_now) 0.961 → 0.954; top-10 → 0.937 (random: 0.960). B: top-1 0.654 →
  0.657 (no loss); top-3 0.643; top-10 0.617 (random: 0.657). B+TDA: top-10 0.622. → **There is a lot of
  redundancy**: SHAP shows what the model depends on, not which information is indispensable.
- **Stability across seeds:** Spearman of the global ranking A 0.98, B 0.92, B+TDA 0.92; top-5 1.0 / 1.0 / 0.92.
  Local (per instance, B): median 0.83 and 10th percentile 0.72.
- **SHAP vs permutation agreement (val):** Spearman A 0.66, B 0.61, B+TDA 0.66; top-5 overlap 0.6 / 0.8 / 0.8.
- **Action 4.1, reduced model** (`parsimonious_B.csv`, SHAP ranking on *validation*): with 5 features, AUROC 0.653 vs
  0.656 with 34; with 3 features, 0.639. **Decision:** propose the 5-feature model as the explainable version. TDA is
  discarded.

## 2026-11-14 — Day 5: reproducibility, notebook and README

- Clean final run `run_all.py --train --xai --xai-eval` (~10 min): `main_metrics.csv` is **byte-for-byte identical**
  to the previous run. All numbers in this file, the README and the notebook come from that run.
- Notebook `notebooks/01_xai_project.ipynb` generated with `scripts/build_notebook.py` (text in
  `scripts/notebook_text.md`, code in `scripts/notebook_code.py`) and executed without errors with nbconvert.
- Fix: JSON files were written in cp1252 on Windows; UTF-8 is now forced.
- **Pending Matteo's decision:** the optional horizon extension (3/5/10/15 min, section 9) has not been started, as
  the briefing says. The optional counterfactual has not been done either.

## 2026-11-19 — Complementary analyses (requested by Matteo)

- **Paired TDA difference (B→B, test):** AUROC(LightGBM + TDA) − AUROC(LightGBM) = +0.006, 95 % CI [−0.002; +0.014]
  by paired patient-level bootstrap (1,000 replicates, seed 42, 112 test patients), P(difference ≤ 0) = 0.068.
  Computed on `results/metrics/preds_B_test.parquet`. The CI includes 0: a small gain, not significant at 5 %.
- **SHAP share of TDA in the BT model:** 14.1 % of the total |SHAP|; the best one is `TDA_MAP_h0_entropy` (rank 7,
  3.6 %), then `TDA_HR_h1_total` (rank 8, 3.0 %). ALE of `TDA_MAP_h0_entropy`: range 1.7 pp.
- **Redundancy of the classical features (train B, |Spearman|):** 19 pairs > 0.8; maxima MAP_slope10–DBP_slope10
  0.94, MAP_slope10–SBP_slope10 0.93, MAP_slope5–SBP/DBP_slope5 0.92.

## 2026-11-19/22 — Extension approved by Matteo: scenario N (natural population) and neural networks

**Motivation (Matteo, 2026-11-19):** the model must be usable in any situation, not only in A or B; and more powerful
models (neural networks) should be tried. A and B are kept as experimental designs; N is the "deployable" model.

**Scenario N.** All non-excluded samples (same exclusions as A/B, MAP_now ≥ 65), without selecting negatives and at
the natural prevalence; same patient split. A and B are subsets of N (new test in `tests/test_sanity.py`); when
rebuilt, A and B come out identical to the saved ones (checked with `assert_frame_equal`). Sizes: train 180,736
(prevalence 3.1 %), val 34,588, test 37,188 (1,250 positives, 3.4 %; 7,434 in the 65–75 gray zone, prevalence 11 %).
Evaluation on test A, test B, test N and two strata of test N: gray zone (65–75, not matched: here the current MAP
does carry some information, MAP threshold = 0.656) and MAP > 75.

**New models** (`src/deep.py`, PyTorch 2.11 + CUDA, RTX 5070): MLP on the 34 features; residual 1D CNN with
dilations on the raw 10-min signal (5 signals × 300 points, standardized with train statistics + missing-value
mask); bidirectional GRU on the same signal (downsampled to 4 s). Early stopping on validation AUROC, search over 3
capacities per architecture on validation, ensemble of 3 seeds. In addition, LR and LightGBM trained on N with the
same pipeline as A/B (LightGBM-N: 3 leaves, 452 trees, AUROC train 0.877 / val 0.857). The alarm threshold is always
set on the validation set of the training scenario (sens ≈ 0.80).

**Results (test AUROC; 95 % patient-level bootstrap CIs in `results/metrics/ext/ext_metrics.csv`, figs. 30–31):**

| Train · model | Test A | Test B | Test N | N gray zone | N MAP > 75 |
|---|---|---|---|---|---|
| MAP threshold | 0.921 | 0.503 | 0.803 | 0.656 | 0.676 |
| A · LightGBM | 0.961 | 0.628 | 0.847 | 0.698 | 0.809 |
| A · GRU | 0.963 | 0.538 | 0.846 | 0.678 | 0.806 |
| B · LightGBM | 0.744 | 0.655 | 0.711 | 0.666 | 0.714 |
| B · GRU | 0.516 | 0.653 | 0.554 | 0.675 | 0.595 |
| B · CNN | 0.271 | 0.619 | 0.395 | 0.642 | 0.452 |
| N · LightGBM | 0.947 | 0.621 | 0.853 | 0.714 | 0.806 |
| N · CNN | 0.942 | 0.635 | 0.848 | 0.722 | 0.782 |
| N · GRU | 0.950 | 0.639 | 0.858 | 0.724 | 0.813 |

Paired differences (`paired_differences.csv`, 1,000 patient-level replicates):
- Matched gray zone (B): GRU-B − LightGBM-B = −0.002 [−0.026; 0.020]; CNN-B −0.036 [−0.071; 0.000];
  MLP-B −0.021 [−0.059; 0.011]. **The networks do not beat LightGBM.** The GRU-B had 0.702 on validation vs 0.672 for
  LightGBM, but on test it is the same: optimism from selecting on validation.
- Test N: GRU-N − LightGBM-N = +0.004 [−0.005; 0.014]; CNN-N −0.005 [−0.016; 0.003]. No differences.
  LightGBM-N − MAP threshold = +0.050 [0.026; 0.078].
- General model vs specialist: on B, LightGBM-N − LightGBM-B = −0.034 [−0.058; −0.008] (the specialist wins slightly
  in the matched gray zone); in the natural gray zone, LightGBM-N − LightGBM-B = +0.049 [0.022; 0.076] (the general
  model wins, since it can use the MAP level, which is informative when not matched).
- Operating point on test N (model N): sensitivity ≈ 0.78–0.80, PPV ≈ 0.10–0.11 and **18–21 false alarms per hour**.
  At the natural prevalence (3.4 %), about one alarm in ~9 is true.
- Models trained only on B break outside their band: CNN-B 0.271 on test A (worse than chance, inverted ranking),
  GRU-B 0.516. They never saw MAP > 75: a specialist must only be used inside its domain.

**XAI of the extension (`ext_xai_summary.json`, figs. 32–34):**
- TreeSHAP of LightGBM-N by band (fig. 32): the current MAP is 16 % of the |SHAP| with MAP > 75 and 29 % in the gray
  zone; it is followed by the minimum MAP, the % of time < 70 and the 2-min DBP/SBP slopes (6–7 % each). The general
  model combines level and trend; in the gray zone it relies *more* on the level, not less.
- Integrated Gradients (own implementation, baseline = train mean) of the CNN (fig. 33): completeness verified
  (median error 0.01–0.03 in logit vs median |f(x) − f(0)| 0.9–2.9). CNN-N: attribution concentrates on the last ~1
  min (56 % in the last 2 min in the gray zone; 47 % with MAP > 75) and on the MAP (34 % in the gray zone). CNN-B:
  attribution spread over the window (28 % in the last 2 min) and a peak at the initial edge (−10 min), very probably
  an artifact of the convolution padding.
- Model randomization sanity check (Adebayo): Spearman between the IG map of the trained model and that of the same
  network with random weights = 0.31 (CNN-B), 0.32 (CNN-N, MAP > 75) and **0.60 (CNN-N, gray zone)**. In the last
  case much of the structure of the map (concentration at the end of the window) also appears without training: part
  of the "explanation" is imposed by the architecture and the input (IG = input × gradient), not by what was learned.
  Fig. 33 must be read with that caveat.
- Attribution by signal (fig. 34), CNN-B (IG) vs LightGBM-B (SHAP grouped by signal): they agree on MAP/SBP
  (~0.22–0.27), but the CNN gives more to HR (0.17 vs 0.07) and SpO₂ (0.12 vs 0.02), and less to DBP (0.20 vs 0.42).
  Two models with similar AUROC (0.619 vs 0.655, overlapping CIs) attribute differently: another face of the
  Rashomon effect / underspecification.

**Decisions / reading for the report:**
1. More model power does not make up for missing information: in the gray zone every family (linear, trees, MLP,
   CNN, GRU) stays at 0.62–0.66, with non-significant differences. The ceiling is set by the problem (no data on
   interventions, only 2-s numeric signals), not by the model.
2. The model to deploy would be the general one (N): AUROC 0.85 overall, 0.71–0.72 in the natural gray zone, but ~19
   false alarms/h. A global AUROC of 0.85 hides that the performance where it matters is much lower; that is why
   results must always be reported by stratum.
3. LightGBM remains the main model for XAI: it performs like the networks and allows exact TreeSHAP.
