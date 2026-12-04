# Explainable prediction of intraoperative hypotension (VitalDB)

Final project of *Explainability and Social Ethics* (Master in AI, ICAI, 2026-27), Option A.

## Problem

The goal is to predict an episode of intraoperative hypotension (MAP < 65 mmHg sustained ≥ 60 s) **5 minutes ahead**
from the numeric monitor signals (MAP, SBP, DBP, HR and SpO₂ at 2 s), and to use XAI to answer two questions:

> Does the model **anticipate** hypotension or does it just **read the current MAP**? Do **topological (TDA)**
> features add anything once the selection bias of the negatives is removed?

**Motivation.** Published models on VitalDB report very high AUROCs. Enevoldsen and Vistisen (2022) showed that the
selection bias of the negatives (stable patients with high MAP) inflates the predictive power of the current MAP, and
Mulder et al. found that the commercial HPI performs almost the same as a simple MAP threshold. This project
reproduces that biased scenario (**A**), corrects it with negatives from the 65–75 mmHg "gray zone" and **by
matching the current-MAP distribution** between classes (**B**), and uses XAI to see what changes.

**Main stakeholder:** the anesthesiologist, who adjusts anesthesia, fluids and vasopressors throughout the surgery. An
alarm that only repeats "the MAP is already low" adds nothing for them; one that points to a *trend* does.

## Data

- **VitalDB** (Lee and Jung, 2022): 6,388 open-access non-cardiac surgeries from Seoul National University Hospital,
  downloaded with the `vitaldb` library. Only the numeric tracks of the Solar8000 monitor are used: `ART_MBP`,
  `ART_SBP`, `ART_DBP`, `HR` and `PLETH_SPO2`, resampled to 2 s.
- **Cases:** those with all five tracks (3,724) and at least 60 min of valid invasive MAP, in a random order with a
  fixed seed. The first 800 eligible cases are used.
- **Cleaning** ([src/preprocess.py](src/preprocess.py)): physiological ranges; pulse pressure < 5 mmHg (line flush or
  damping); spikes of more than 30 mmHg relative to the median of the previous 60 s (causal rule); interpolation of
  gaps ≤ 10 s; windows with > 20 % missing values are discarded.

## Experimental design

- **Sample** = time *t* (30-s grid), a 10-min observation window (features come *only* from it) and label = "an event
  starts in the next 5 min".
- **Exclusions:** windows that contain an event, the 15 min after an event, and MAP_now < 65.
- **Scenario A** (as in the literature): negatives have MAP_now > 75 and MAP > 75 over the whole horizon.
- **Scenario B** (corrected): both classes have 65 ≤ MAP_now ≤ 75, and MAP_now is matched in 1-mmHg bins (4 negatives
  per positive), so that **the current MAP no longer separates the classes**.
- **Patient-level split** 70/15/15 with a fixed seed ([data/splits.json](data/splits.json)), the same in every
  experiment. Val and test prevalence is 20 % in both scenarios, so that AUPRC values are comparable.
- **Models:** MAP threshold (−MAP_now, baseline equivalent to HPI), L2 logistic regression, LightGBM (5 seeds,
  hyperparameters tuned on validation) and LightGBM + TDA.
- **TDA** ([src/tda.py](src/tda.py)): the MAP and HR windows are z-scored; then Takens embedding (d = 3, τ = 10 s),
  Vietoris–Rips persistent homology (`ripser`, H0/H1) and summaries (max H1 lifetime, total persistence, number of
  long bars and entropies).
- **Metrics:** AUROC, AUPRC (with the prevalence), Brier and calibration; operating point chosen on validation
  (sensitivity ≈ 0.80), with sensitivity, PPV, F1, F2 and false alarms per hour on test. 95 % CIs by **patient-level**
  bootstrap (1,000 replicates).
- **XAI:** TreeSHAP (global, dependence and local), our own ALE implementation (with PDP as contrast), permutation
  importance, and evaluation of the explanations: label randomization, remove-and-retrain (ROAR-style), stability
  across seeds and agreement between methods.

## How to run

Requires Python 3.12 (tested on Windows 11). With [uv](https://github.com/astral-sh/uv):

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt    # on Linux/macOS: .venv/bin/python
.venv/Scripts/python.exe scripts/run_all.py --all                        # download + dataset + models + XAI
.venv/Scripts/python.exe -m pytest tests -q                              # labeling sanity tests
```

`scripts/run_all.py` accepts single stages: `--download --n 800`, `--dataset`, `--checks`, `--train`, `--xai` and
`--xai-eval`. The extension (scenario N and neural networks; requires PyTorch, GPU recommended) runs with `--ext`:
about 1.5 h on an RTX 5070, and it is resumable because finished models are loaded from disk. The download is cached
per case in `data/raw/` and can be resumed. Approximate times on a 20-core laptop: download of 800 cases in about
25 min, dataset with TDA in about 10 min, models with bootstrap in about 5 min, and XAI plus its evaluation in about
10 min.

The notebook [notebooks/01_xai_project.ipynb](notebooks/01_xai_project.ipynb) walks through the whole narrative
(data → models → XAI → actions → critique) loading the cached results. The written report is [XAI_final_project.pdf](XAI_final_project.pdf).

## Structure

```
configs/default.yaml   parameters (paths, seeds, thresholds, windows, TDA)
src/                   download, preprocess, windows, features, tda, dataset, train, evaluate, xai, plots, plots_xai
                       extension: extension (scenario N), deep (MLP/CNN/GRU + Integrated Gradients), ext_paired, plots_ext
scripts/run_all.py     full pipeline with per-stage flags
tests/                 sanity tests (no temporal leakage, disjoint splits, matching, exclusions, A and B inside N)
results/metrics/       CSV/JSON with all metrics and XAI results
results/figures/       figures (PNG 200 dpi + PDF)
RESULTS.md             experiment log and decisions
XAI_final_project.pdf  written report
```

## Key results

800 cases (793 with samples); test with 117 patients in A and 112 in B, prevalence fixed at 20 %. All numbers come
from [results/metrics/](results/metrics/); the full log is in [RESULTS.md](RESULTS.md).

| Train→Test | Model | Test AUROC [95 % CI] | AUPRC | Sens / PPV | FA/h |
|---|---|---|---|---|---|
| —→A | Current-MAP threshold | 0.921 [0.885–0.948] | 0.877 | 0.79 / 0.79 | 2.5 |
| A→A | LightGBM | 0.961 [0.946–0.974] | 0.921 | 0.78 / 0.93 | 0.7 |
| —→B | Current-MAP threshold | 0.503 [0.467–0.542] | 0.201 | 0.73 / 0.20 | 11.3 |
| A→B | LightGBM (A threshold) | 0.628 [0.594–0.661] | 0.295 | 1.00 / 0.20 | 15.6 |
| B→B | LightGBM | 0.655 [0.609–0.697] | 0.327 | 0.85 / 0.24 | 10.7 |
| B→B | LightGBM + TDA | 0.661 [0.613–0.706] | 0.331 | 0.84 / 0.24 | 10.5 |

1. **The "paper" performance is almost all current MAP.** The MAP threshold already gives 0.92. SHAP shows that model
   A assigns 38 % of its attribution to the current MAP, and 69 % when applied to the gray zone. In A, every sample
   with MAP ≤ 75 was positive, and the model learned the shortcut "gray zone = hypotension": on B it raises the alarm
   on 100 % of the cases.
2. **With corrected negatives, the model moves from reading the level to reading the trend.** In model B the current
   MAP weighs 0.5 % and the 2-min DBP slope, the minimum MAP of the window, the SBP slope and the pulse pressure
   dominate. According to ALE, a DBP falling faster than ~1 mmHg/min raises the risk by up to ~12 pp.
3. **The real signal in the gray zone is modest** (AUROC 0.66, ~10 false alarms per evaluated hour) and **TDA adds
   nothing** once the bias is removed.
4. **Actions:** (a) retraining with gray-zone negatives fixes the universal alarm and the calibration (Brier 0.76 →
   0.15); (b) a model with **5 features** chosen by SHAP on validation performs the same as the 34-feature one (0.653
   vs 0.656).
5. **XAI critique:** the explanations pass randomization and are stable across seeds at the global level (ρ ≥ 0.92),
   but ROAR reveals a lot of redundancy: removing the current MAP from model A costs only 0.007 AUROC. SHAP and
   permutation agree only partially (ρ ≈ 0.6). Moreover, 30 configurations that are indistinguishable on validation A
   (0.961–0.965) range from 0.49 to 0.64 in the gray zone: this is **underspecification**, and the biased validation
   cannot be used to choose the model.

### Extension: one model for every scenario and more powerful models

A and B are experimental designs. The model that would be deployed must be trained on **all** valid samples
(scenario **N**: natural prevalence of 3 %, same patient split). More powerful models are also compared: an MLP on the
features and two networks on the **raw signal** of the 10-min window (1D CNN and GRU). All are trained on A, B and N
and evaluated on every test set ([full matrix](results/figures/30_extension_auroc_matrix.png)).

| Model | Test B (matched gray zone) | Test N (natural) | N, gray zone only | N, MAP > 75 only |
|---|---|---|---|---|
| Current-MAP threshold | 0.503 | 0.803 | 0.656 | 0.676 |
| B · LightGBM | 0.655 | 0.711 | 0.666 | 0.714 |
| B · GRU (raw signal) | 0.653 | 0.554 | 0.675 | 0.595 |
| N · LightGBM | 0.621 | 0.853 | 0.714 | 0.806 |
| N · CNN (raw signal) | 0.635 | 0.848 | 0.722 | 0.782 |
| N · GRU (raw signal) | 0.639 | 0.858 | 0.724 | 0.813 |

6. **More model power does not help.** In the gray zone, the networks tie with LightGBM (GRU − LightGBM = −0.002
   [−0.026; 0.020], patient-level paired difference). The ceiling is set by the available information, not by the
   model.
7. **The general model (N)** reaches 0.85 on the natural population, but 0.71–0.72 in the gray zone and ~19 false
   alarms per hour at sensitivity 0.8. A high global AUROC hides the performance where it matters, so results must be
   reported by stratum. Specialists trained only on B break outside their band (CNN-B: 0.27 on test A).
8. **XAI of the extension.** SHAP of model N by band shows that in the gray zone it uses the current MAP *more* (29 %
   vs 16 %). Integrated Gradients (own implementation) of the CNN concentrates the attribution on the last minute, but
   the randomization sanity check gives ρ = 0.60 in one case: part of the map does not depend on what was learned.

Main figures: [SHAP ranking A vs B](results/figures/11_shap_ranking_A_vs_B.png),
[experiment matrix](results/figures/02_experiment_matrix_ci.png),
[ALE vs PDP](results/figures/13_ale_vs_pdp.png), [local cases](results/figures/15_local_cases_B.png),
[ROAR](results/figures/21_roar.png) and [sensitivity to the configuration](results/figures/04_sensitivity_A_configs_on_B.png).

## References

- Lee, H. and Jung, C. (2022). VitalDB, a high-fidelity multi-parameter vital signs database in surgical patients.
  *Scientific Data*. https://physionet.org/content/vitaldb/1.0.0/
- Choe, S. et al. (2021). STEP-OP: Short-Term Event Prediction in the Operating Room. *JMIR Medical Informatics*.
  https://pmc.ncbi.nlm.nih.gov/articles/PMC8517810
- Jo, Y.-Y. et al. (2022). Predicting intraoperative hypotension using deep learning with waveforms of ABP, EEG and
  ECG. *PLOS ONE*. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9362925/
- Enevoldsen, J. and Vistisen, S. T. (2022). Performance of the Hypotension Prediction Index may be overestimated due
  to selection bias. *Anesthesiology* 137:283–9.
- Mulder, M. P. et al. Hypotension Prediction Index is equally effective in predicting intraoperative hypotension as
  a mean arterial pressure threshold. https://ouci.dntb.gov.ua/works/422b00B4
- Gray-zone framework (2025). *Journal of Clinical Monitoring and Computing*.
  https://link.springer.com/article/10.1007/s10877-025-01357-0
- Hernández-Lemus, E. et al. (2024). Topological Data Analysis in Cardiovascular Signals: An Overview. *Entropy*.
  https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10814033/
- Lundberg, S. and Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
- Apley, D. and Zhu, J. (2020). Visualizing the effects of predictor variables in black box supervised learning
  models. *JRSS-B*.
- Hooker, S. et al. (2019). A benchmark for interpretability methods in deep neural networks (ROAR). *NeurIPS*.
- Adebayo, J. et al. (2018). Sanity checks for saliency maps. *NeurIPS*.
- D'Amour, A. et al. (2022). Underspecification presents challenges for credibility in modern machine learning.
  *JMLR* 23(226).
- Sundararajan, M., Taly, A. and Yan, Q. (2017). Axiomatic attribution for deep networks (Integrated Gradients).
  *ICML*.
- Tralie, C., Saul, N. and Bar-On, R. (2018). Ripser.py: A lean persistent homology library for Python. *JOSS*.

## Code credits

No external code has been copied. The open-source libraries listed in `requirements.txt` are used: `vitaldb` for
data access, `ripser` (Tralie et al., 2018, *JOSS*) for persistent homology, `shap` (TreeSHAP), `lightgbm`,
`scikit-learn` and `torch` (networks of the extension). ALE, Integrated Gradients, the beeswarm, the waterfall, the
patient-level bootstrap and the ROAR procedure are our own implementations. The code was developed with the help of a
generative AI assistant (Claude), as the assignment allows.
