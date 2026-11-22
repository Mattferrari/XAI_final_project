# Predicción explicable de hipotensión intraoperatoria (VitalDB)

Proyecto final de *Explicabilidad y Ética Social* (Máster en IA, ICAI, 2026-27), Opción A.

## Problema

Se trata de predecir con **5 minutos de antelación** un episodio de hipotensión intraoperatoria (MAP < 65 mmHg mantenida
≥ 60 s) a partir de las constantes numéricas del monitor (MAP, PAS, PAD, FC y SpO₂ a 2 s) y de usar XAI para responder
dos preguntas:

> ¿El modelo **anticipa** la hipotensión o solo **lee la MAP actual**? ¿Aportan algo las features **topológicas (TDA)**
> una vez eliminado el sesgo de selección de los negativos?

**Motivación.** Los modelos publicados sobre VitalDB tienen AUROC muy altos. Enevoldsen y Vistisen (2022) mostraron que
el sesgo de selección de los negativos (pacientes estables, con MAP alta) infla el poder predictivo de la MAP actual, y
Mulder et al. vieron que el HPI comercial rinde casi igual que un simple umbral de MAP. Este proyecto reproduce ese
escenario sesgado (**A**), lo corrige con negativos de la "zona gris" 65–75 mmHg y **emparejando la distribución de
MAP actual** entre clases (**B**), y usa XAI para ver qué cambia.

**Destinatario principal:** el anestesista, que ajusta la anestesia, los fluidos y los vasopresores durante toda la
intervención. Una alarma que solo repite "la MAP ya está baja" no le aporta nada; una que señala una *tendencia* sí.

## Datos

- **VitalDB** (Lee y Jung, 2022): 6.388 cirugías no cardiacas del Seoul National University Hospital, de acceso
  abierto. Se descargan con la librería `vitaldb`. Solo se usan las pistas numéricas del monitor Solar8000:
  `ART_MBP`, `ART_SBP`, `ART_DBP`, `HR` y `PLETH_SPO2`, remuestreadas a 2 s.
- **Casos:** los que tienen las cinco pistas (3.724) y al menos 60 min de MAP invasiva válida, en orden aleatorio con
  semilla fija. Se usan los primeros 800 elegibles.
- **Limpieza** ([src/preprocess.py](src/preprocess.py)): rangos fisiológicos; presión de pulso < 5 mmHg (lavado de
  la vía o amortiguación); picos de más de 30 mmHg respecto a la mediana de los 60 s anteriores (regla causal);
  interpolación de huecos ≤ 10 s; descarte de ventanas con > 20 % de valores ausentes.

## Diseño experimental

- **Muestra** = instante *t* (rejilla de 30 s), ventana de observación de 10 min (las features salen *solo* de ahí) y
  etiqueta = "empieza un evento en los 5 min siguientes".
- **Exclusiones:** ventanas que contienen un evento, los 15 min posteriores a un evento y MAP_now < 65.
- **Escenario A** (como en la literatura): los negativos tienen MAP_now > 75 y MAP > 75 durante todo el horizonte.
- **Escenario B** (corregido): las dos clases tienen 65 ≤ MAP_now ≤ 75, y la MAP_now se empareja por bins de 1 mmHg
  (4 negativos por positivo), de modo que **la MAP actual deja de separar las clases**.
- **Split por paciente** 70/15/15 con semilla fija ([data/splits.json](data/splits.json)), el mismo en todos los
  experimentos. La prevalencia de val y test es del 20 % en ambos escenarios, para que los AUPRC sean comparables.
- **Modelos:** umbral de MAP (−MAP_now, baseline equivalente al HPI), regresión logística L2, LightGBM (5 semillas,
  hiperparámetros ajustados en validación) y LightGBM + TDA.
- **TDA** ([src/tda.py](src/tda.py)): la ventana de MAP y la de FC se normalizan con z-score; después, embedding de
  Takens (d = 3, τ = 10 s), homología persistente de Vietoris–Rips (`ripser`, H0/H1) y resúmenes (vida máxima H1,
  persistencia total, nº de barras largas y entropías).
- **Métricas:** AUROC, AUPRC (con la prevalencia), Brier y calibración; punto de operación elegido en validación
  (sensibilidad ≈ 0,80), con sensibilidad, VPP, F1, F2 y falsas alarmas por hora en test. IC 95 % por bootstrap
  **a nivel de paciente** (1.000 réplicas).
- **XAI:** TreeSHAP (global, dependencia y local), ALE de implementación propia (con PDP como contraste),
  permutation importance, y evaluación de las explicaciones: aleatorización de etiquetas, eliminación con
  reentrenamiento (estilo ROAR), estabilidad entre semillas y acuerdo entre métodos.

## Cómo ejecutarlo

Requiere Python 3.12 (probado en Windows 11). Con [uv](https://github.com/astral-sh/uv):

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt    # en Linux/macOS: .venv/bin/python
.venv/Scripts/python.exe scripts/run_all.py --all                        # descarga + dataset + modelos + XAI
.venv/Scripts/python.exe -m pytest tests -q                              # tests de cordura del etiquetado
```

`scripts/run_all.py` admite etapas sueltas: `--download --n 800`, `--dataset`, `--checks`, `--train`, `--xai` y
`--xai-eval`. La extensión (escenario N y redes neuronales, requiere PyTorch; GPU recomendada) se lanza con
`--ext`: unas 1,5 h en una RTX 5070, reanudable porque los modelos terminados se cargan de disco. La descarga se cachea por caso en `data/raw/` y se puede reanudar. Tiempos aproximados en un portátil
con 20 núcleos: descarga de 800 casos en unos 25 min, dataset con TDA en unos 10 min, modelos con bootstrap en unos
5 min y XAI más su evaluación en unos 10 min.

El notebook [notebooks/01_proyecto_xai.ipynb](notebooks/01_proyecto_xai.ipynb) recorre la narrativa completa (datos →
modelos → XAI → acciones → crítica) cargando los resultados cacheados.

## Estructura

```
configs/default.yaml   parámetros (rutas, semillas, umbrales, ventanas, TDA)
src/                   download, preprocess, windows, features, tda, dataset, train, evaluate, xai, plots, plots_xai
                       extensión: extension (escenario N), deep (MLP/CNN/GRU + Integrated Gradients), ext_paired, plots_ext
scripts/run_all.py     pipeline completo con flags por etapa
tests/                 tests de cordura (sin fuga temporal, splits disjuntos, emparejamiento, exclusiones)
results/metrics/       CSV/JSON con todas las métricas y resultados de XAI
results/figures/       figuras (PNG 200 dpi + PDF)
RESULTS.md             bitácora de experimentos y decisiones
```

## Resultados clave

800 casos (793 con muestras); test con 117 pacientes en A y 112 en B, prevalencia fijada al 20 %. Todos los números
salen de [results/metrics/](results/metrics/); la bitácora completa está en [RESULTS.md](RESULTS.md).

| Entrena→Evalúa | Modelo | AUROC test [IC 95 %] | AUPRC | Sens / VPP | FA/h |
|---|---|---|---|---|---|
| —→A | Umbral de MAP actual | 0,921 [0,885–0,948] | 0,877 | 0,79 / 0,79 | 2,5 |
| A→A | LightGBM | 0,961 [0,946–0,974] | 0,921 | 0,78 / 0,93 | 0,7 |
| —→B | Umbral de MAP actual | 0,503 [0,467–0,542] | 0,201 | 0,73 / 0,20 | 11,3 |
| A→B | LightGBM (umbral de A) | 0,628 [0,594–0,661] | 0,295 | 1,00 / 0,20 | 15,6 |
| B→B | LightGBM | 0,655 [0,609–0,697] | 0,327 | 0,85 / 0,24 | 10,7 |
| B→B | LightGBM + TDA | 0,661 [0,613–0,706] | 0,331 | 0,84 / 0,24 | 10,5 |

1. **El rendimiento "de paper" es casi todo MAP actual.** El umbral de MAP ya da 0,92. SHAP muestra que el modelo A
   reparte el 38 % de su atribución a la MAP actual, y el 69 % cuando se aplica a la zona gris. En A, toda muestra
   con MAP ≤ 75 era positiva, y el modelo aprendió el atajo "zona gris = hipotensión": en B dispara la alarma en el
   100 % de los casos.
2. **Con los negativos corregidos, el modelo pasa de leer el nivel a leer la tendencia.** En el modelo B la MAP
   actual pesa un 0,5 % y dominan la pendiente de la PAD a 2 min, la MAP mínima de la ventana, la pendiente de la
   PAS y la presión de pulso. Según el ALE, una PAD que cae más de ~1 mmHg/min sube el riesgo hasta ~12 pp.
3. **La señal real en la zona gris es modesta** (AUROC 0,66, ~10 falsas alarmas por hora de evaluación) y **la TDA
   no aporta** una vez eliminado el sesgo.
4. **Acciones:** (a) reentrenar con negativos de zona gris corrige la alarma universal y la calibración (Brier 0,76 →
   0,15); (b) un modelo de **5 features** elegidas por SHAP en validación rinde igual que el de 34 (0,653 frente a
   0,656).
5. **Crítica de XAI:** las explicaciones pasan la aleatorización y son estables entre semillas a nivel global
   (ρ ≥ 0,92), pero el ROAR revela mucha redundancia: quitar la MAP actual del modelo A cuesta solo 0,007 de AUROC.
   SHAP y la permutación coinciden a medias (ρ ≈ 0,6). Además, 30 configuraciones indistinguibles en validación A
   (0,961–0,965) van de 0,49 a 0,64 en la zona gris: es **infraespecificación**, y la validación sesgada no sirve
   para elegir el modelo.

### Extensión: un modelo para todos los escenarios y modelos más potentes

A y B son diseños experimentales. El modelo que se desplegaría debe entrenarse con **todas** las muestras válidas
(escenario **N**: prevalencia natural del 3 %, mismo split por paciente). Además, se comparan modelos más potentes:
una MLP sobre las features y dos redes sobre la **señal cruda** de 10 min (CNN 1D y GRU). Todos se entrenan en A, B y
N y se evalúan en todos los test ([matriz completa](results/figures/30_matriz_auroc_extension.png)).

| Modelo | Test B (zona gris emparejada) | Test N (natural) | N, solo zona gris | N, solo MAP > 75 |
|---|---|---|---|---|
| Umbral de MAP actual | 0,503 | 0,803 | 0,656 | 0,676 |
| B · LightGBM | 0,655 | 0,711 | 0,666 | 0,714 |
| B · GRU (señal cruda) | 0,653 | 0,554 | 0,675 | 0,595 |
| N · LightGBM | 0,621 | 0,853 | 0,714 | 0,806 |
| N · CNN (señal cruda) | 0,635 | 0,848 | 0,722 | 0,782 |
| N · GRU (señal cruda) | 0,639 | 0,858 | 0,724 | 0,813 |

6. **Más potencia de modelo no aporta.** En la zona gris, las redes empatan con LightGBM (GRU − LightGBM =
   −0,002 [−0,026; 0,020], diferencia emparejada por paciente). El techo lo pone la información disponible, no el
   modelo.
7. **El modelo general (N)** obtiene 0,85 en la población natural, pero 0,71–0,72 en la zona gris y ~19 falsas alarmas
   por hora con sensibilidad 0,8. Un AUROC global alto esconde el rendimiento donde importa, así que hay que reportar
   por estratos. Los especialistas entrenados solo en B se rompen fuera de su franja (CNN-B: 0,27 en el test A).
8. **XAI de la extensión.** SHAP del modelo N por franjas muestra que en la zona gris usa *más* la MAP actual (29 %
   frente a 16 %). Integrated Gradients (implementación propia) de la CNN concentra la atribución en el último minuto,
   pero el sanity check de aleatorización da ρ = 0,60 en un caso: parte del mapa no depende de lo aprendido.

Figuras principales: [ranking SHAP A frente a B](results/figures/11_shap_ranking_A_vs_B.png),
[matriz de experimentos](results/figures/02_matriz_experimentos_ic.png),
[ALE frente a PDP](results/figures/13_ale_vs_pdp.png), [casos locales](results/figures/15_casos_locales_B.png),
[ROAR](results/figures/21_roar.png) y [sensibilidad a la configuración](results/figures/04_sensibilidad_configs_A_en_B.png).

## Referencias

- Lee, H. y Jung, C. (2022). VitalDB, a high-fidelity multi-parameter vital signs database in surgical patients.
  *Scientific Data*. https://physionet.org/content/vitaldb/1.0.0/
- Choe, S. et al. (2021). STEP-OP: Short-Term Event Prediction in the Operating Room. *JMIR Medical Informatics*.
  https://pmc.ncbi.nlm.nih.gov/articles/PMC8517810
- Jo, Y.-Y. et al. (2022). Predicting intraoperative hypotension using deep learning with waveforms of ABP, EEG and
  ECG. *PLOS ONE*. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9362925/
- Enevoldsen, J. y Vistisen, S. T. (2022). Performance of the Hypotension Prediction Index may be overestimated due
  to selection bias. *Anesthesiology* 137:283–9.
- Mulder, M. P. et al. Hypotension Prediction Index is equally effective in predicting intraoperative hypotension as
  a mean arterial pressure threshold. https://ouci.dntb.gov.ua/works/422b00B4
- Marco de zona gris (2025). *Journal of Clinical Monitoring and Computing*.
  https://link.springer.com/article/10.1007/s10877-025-01357-0
- Hernández-Lemus, E. et al. (2024). Topological Data Analysis in Cardiovascular Signals: An Overview. *Entropy*.
  https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10814033/
- Lundberg, S. y Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
- Apley, D. y Zhu, J. (2020). Visualizing the effects of predictor variables in black box supervised learning
  models. *JRSS-B*.
- Hooker, S. et al. (2019). A benchmark for interpretability methods in deep neural networks (ROAR). *NeurIPS*.
- Adebayo, J. et al. (2018). Sanity checks for saliency maps. *NeurIPS*.
- D'Amour, A. et al. (2022). Underspecification presents challenges for credibility in modern machine learning.
  *JMLR* 23(226).
- Sundararajan, M., Taly, A. y Yan, Q. (2017). Axiomatic attribution for deep networks (Integrated Gradients).
  *ICML*.
- Tralie, C., Saul, N. y Bar-On, R. (2018). Ripser.py: A lean persistent homology library for Python. *JOSS*.

## Créditos de código

No se ha copiado código externo. Se usan las librerías de código abierto listadas en `requirements.txt`: `vitaldb`
para el acceso a los datos, `ripser` (Tralie et al., 2018, *JOSS*) para la homología persistente, `shap` (TreeSHAP),
`lightgbm`, `scikit-learn` y `torch` (redes de la extensión). El ALE, Integrated Gradients, el beeswarm, el waterfall, el bootstrap por paciente y el procedimiento ROAR
son implementaciones propias. El código se ha desarrollado con ayuda de un asistente de IA generativa (Claude), tal
como permite el enunciado.
