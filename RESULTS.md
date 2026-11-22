# Bitácora de experimentos

## Plan por hitos

| Día | Hito | Hecho cuando… | Estado |
|---|---|---|---|
| 1 | Entorno, descarga, limpieza, ventanas, etiquetas, split | Tablas A y B generadas, tests de cordura pasan, figura de comprobación | En curso |
| 2 | Features clásicas + TDA, modelos, métricas | Matriz de experimentos con IC bootstrap en `results/metrics/` | Pendiente |
| 3 | XAI global y local | SHAP (A frente a B), ALE, permutation, casos locales | Pendiente |
| 4 | Evaluación de explicaciones | Aleatorización, ROAR, estabilidad, acuerdo entre métodos | Pendiente |
| 5 | Notebook, README, limpieza | Repo reproducible desde cero | Pendiente |
| 6–7 | Informe (Matteo) | Soporte con figuras, tablas y números | Pendiente |

Orden de trabajo: primero punta a punta con ~20 casos, luego escalar a ~800.

---

## 2026-11-14 — Configuración del entorno

- Python del sistema: 3.14.5 (demasiado nuevo para garantizar ruedas de ripser/shap/lightgbm en Windows).
  **Decisión:** venv con `uv` y Python 3.12.13 en `.venv/` (no hay conda instalado).
- Hardware: RTX 5070 Laptop (8 GB), 20 núcleos lógicos. Todo el pipeline irá en CPU.
- Librerías probadas en Windows: lightgbm 4.7.0, shap 0.54.1, ripser 0.6.15, vitaldb 1.7.2 — todas funcionan.
- Pistas VitalDB verificadas: `Solar8000/ART_MBP`, `ART_SBP`, `ART_DBP`, `HR`, `PLETH_SPO2`.
  3.724 casos tienen las cinco pistas. Caso 1 a 2 s: 5.772 muestras, ~6 % NaN por pista.
- Aviso: `vitaldb.find_cases` está marcado como obsoleto (sigue funcionando); se usará y se cacheará la lista de casos.

## 2026-11-14 — Día 1: datos, limpieza, etiquetado (desarrollo con 20 casos)

- Descarga: 1,6–1,8 s por caso. ~10 % de los candidatos se rechazan por tener < 60 min de MAP válida.
- Con 20 casos salen ~5.700 muestras candidatas (~250 positivas). La TDA cuesta **~116 ms por ventana y señal**.
  **Decisión:** la TDA solo se calcula para las filas finales del escenario B, que es donde se usa (ablación
  B ± TDA). Calcularla para todas las muestras de A costaría unos 50 min sin aportar nada a las preguntas.
- **Decisión de limpieza (añadido nuestro):** la figura de comprobación mostraba picos de lavado o extracción
  (MAP hasta ~200 y caídas bruscas de pocos segundos) que la regla de presión de pulso no detecta. Añadida una regla
  de picos **causal**: NaN si |x − mediana de los 60 s anteriores| > 30 mmHg. Después de aplicarla la figura queda
  limpia y los eventos no cambian.
- **Decisión de etiquetado (añadido nuestro):** también se excluyen las muestras con > 20 % de MAP ausente en el
  *horizonte*, porque sin datos no se puede afirmar que no haya evento.
- Escenario A: train con prevalencia natural; val y test submuestreados al 20 %. Escenario B: emparejamiento de
  MAP_now por bins de 1 mmHg con 4 negativos por positivo en cada split (prevalencia del 20 %; si un bin no tiene
  suficientes negativos, se submuestrean los positivos de ese bin).
- Umbral de "barra H1 larga" de la TDA: percentil 75 de las vidas H1 en 1.000 ventanas de *train* de B (global,
  no por diagrama, para que el conteo no sea trivialmente ~25 % de las barras).
- Tests de cordura (`tests/test_sanity.py`): 7 de 7 pasan (sin fuga temporal en las features clásicas ni en la TDA,
  splits disjuntos, histogramas de MAP_now idénticos en B, exclusiones y etiquetas verificadas contra los eventos
  recalculados).
- Limitación conocida: la interpolación de huecos ≤ 10 s usa el primer valor válido tras el hueco. Si el hueco toca
  el final de la ventana, ese valor puede ser de hasta 2 s posterior a *t*. El efecto es despreciable y se documenta.
- Figura: `results/figures/00_comprobacion_etiquetado.png`.

## 2026-11-14 — Dataset completo (800 casos)

- 888 candidatos descargados; 88 rechazados por tener < 60 min de MAP válida → **800 casos**; 793 aportan muestras.
  Horas monitorizadas: train 2.076 h, val 396 h, test 423 h.
- 192.061 muestras candidatas; 7.901 positivas.
- Prevalencia natural (antes de submuestrear): A 5,3 % (train), 5,7 % (val), 5,8 % (test); B 10,0 %, 9,3 % y
  11,0 %.
- Tablas finales: A train 104.638 (5.578 positivos, prevalencia natural), A val 5.365 y A test 6.250 (20 %);
  B train 17.480 (3.496 positivos), B val 3.510 y B test 3.780 (756 positivos), todas emparejadas en MAP_now y al
  20 %.
- TDA: 24.770 ventanas (filas de B) × 2 señales en **23,6 min** con 19 procesos (más que los ~7 min estimados: el
  reparto por caso está desequilibrado). Umbral de barra larga H1 = 0,2145.
- Los 7 tests de cordura pasan también sobre el dataset completo.

## 2026-11-14 — Día 2: modelos y matriz de experimentos (`results/metrics/main_metrics.csv`)

### Primera ejecución (descartada por sobreajuste)
- Selección de LightGBM = máxima AUROC de validación. Modelo B: num_leaves 63, min_child 20, 47 árboles →
  **AUROC 0,889 en train frente a 0,671 en val**: sobreajustado, y el enunciado pide un modelo principal que no lo
  esté.
- En esa ejecución el modelo A (num_leaves 31, 145 árboles) daba A→B AUROC = **0,490** [0,453–0,531] en test B.

### Decisión: regla de selección anti-sobreajuste
- Entre las configuraciones a ≤ 0,005 de la mejor AUROC de validación se elige la de **menor diferencia
  train−val**. La rejilla se amplía hacia más regularización (num_leaves 3–63, min_child 50–800, λ hasta 50) y se
  hacen 30 pruebas.
- Resultado: A train 0,968 frente a val 0,963 (diferencia 0,005). B train 0,766 frente a val 0,669 (diferencia
  0,097, antes 0,218). B+TDA 0,782 frente a 0,675. La regresión logística de B: 0,686 frente a 0,658. La
  diferencia que queda en B parece estructural (señal débil, heterogeneidad entre pacientes): la val sigue en su
  máximo (0,672 frente a la mejor posible, 0,676).

### Resultados en test (IC 95 % bootstrap por paciente, 1.000 réplicas; prevalencia de test 20 %)

| Entrena→Evalúa | Modelo | AUROC | AUPRC | Sens | VPP | FA/h |
|---|---|---|---|---|---|---|
| —→A | Umbral MAP | 0,921 [0,885–0,948] | 0,877 | 0,79 | 0,79 | 2,5 |
| A→A | Reg. logística | 0,941 [0,915–0,961] | 0,889 | 0,77 | 0,88 | 1,3 |
| A→A | LightGBM | 0,961 [0,946–0,974] | 0,921 | 0,78 | 0,93 | 0,7 |
| —→B | Umbral MAP | 0,503 [0,467–0,542] | 0,201 | 0,73 | 0,20 | 11,3 |
| A→B | Reg. logística | 0,536 [0,496–0,580] | 0,225 | 0,98 | 0,21 | 14,8 |
| A→B | LightGBM (umbral val A) | 0,628 [0,594–0,661] | 0,295 | 1,00 | 0,20 | 15,6 |
| A→B | LightGBM (umbral val B) | 0,628 | 0,295 | 0,78 | 0,24 | 9,7 |
| B→B | Reg. logística | 0,628 [0,574–0,680] | 0,311 | 0,81 | 0,23 | 10,6 |
| B→B | LightGBM | 0,655 [0,609–0,697] | 0,327 | 0,85 | 0,24 | 10,7 |
| B→B | LightGBM + TDA | 0,661 [0,613–0,706] | 0,331 | 0,84 | 0,24 | 10,5 |

(Las cifras exactas, F1, F2, Brier y los IC de todas las métricas están en `main_metrics.csv`.)

**Lectura:**
1. **El resultado "de paper" es casi todo MAP actual:** el umbral de MAP ya da 0,921 en A; LightGBM solo añade
   +0,04.
2. **En la zona gris emparejada, la MAP actual no sirve (0,503, por construcción)**, y el modelo A con el umbral
   elegido en A dispara la alarma en el 100 % de las muestras de B (sens 1,00, VPP = prevalencia). Su calibración
   en B es desastrosa (Brier 0,763; predice ~0,9–1,0 para todo). En A, toda muestra con MAP ≤ 75 era positiva: el
   modelo aprendió "zona gris = hipotensión".
3. **Entrenar en B** sube la AUROC en la zona gris hasta 0,655 [0,61–0,70]. Hay señal real, pero modesta, y con
   ~10 falsas alarmas por hora de evaluación en zona gris (cada evaluación de 30 s cuenta como una alarma, sin
   agruparlas: es una cota superior). La mejora frente a la logística (0,628) está dentro de los IC.
4. **La TDA no aporta:** 0,661 frente a 0,655, con IC casi idénticos. Por semilla: 0,655 ± 0,004 frente a
   0,653 ± 0,003. Resultado nulo; se documenta y no se "arregla".
5. Estabilidad por semilla de las métricas: DE de la AUROC ≤ 0,004 en todos los modelos (`per_seed_metrics.csv`).

### Sensibilidad A→B a los hiperparámetros (`sensitivity_A_configs_on_B.csv`, figura 04)
- Las 30 configuraciones del modelo A son **indistinguibles en val A (0,961–0,965)**, pero en val B van de
  **0,485 a 0,637**. La correlación entre ambos rankings no es significativa (Spearman 0,25; p = 0,18). Los
  árboles de 3 hojas (casi aditivos) conservan algo de señal en B (~0,62–0,64); los profundos caen al azar.
- Interpretación: *infraespecificación* (D'Amour et al., 2022). El protocolo de validación sesgado no sirve para
  elegir entre modelos que se comportan de forma muy distinta en los casos difíciles. Por eso el A→B de la primera
  ejecución (0,490) y el de la definitiva (0,628) difieren tanto.

## 2026-11-14 — Día 3: XAI global y local (`results/metrics/xai/`)

- La aditividad de TreeSHAP se verifica: base + Σ SHAP = log-odds medio del ensemble (error máximo ~1e-14).
- **Ranking SHAP (proporción del |SHAP| medio):**
  - Modelo A en test A: MAP_now 38 %, MAP_min 9 %, MAP_frac_below70 7 %, …
  - Modelo A aplicado a test B: **MAP_now 69 %**. El modelo A sigue leyendo el nivel en la zona gris, donde no
    discrimina.
  - Modelo B en test B: **DBP_slope2 24 %, MAP_min 13 %, SBP_slope2 13 %, PP_mean 12 %**, DBP_slope5 7 %;
    MAP_now 0,5 %.
- En el beeswarm de A, MAP_now ≤ 75 recibe +6 a +8 log-odds: el atajo es visible directamente.
- **ALE (implementación propia) del modelo B:** DBP_slope2 < ~−1 mmHg/min → hasta +12,5 pp de probabilidad
  respecto a una PAD estable. MAP_min < 65 en la ventana → +2,7 pp (salto en 65). La TDA tiene efectos < 2 pp. El
  PDP sobreestima el escalón de MAP_now en el modelo A (0,76 frente a 0,63 en el ALE); en las pendientes de B, ALE y
  PDP casi coinciden.
- **Permutation importance (val):** en A, MAP_now provoca una caída de AUROC de 0,155 y todas las demás < 0,006. En
  B: DBP_slope2 0,042, MAP_min 0,015, PP_mean 0,012.
- **Casos locales** (score mediano de cada grupo, umbral 0,14 = sens 0,80 en val B): VP caso 5100 (lo explica
  sobre todo MAP_min = 49, que viene de un tramo con hueco, posible artefacto); FP caso 1752 (la PAD cae 2–5 min y
  después la MAP se recupera: ¿intervención?); FN caso 2331 (la caída empieza después de t, sin precursor).
- **Decisión:** se añaden a la figura ALE las 3 features más importantes de B (DBP_slope2, MAP_min, SBP_slope2),
  porque las del briefing (MAP_slope5, SI_now) son secundarias en B.

## 2026-11-14 — Día 4: evaluación de las explicaciones

- **Aleatorización** (etiquetas permutadas, modelo reentrenado desde cero, 3 repeticiones): suma de |SHAP| real
  frente a aleatorio: A 3,68 frente a ~0,40 (×9), B 0,98 frente a ~0,27 (×4). Spearman del ranking con el real: A
  0,20, B 0,06. AUROC test ~0,48 y ~0,53. → Las explicaciones **pasan** la prueba.
- **ROAR (reentrenando):** A: top-1 (MAP_now) 0,961 → 0,954; top-10 → 0,937 (al azar: 0,960). B: top-1 0,654 →
  0,657 (sin pérdida); top-3 0,643; top-10 0,617 (al azar: 0,657). B+TDA: top-10 0,622. → **Hay mucha
  redundancia**: SHAP indica de qué depende el modelo, no qué información es imprescindible.
- **Estabilidad entre semillas:** Spearman del ranking global A 0,98, B 0,92, B+TDA 0,92; top-5 1,0 / 1,0 / 0,92.
  Local (por instancia, B): mediana 0,83 y percentil 10 de 0,72.
- **Acuerdo SHAP frente a permutación (val):** Spearman A 0,66, B 0,61, B+TDA 0,66; solapamiento del top-5 0,6 /
  0,8 / 0,8.
- **Acción 4.1, modelo reducido** (`parsimonious_B.csv`, ranking SHAP en *validación*): con 5 features, AUROC 0,653
  frente a 0,656 con 34; con 3 features, 0,639. **Decisión:** proponer el modelo de 5 features como versión
  explicable. La TDA queda descartada.

## 2026-11-14 — Día 5: reproducibilidad, notebook y README

- Ejecución final limpia `run_all.py --train --xai --xai-eval` (~10 min): `main_metrics.csv` es **byte a byte
  idéntico** a la ejecución anterior. Todos los números de este archivo, del README y del notebook salen de esa
  ejecución.
- Notebook `notebooks/01_proyecto_xai.ipynb` generado con `scripts/build_notebook.py` (texto en
  `scripts/notebook_text.md`, código en `scripts/notebook_code.py`) y ejecutado sin errores con nbconvert.
- Corrección: los JSON se escribían en cp1252 en Windows; ahora se fuerza UTF-8.
- **Pendiente de decisión de Matteo:** la extensión opcional del horizonte (3/5/10/15 min, sección 9) no se ha
  empezado, como indica el briefing. El contrafactual opcional tampoco se ha hecho.

## 2026-11-19 — Análisis complementarios (a petición de Matteo)

- **Diferencia emparejada TDA (B→B, test):** AUROC(LightGBM + TDA) − AUROC(LightGBM) = +0,006, IC 95 %
  [−0,002; +0,014] por bootstrap emparejado a nivel de paciente (1.000 réplicas, semilla 42, 112 pacientes de test),
  P(diferencia ≤ 0) = 0,068. Calculado sobre `results/metrics/preds_B_test.parquet`. El IC incluye el 0: mejora
  pequeña y no significativa al 5 %.
- **Cuota SHAP de la TDA en el modelo BT:** 14,1 % del |SHAP| total; la mejor es `TDA_MAP_h0_entropy` (puesto 7,
  3,6 %), luego `TDA_HR_h1_total` (puesto 8, 3,0 %). ALE de `TDA_MAP_h0_entropy`: rango 1,7 pp.
- **Redundancia de las features clásicas (train B, |Spearman|):** 19 pares > 0,8; máximos MAP_slope10–DBP_slope10
  0,94, MAP_slope10–SBP_slope10 0,93, MAP_slope5–SBP/DBP_slope5 0,92.

## 2026-11-19/22 — Extensión aprobada por Matteo: escenario N (población natural) y redes neuronales

**Motivación (Matteo, 2026-11-19):** el modelo debe poder usarse en cualquier situación, no solo en A o en B; y
probar modelos más potentes (redes neuronales). A y B se mantienen como diseños experimentales; N es el modelo
"desplegable".

**Escenario N.** Todas las muestras no excluidas (mismas exclusiones que A/B, MAP_now ≥ 65), sin seleccionar
negativos y con la prevalencia natural; mismo split por paciente. A y B son subconjuntos de N (test nuevo en
`tests/test_sanity.py`); al reconstruir, A y B salen idénticos a los guardados (comprobado con
`assert_frame_equal`). Tamaños: train 180.736 (prevalencia 3,1 %), val 34.588, test 37.188 (1.250 positivos,
3,4 %; 7.434 en zona gris 65–75, prevalencia 11 %). Evaluación en test A, test B, test N y dos estratos del test N:
zona gris (65–75, sin emparejar: aquí la MAP actual sí aporta algo, umbral MAP = 0,656) y MAP > 75.

**Modelos nuevos** (`src/deep.py`, PyTorch 2.11 + CUDA, RTX 5070): MLP sobre las 34 features; CNN 1D residual con
dilataciones sobre la señal cruda de 10 min (5 señales × 300 puntos, estandarizadas con estadísticas de train +
máscara de ausentes); GRU bidireccional sobre la misma señal (submuestreada a 4 s). Early stopping por AUROC de
validación, búsqueda de 3 capacidades por arquitectura en validación, ensemble de 3 semillas. Además, LR y LightGBM
entrenados en N con el mismo pipeline que A/B (LightGBM-N: 3 hojas, 452 árboles, AUROC train 0,877 / val 0,857).
Umbral de aviso siempre fijado en la validación del escenario de entrenamiento (sens. ≈ 0,80).

**Resultados (AUROC test; IC 95 % bootstrap por paciente en `results/metrics/ext/ext_metrics.csv`, fig. 30–31):**

| Entrena · modelo | Test A | Test B | Test N | N zona gris | N MAP > 75 |
|---|---|---|---|---|---|
| Umbral MAP | 0,921 | 0,503 | 0,803 | 0,656 | 0,676 |
| A · LightGBM | 0,961 | 0,628 | 0,847 | 0,698 | 0,809 |
| A · GRU | 0,963 | 0,538 | 0,846 | 0,678 | 0,806 |
| B · LightGBM | 0,744 | 0,655 | 0,711 | 0,666 | 0,714 |
| B · GRU | 0,516 | 0,653 | 0,554 | 0,675 | 0,595 |
| B · CNN | 0,271 | 0,619 | 0,395 | 0,642 | 0,452 |
| N · LightGBM | 0,947 | 0,621 | 0,853 | 0,714 | 0,806 |
| N · CNN | 0,942 | 0,635 | 0,848 | 0,722 | 0,782 |
| N · GRU | 0,950 | 0,639 | 0,858 | 0,724 | 0,813 |

Diferencias emparejadas (`paired_differences.csv`, 1.000 réplicas por paciente):
- Zona gris emparejada (B): GRU-B − LightGBM-B = −0,002 [−0,026; 0,020]; CNN-B −0,036 [−0,071; 0,000];
  MLP-B −0,021 [−0,059; 0,011]. **Las redes no mejoran a LightGBM.** La GRU-B tenía 0,702 en validación frente a
  0,672 de LightGBM, pero en test queda igual: optimismo por seleccionar en validación.
- Test N: GRU-N − LightGBM-N = +0,004 [−0,005; 0,014]; CNN-N −0,005 [−0,016; 0,003]. Sin diferencias.
  LightGBM-N − umbral MAP = +0,050 [0,026; 0,078].
- Modelo general frente al especialista: en B, LightGBM-N − LightGBM-B = −0,034 [−0,058; −0,008] (el especialista
  gana algo en la zona gris emparejada); en la zona gris natural, LightGBM-N − LightGBM-B = +0,049 [0,022; 0,076]
  (gana el general, que puede usar el nivel de MAP, informativo cuando no se empareja).
- Punto de operación en test N (modelo N): sensibilidad ≈ 0,78–0,80, VPP ≈ 0,10–0,11 y **18–21 falsas alarmas por
  hora**. Con la prevalencia natural (3,4 %), un aviso de cada ~9 es verdadero.
- Los modelos entrenados solo en B se rompen fuera de su franja: CNN-B 0,271 en test A (peor que el azar, ranking
  invertido), GRU-B 0,516. Nunca vieron MAP > 75: un especialista solo debe usarse dentro de su dominio.

**XAI de la extensión (`ext_xai_summary.json`, fig. 32–34):**
- TreeSHAP de LightGBM-N por franja (fig. 32): la MAP actual es el 16 % del |SHAP| con MAP > 75 y el 29 % en la
  zona gris; le siguen MAP mínima, % tiempo < 70 y las pendientes de PAD/PAS a 2 min (6–7 % cada una). El modelo
  general combina nivel y tendencia; en la zona gris se apoya *más* en el nivel, no menos.
- Integrated Gradients (implementación propia, base = media de train) de la CNN (fig. 33): completitud verificada
  (error mediano 0,01–0,03 en logit frente a |f(x) − f(0)| mediano 0,9–2,9). CNN-N: la atribución se concentra en el
  último ~1 min (56 % en los 2 últimos min en zona gris; 47 % con MAP > 75) y en la MAP (34 % en zona gris). CNN-B:
  atribución repartida por la ventana (28 % en los 2 últimos min) y un pico en el borde inicial (−10 min), muy
  probablemente un artefacto del padding de las convoluciones.
- Sanity check de aleatorización del modelo (Adebayo): Spearman entre el mapa de IG del modelo entrenado y el de la
  misma red con pesos aleatorios = 0,31 (CNN-B), 0,32 (CNN-N, MAP > 75) y **0,60 (CNN-N, zona gris)**. En este
  último caso buena parte de la estructura del mapa (concentración al final de la ventana) aparece también sin
  entrenar: parte de la "explicación" la impone la arquitectura y la entrada (IG = entrada × gradiente), no lo
  aprendido. Hay que leer la fig. 33 con esa reserva.
- Atribución por señal (fig. 34), CNN-B (IG) frente a LightGBM-B (SHAP agrupado por señal): coinciden en MAP/PAS
  (~0,22–0,27), pero la CNN reparte más hacia FC (0,17 frente a 0,07) y SpO₂ (0,12 frente a 0,02), y menos a la PAD
  (0,20 frente a 0,42). Dos modelos con el mismo AUROC (0,619 frente a 0,655, IC solapados) atribuyen de forma
  distinta: otra cara del efecto Rashomon/infraespecificación.

**Decisiones / lectura para el informe:**
1. Más potencia de modelo no compensa la falta de información: en la zona gris todas las familias (lineal, árboles,
   MLP, CNN, GRU) se quedan en 0,62–0,66, con diferencias no significativas. El techo lo marca el problema (sin
   datos de intervenciones, solo numéricas a 2 s), no el modelo.
2. El modelo a desplegar sería el general (N): AUROC 0,85 global, 0,71–0,72 en la zona gris natural, pero ~19
   falsas alarmas/h. Un AUROC global de 0,85 esconde que el rendimiento donde importa es mucho menor; por eso hay que
   reportar siempre por estratos.
3. LightGBM sigue siendo el modelo principal para la XAI: rinde igual que las redes y permite TreeSHAP exacto.
