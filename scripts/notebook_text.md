# Predicción explicable de hipotensión intraoperatoria (VitalDB)

**Pregunta.** Se predice con 5 min de antelación la hipotensión intraoperatoria (MAP < 65 mmHg durante ≥ 60 s) a
partir de las constantes numéricas del monitor, y se usa XAI para responder: *¿el modelo anticipa la hipotensión o
solo lee la MAP actual?* y *¿aportan algo las features topológicas (TDA) una vez eliminado el sesgo de selección de
los negativos?*

**Destinatario:** el anestesista. Una alarma que solo repite "la MAP ya está baja" no le aporta nada.

Este notebook **no reentrena nada**: importa el código de `src/` y carga los resultados que genera
`python scripts/run_all.py --all`. Recorre la narrativa datos → modelos → XAI → acciones → crítica.
%%
## 1. Datos y diseño experimental

- 800 cirugías de VitalDB con vía arterial y al menos 60 min de MAP válida. Señales MAP, PAS, PAD, FC y SpO₂ a 2 s,
  con limpieza de artefactos (`src/preprocess.py`).
- Una muestra cada 30 s, con ventana de observación de 10 min antes de *t* (de ahí salen todas las features) y
  etiqueta = "empieza un evento en (t, t + 5 min]". Se excluyen los momentos ya hipotensos o en recuperación
  (15 min después de un evento).
- **Escenario A** (como en la literatura): negativos con MAP_now > 75 y MAP > 75 durante todo el horizonte.
- **Escenario B** (corregido): todas las muestras en la zona gris 65 ≤ MAP_now ≤ 75, con la **MAP_now emparejada**
  entre clases por bins de 1 mmHg.
- Split por paciente 70/15/15. Prevalencia del 20 % en val y test de ambos escenarios para que los AUPRC sean
  comparables (la natural se muestra abajo).
%%
**Comprobación visual del etiquetado** con 3 casos reales. La línea gris es la MAP limpia; las **franjas rojas
verticales** son los eventos de hipotensión, y la **franja amarilla horizontal** es la zona gris (65–75 mmHg). Cada
muestra se dibuja en su instante t a la altura de su MAP_now: **puntos rellenos = escenario A**, **cuadrados huecos =
escenario B**; rojo = positivo, azul = negativo. Los positivos se concentran justo antes de cada evento. Todos los
cuadrados están dentro de la franja amarilla, y cada cuadrado rojo coincide con un punto rojo, porque los positivos de B
son también positivos de A. Los negativos de A (puntos azules) están siempre por encima de 75, y los de B (cuadrados
azules), dentro de la zona gris. No hay muestras dentro de un evento ni en los 15 min posteriores.
%%
**Por qué A es "fácil".** Ser positivo no depende de MAP_now: exige que empiece un evento (MAP < 65 durante ≥ 60 s)
en los 5 min siguientes. Pero en A los negativos solo se aceptan con MAP > 75, así que una muestra con MAP_now ≤ 75 que
*no* va seguida de un evento se excluye del conjunto. Resultado: en A, toda muestra que queda con MAP_now ≤ 75 es
positiva, y basta con leer la MAP actual para acertar. En B, el emparejamiento deja exactamente 4 negativos por positivo en
cada bin de MAP_now y las medias coinciden, así que la MAP actual ya no puede separar las clases.
%%
## 2. Modelos y evaluación

Hay cuatro modelos: el umbral de MAP (score = −MAP_now, equivalente en la práctica al HPI), la regresión logística
L2, LightGBM y LightGBM + TDA. Los hiperparámetros se eligen en validación y LightGBM se entrena con 5 semillas. Los
IC 95 % salen de un bootstrap **por paciente** de 1.000 réplicas. El umbral de alarma se elige en validación para
una sensibilidad ≈ 0,80; *FA/h* son las falsas alarmas por hora monitorizada, contando cada evaluación de 30 s
(cota superior, sin agrupar alarmas).
%%
**Lectura de la matriz:**

1. **Resultado "de paper" (A→A):** LightGBM llega a AUROC ≈ 0,96, pero el *umbral de MAP actual* ya da ≈ 0,92. Casi
   todo el rendimiento es la MAP actual.
2. **En la zona gris (test B)** el umbral de MAP queda en 0,50 por construcción. El modelo entrenado como en la
   literatura (A→B) cae a ≈ 0,63, y con el umbral elegido en A **dispara la alarma en el 100 % de las muestras**
   (sensibilidad 1,00, VPP = prevalencia).
3. **Entrenar con casos difíciles (B→B)** da ≈ 0,655 [0,61–0,70]. Hay señal real pero modesta, y unas 10 falsas
   alarmas por hora de evaluación en zona gris.
4. **La TDA no aporta:** B+TDA ≈ 0,661 frente a 0,655, con IC casi idénticos. Es un resultado nulo.
%%
**Sobreajuste.** En la primera ejecución el LightGBM de B elegido solo por AUROC de validación tenía 0,889 en train
frente a 0,671 en val. Ahora se elige, entre las configuraciones a ≤ 0,005 de la mejor AUROC de validación, la de
menor diferencia train−val (ver `RESULTS.md`). El modelo A queda prácticamente sin diferencia. En B queda una de
~0,10 con la AUROC de validación en su máximo; la logística, que no puede sobreajustar mucho, tiene una diferencia
de ~0,03 y una val *menor*. La variación entre semillas es mínima (DE ≤ 0,004).
%%
**Calibración.** Los modelos de B están bien calibrados en B. El modelo A, aplicado a B, predice ~0,9–1,0 para
*todas* las muestras (Brier ≈ 0,76): ha aprendido que "zona gris = hipotensión". En A, además, infraestima en test
porque se entrenó con la prevalencia natural (~5 %) y se evalúa al 20 %.
%%
## 3. XAI global: ¿qué mira cada modelo?

**Figura central.** Es la proporción del |SHAP| medio que se lleva cada feature.

- **Modelo A:** la MAP actual se lleva el ~38 % (y la MAP mínima, la media y el % de tiempo < 70 añaden más nivel de
  MAP). Aplicado a la zona gris, el **~69 %** de su explicación es la MAP actual, una variable que ahí no discrimina.
  SHAP *explica por qué falla*.
- **Modelo B:** la MAP actual baja al ~0,5 %. Dominan la **pendiente de la PAD en los últimos 2 min**, la MAP mínima
  de la ventana, la pendiente de la PAS a 2 min y la presión de pulso media. El modelo pasa de leer el *nivel* a leer
  la *tendencia*.
%%
**Beeswarm y dependencia.** En el modelo A, la MAP actual tiene un bloque de valores SHAP de +6 a +8 log-odds para
MAP ≤ 75: es el atajo, un escalón casi determinista. En B, los valores bajos (azul) de la pendiente de PAD a 2 min,
es decir, una PAD que *cae*, empujan hacia la alarma. Una presión de pulso alta también empuja.
%%
**ALE (implementación propia) frente a PDP.** Las presiones están muy correlacionadas, así que el PDP evalúa el modelo
en combinaciones imposibles (por ejemplo, MAP_now = 90 con MAP_min = 60). ALE solo mueve cada muestra dentro de su
bin. Para la MAP actual en el modelo A, el PDP sobreestima el escalón respecto al ALE. Para las pendientes del modelo
B, las dos curvas casi coinciden.

En el modelo B, una **PAD que cae más rápido de ~−1 mmHg/min en 2 min** sube la probabilidad hasta ~+12 puntos
porcentuales respecto a una PAD estable. Si la ventana ya tocó MAP < 65 (un "casi evento" de < 60 s), el riesgo sube
~+3 pp. La TDA tiene efectos pequeños, de menos de 2 pp.
%%
**Permutation importance (validación)** coincide en lo esencial: en A domina la MAP actual (caída de AUROC ≈ 0,15 al
permutarla; el resto < 0,01). En B, la pendiente de PAD a 2 min, la MAP mínima y la presión de pulso.
%%
## 4. XAI local: tres casos del test B

Se toma el caso de score mediano dentro de cada grupo (los extremos tienden a ser artefactos):

- **Acierto anticipado (VP):** la contribución mayor es "MAP mínima = 49". Viene de un tramo con hueco de datos
  alrededor de −1 min, probablemente una extracción o un lavado de la vía. El acierto podría deberse a un
  **artefacto**, y solo la explicación local lo deja ver.
- **Falsa alarma (FP):** la PAD cae durante 2–5 min y después la MAP se recupera. Con estos datos no sabemos si el
  anestesista intervino. Una "falsa alarma" puede ser un riesgo real que se **trató a tiempo**.
- **No detectada (FN):** la caída empieza después de *t* y la ventana no tenía precursor. Ningún modelo basado solo
  en la ventana puede anticiparla.
%%
## 5. Uso accionable de las explicaciones

### 5.1 Mejora del modelo: detección de un atajo (antes y después)

SHAP sobre el modelo A revela que su rendimiento es la MAP actual, un atajo creado por el sesgo de selección de los
negativos. **Acción:** reentrenar con negativos de zona gris emparejados (B). **Antes y después en los casos difíciles
(test B):** AUROC 0,628 → 0,655, alarma universal (sens 1,00, VPP 0,20) → sens 0,85 con VPP 0,24, y Brier 0,76 → 0,15.
La mejora de discriminación es pequeña, pero la de calibración y la del comportamiento de la alarma son grandes.
%%
### 5.2 Mejora del modelo: eliminar features redundantes

Con el ranking SHAP **de validación** se reentrena B con las top-k features. Con **5 features** (pendiente de PAD a
2 min, MAP mínima, pendiente de PAS a 2 min, presión de pulso media y pendiente de PAD a 5 min) la AUROC es igual a
la del modelo con 34 features. Un modelo de 5 variables se le puede explicar al anestesista. Además, la TDA se
descarta: no mejora ni la AUROC (sección 2) ni el ROAR (sección 6).
%%
### 5.3 Recomendaciones para el anestesista (hipótesis que hay que validar)

1. **En la zona gris (65–75 mmHg), no mirar el nivel sino la tendencia de los últimos 2 min, sobre todo de la
   diastólica.** Una PAD que cae > 1 mmHg/min es el mayor marcador de riesgo de este modelo.
2. **Una presión de pulso amplia con una diastólica que cae** encaja con vasodilatación (caída de resistencias),
   el mecanismo típico de la hipotensión por anestésicos. Hipótesis clínica: se beneficiaría antes de un
   vasopresor que de fluidos. Es una conjetura que el modelo *no* puede confirmar, porque no conocemos las
   intervenciones.
3. **Un "casi evento"** (MAP < 65 durante menos de 60 s en los últimos 10 min) aumenta el riesgo inmediato.
4. **Las alarmas basadas en la MAP actual (incluido el HPI en la práctica) no aportan nada en la zona gris.** Con el
   mejor modelo hay unas 10 falsas alarmas por hora de evaluación en zona gris: no sirve como alarma autónoma, como
   mucho como indicador de tendencia.
%%
## 6. Evaluación y crítica de las explicaciones

**Aleatorización (Adebayo et al.):** con etiquetas permutadas y el modelo reentrenado desde cero, la suma de |SHAP|
cae ~9× en A y ~4× en B, la AUROC queda alrededor de 0,5 y el ranking deja de correlacionar con el real (ρ ≈ 0,2 y
0,06). Las explicaciones dependen de lo aprendido: **pasan la prueba**. Aun así, el modelo aleatorio sigue
teniendo |SHAP| > 0 porque ajusta ruido: un |SHAP| no nulo por sí solo no prueba nada.
%%
**Eliminación con reentrenamiento (ROAR).** En A, quitar la MAP actual cuesta solo 0,007 de AUROC, porque la MAP
mínima, la media y el % de tiempo < 70 la sustituyen. En B, quitar la top-1 (pendiente de PAD a 2 min) no cuesta
nada, porque la pendiente de la PAS y la de la MAP la reemplazan. Las top-10 juntas sí cuestan (0,654 → 0,617, frente
a ~0,657 quitando 10 al azar). **Lección: SHAP mide de qué depende *este* modelo, no qué información es
*imprescindible*.** Con features redundantes, la importancia se reparte de forma arbitraria entre ellas.
%%
**Estabilidad y acuerdo.**
- Entre semillas, el ranking global es muy estable (ρ 0,92–0,98, el top-5 casi idéntico). Las explicaciones
  **locales** lo son menos (ρ mediana ≈ 0,83 y percentil 10 ≈ 0,72): el detalle de un waterfall concreto depende de
  la semilla.
- SHAP frente a permutación: ρ ≈ 0,6–0,66, con un top-5 compartido al 60–80 %. Coinciden en las primeras features y
  difieren en la cola. Por ejemplo, la permutación pone una feature TDA (persistencia total H1 de la FC) en el top-5
  de B+TDA y SHAP no. Permutar crea combinaciones fuera de la distribución en variables correlacionadas.
%%
**Infraespecificación: la crítica más importante.** Las 30 configuraciones de LightGBM probadas en A son
indistinguibles en validación A (0,961–0,965), pero en validación B van de ~0,49 a ~0,64, sin correlación entre
rankings. Los árboles poco profundos (3 hojas, casi aditivos) conservan algo de señal en B; los profundos caen al
azar. Con un protocolo de validación sesgado, **la elección del modelo y sus explicaciones dependen de detalles
arbitrarios**. Una auditoría con SHAP del modelo elegido no habría detectado el problema sin un conjunto de evaluación
diseñado para ello (B).
%%
## 7. Limitaciones y riesgos de malinterpretación

- **Intervenciones no observadas:** el modelo no sabe si se administró un vasopresor o fluidos. Parte de las
  "falsas alarmas" pueden ser hipotensiones evitadas, y parte de las features (por ejemplo, una subida reciente de
  la MAP) pueden reflejar tratamientos y no fisiología.
- **SHAP ≠ causalidad:** "PAD que cae → riesgo" es una asociación del modelo, no un efecto de intervenir sobre la
  PAD. Un anestesista no debe leer el waterfall como "qué tratar".
- **Escala de las explicaciones:** SHAP está en log-odds y ALE en probabilidad. Un +0,2 en SHAP en B corresponde a
  unos pocos puntos porcentuales. Sin esa traducción, un clínico sobrestimará el efecto.
- **Artefactos:** el mejor ejemplo de acierto se apoya en un valor mínimo que probablemente es un artefacto. Las
  explicaciones locales deben acompañarse siempre de la señal cruda.
- **Generalización:** un solo hospital y solo cirugía no cardiaca; la definición de evento es fija (65 mmHg, 60 s) y
  la prevalencia se ha fijado artificialmente al 20 %.
- **TDA:** el resultado nulo vale para esta configuración (resolución de 2 s, d = 3, τ = 10 s, ventanas de 10 min). No
  descarta que la TDA sobre ondas de alta resolución aporte.
%%
## 8. Extensión: un modelo para todos los escenarios (N) y modelos más potentes

A y B son **diseños experimentales** para desenmascarar el atajo. Pero el modelo que se usaría en quirófano tiene que
funcionar con cualquier paciente. Por eso añadimos el **escenario N**: todas las muestras válidas, sin seleccionar
negativos, con la prevalencia natural (≈ 3 %) y el mismo split por paciente. A y B son subconjuntos de N, y al
reconstruirlos salen idénticos a los guardados.

También probamos modelos **más potentes**: una MLP sobre las features y dos redes sobre la **señal cruda** de 10 min
(CNN 1D y GRU), que aprenden sus propias features. Todos los modelos se entrenan en A, B y N y se evalúan en todos
los test, además de en dos franjas del test N: la zona gris natural (65–75, sin emparejar) y MAP > 75.
%%
**Lectura de la matriz.**
- **Las redes no ganan.** En la zona gris emparejada (test B), GRU, CNN y MLP quedan en 0,62–0,65 frente a 0,655 de
  LightGBM. Ninguna diferencia emparejada es significativa (GRU − LightGBM = −0,002 [−0,026; 0,020]). La GRU tenía
  0,70 en validación, pero en test queda igual: es el optimismo de elegir en validación.
- **El modelo general (N)** obtiene 0,85 en el test natural (umbral MAP: 0,80) y 0,71–0,72 en la zona gris natural,
  donde gana al especialista B (+0,049 [0,022; 0,076]). En la zona gris emparejada el especialista B gana un poco
  (−0,034 [−0,058; −0,008]).
- **Los especialistas se rompen fuera de su franja.** La CNN entrenada en B obtiene 0,27 en el test A: ranking
  invertido, porque nunca vio MAP > 75.
- **En uso real**, el modelo N da ~19 falsas alarmas por hora con sensibilidad 0,8, y solo ~1 de cada 9 avisos es
  verdadero. Un AUROC global de 0,85 esconde un rendimiento mucho peor justo donde importa.
%%
**¿Qué mira el modelo general?** Con MAP > 75, la MAP actual pesa un 16 %, y en la zona gris un 29 %. El modelo
combina nivel y tendencia, y en la zona gris se apoya *más* en el nivel. Con prevalencia natural es legítimo: dentro
de 65–75, cuanto más cerca de 65, más riesgo (el umbral MAP da 0,656 ahí). Pero es justo lo que el escenario B
neutraliza.
%%
**Integrated Gradients de la CNN (implementación propia en `src/deep.py`).** IG reparte la diferencia
f(x) − f(base) entre cada señal y cada instante de la ventana. La base es la media de train. Comprobamos la
completitud: el error es ~0,02 en logit frente a diferencias de 1–3.
- La CNN-N concentra la atribución en el último minuto y en la MAP: lee sobre todo el nivel reciente.
- La CNN-B reparte más por la ventana. El pico en el borde inicial (−10 min) es casi seguro un artefacto del
  padding de las convoluciones.

**Sanity check de aleatorización.** El mapa de IG de la red entrenada se parece bastante al de la misma red con
pesos aleatorios en la zona gris de la CNN-N (ρ = 0,60). Parte de la estructura del mapa la imponen la arquitectura y
la entrada, no lo aprendido. Las explicaciones de redes sobre señal cruda necesitan este control.

**Atribución por señal (fig. 34).** La CNN-B y LightGBM-B rinden igual, pero no "miran" lo mismo: la CNN reparte
hacia FC y SpO₂, y LightGBM se concentra en la PAD. Es otra muestra de que modelos igual de buenos pueden dar
explicaciones distintas (infraespecificación).
