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
