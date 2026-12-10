# Resultados del entrenamiento y la evaluación (T9/T10)

Resultados de `notebooks/7_train_t15.ipynb` (ejecución del 10 de diciembre de 2026). Todas las
cifras proceden de `reports/t15/`; la metodología está en [METODOLOGIA.md](METODOLOGIA.md).
Las señales son estimadas o simuladas y la prueba reutiliza fechas ya consultadas, así que
los resultados son una reevaluación histórica, no una validación con mediciones eléctricas.

## 1. Datos y partición

| Concepto | Valor |
|---|---|
| Ejemplos por problema (desarrollo / prueba) | 84 512 / 21 129 |
| Prueba | 6 jul 2026 13:00 UTC – 17 sep 2026 21:40 UTC |
| Validación en desarrollo | `TimeSeriesSplit(n_splits=5, gap=3)` |
| Catálogo de entradas (viento / demanda) | 35 / 30 |

## 2. Selección (solo con el desarrollo)

| Problema | Modelo seleccionado | Entradas | MAE de validación | Hiperparámetros |
|---|---|---:|---:|---|
| Viento | Gradient Boosting sin meteorología | 27 | 65,37 kW | `learning_rate=0.03`, `max_iter=200`, `max_leaf_nodes=31`, `min_samples_leaf=50` |
| Demanda | Gradient Boosting sin historia de la señal | 14 | 465,67 kW | Igual, con `min_samples_leaf=500` |

Ridge usa `alpha=1000` en viento y `alpha=0.0001` en demanda. Fuentes: `<problema>_seleccion.csv`,
`<problema>_resumen.json`, `<problema>_ablacion_variables.csv`.

## 3. Métricas en la prueba

| Modelo | MAE gen. (kW) | RMSE gen. | R² gen. | MAE dem. (kW) | RMSE dem. | R² dem. |
|---|---:|---:|---:|---:|---:|---:|
| Persistencia | 106,4 | 181,6 | 0,9861 | 1 083,6 | 1 338,3 | 0,9911 |
| Naive estacional | 600,0 | 1 095,7 | 0,4939 | 4 007,8 | 5 161,0 | 0,8672 |
| Media por hora | 424,0 | 792,8 | 0,7350 | 13 143,5 | 13 963,7 | 0,0277 |
| Ridge | 75,0 | 144,9 | 0,9911 | 610,9 | 774,7 | 0,9970 |
| Gradient Boosting completo | 64,8 | 101,6 | 0,9957 | 525,7 | 663,0 | 0,9978 |
| **Seleccionado** | **63,8** | **98,1** | **0,9959** | **524,1** | **661,7** | **0,9978** |

El seleccionado reduce el MAE de la persistencia un 40,1 % en generación y un 51,6 % en demanda.
Fuente: `<problema>_test_metricas.csv`.

## 4. Alertas

**Eólicas** (prueba; 6 152 instantes críticos y 10 141 a menos de 2 km/h de los límites):

| Modelo | Acierto | Recall crítico | Falsas alarmas | Críticas no avisadas | MAE cerca del umbral |
|---|---:|---:|---:|---:|---:|
| Seleccionado | 98,82 % | 98,20 % | 136 | 111 | 55,8 kW |
| Persistencia | 97,58 % | 95,97 % | 245 | 248 | 104,5 kW |

**Pico de demanda** (consumo previsto > 126 750 kW; 9 241 instantes en la prueba):

| Modelo | Acierto | Recall | Falsas alarmas | Picos no avisados |
|---|---:|---:|---:|---:|
| Seleccionado | 98,68 % | 98,36 % | 126 | 152 |
| Persistencia | 97,43 % | 97,07 % | 271 | 271 |

En el 10 % de mayor consumo y con temperatura ≥ 30,3 °C, el MAE del seleccionado es 610,6 y
539,7 kW (persistencia: 1 247,9 y 1 445,4 kW). Fuente: `<problema>_test_umbrales.csv`.

## 5. Umbrales y frecuencia de activación

| Criterio | Umbral | % activo en desarrollo | % activo en prueba |
|---|---|---:|---:|
| Eólico crítico (15 % de 30 MW) | < 4 500 kW | 40,2 | 41,9 |
| Eólico moderado (40 % de 30 MW) | < 12 000 kW | 99,9 | 99,5 |
| Percentil 15 eólico | < 3 549 kW | 15,0 | 17,6 |
| Potencia mínima del enunciado | < 500 kW | 0,0 | 0,0 |
| Demanda, ejemplo del enunciado | > 35 000 kW | 100,0 | 100,0 |
| Pico de demanda (percentil 85) | > 126 750 kW | 15,0 | 43,7 |
| Demanda mínima (percentil 15) | < 92 736 kW | 15,0 | 0,0 |

Fuente: `umbrales_rf03.csv` y `umbrales_rf03.json`.

## 6. Horizontes de predicción (MAE en kW)

| Horizonte | Gen. persistencia | Gen. GB | Dem. persistencia | Dem. GB |
|---|---:|---:|---:|---:|
| 5 min | 46,8 | 38,3 | 436,7 | 301,2 |
| 10 min | 77,0 | 52,5 | 764,4 | 428,9 |
| 15 min | 106,4 | 64,8 | 1 083,6 | 525,7 |
| 20 min | 135,5 | 74,8 | 1 400,4 | 607,9 |
| 30 min | 193,8 | 92,9 | 2 028,0 | 748,6 |
| 60 min | 365,0 | 137,0 | 3 873,0 | 1 078,7 |

Se reutilizan los hiperparámetros de t+15; el modelo principal sigue siendo el de 15 minutos.
Fuente: `<problema>_test_horizontes.csv`.

## 7. Inferencia de ejemplo

Con las 48 h de lecturas que terminan el 17/09/2026 a las 21:55 UTC, `predict.py` prevé para las
22:10 UTC 4 059,2 kW de generación (22,25 km/h, alerta `MODERATE`, `[OK] Operación Estable`) y
142 177,4 kW de consumo (alerta `ALTA_DEMANDA`, `[ALERTA] Despacho Térmico/Solar requerido en 15m`).
