# T9/T10: cierre del experimento causal a t+15

**Ejecución:** `causal_v2_20261202T142549Z`, 2 de diciembre de 2026,
14:25–14:45 UTC. Se regeneraron los datos, se ejecutaron los ocho notebooks y
se verificaron exportación, recarga e inferencia. Las cifras siguientes proceden
de los CSV/JSON nuevos de `reports/t15/`, no del benchmark del 30 de noviembre.

> **Alcance:** prototipo experimental con **reevaluación histórica**.
> Las fechas ya se habían consultado al diseñar correcciones. Este cierre no es
> una validación independiente ni una demostración sobre producción/demanda medidas.
> Los paquetes lo identifican como `historical_reassessment_not_independent`.

## 1. Evidencias y conservación del benchmark

- Registro de ejecución y validación:
  [`reports/closure/causal_v2_20261202T142549Z/manifest.json`](../reports/closure/causal_v2_20261202T142549Z/manifest.json).
- Benchmark anterior completo, local y no versionado:
  `data/interim/experiment_closure/causal_v2_20261202T142549Z/baseline/`.
  Conserva datos procesados, informes, figuras, modelos, notebooks, documentación
  y una copia del código del commit `7fdbf1f`.
- Los CSV de los pasos 0–5 y el manifiesto de consumo producidos por el pipeline y
  por los notebooks individuales tienen **los mismos SHA-256**.
- Los datos originales y el Excel no se modificaron; sus huellas están registradas.
- **73 tests pasan** antes y después del entrenamiento.
- EDA: **12 figuras incrustadas**. Notebook 7: **20 imágenes incrustadas**.
  La captura del EDA se repitió con backend inline, sin cambiar cálculos ni modelos;
  su comprobación adicional está en
  [`eda_inline/validation.json`](../reports/closure/causal_v2_20261202T142549Z/eda_inline/validation.json).

La auditoría `wind_spike_*` sigue siendo la del benchmark anterior: **no se recalculó
ni se usa para seleccionar el modelo nuevo**. Su evidencia numérica no debe
atribuirse automáticamente a los paquetes recién exportados.

## 2. Datos y protocolo fijado

### Preparación causal

La limpieza comparte `data/cleaning.py`: una ausencia puede usar solo la medida
original válida anterior, exactamente cinco minutos antes y de la misma estación.
No se encadenan imputaciones ni se usa el vecino futuro. En esta ejecución hubo
cero imputaciones, 82.944 duplicados exactos retirados y 1.268.064 filas limpias.

El consumo usa **`causal_v2`**, semilla 42, sin normalización de meses realizados
ni calibración del máximo sobre la serie. Es simulación, no demanda medida.
En la salida del generador: media aproximada de 112,3 MW, mínimo 73,3 MW y máximo
156,6 MW; pico/media 1,394 es un resultado, no un cociente impuesto.

El manifiesto `aruba_readings_with_consumption.metadata.json` identifica el método
y la huella del CSV:

```text
a3fb63c7de603a8f8f3c55bb735be2b90a9997fbd9780911e7f6946a2ea5ddee
```

### Tabla supervisada y particiones

| Magnitud | Ambos problemas |
|---|---:|
| Filas del paso 5, tres estaciones | 316.968 |
| Instantes observados | 105.656 |
| Posiciones de rejilla, incluidos huecos | 109.988 |
| Ejemplos elegibles con señal actual y objetivo | 105.644 |
| Desarrollo después de purga | 84.512 |
| Prueba | 21.129 |
| Ejemplos purgados en el borde | 3 |

Fechas **de emisión**, en UTC:

- Desarrollo: `2025-09-01 00:20` a `2026-07-06 12:40`.
- Prueba: `2026-07-06 13:00` a `2026-09-17 21:40`.
- La respuesta es exactamente quince minutos posterior.

Dentro de desarrollo se fijaron cinco folds expansivos, `gap=3` **filas**, diez
valores de `alpha` de Ridge y 72 configuraciones de Gradient Boosting por problema.
El gap puede cubrir más tiempo si faltan ejemplos; no representa tres minutos.
Imputación/escalado/one-hot de Ridge se ajustan dentro de cada entrenamiento.
No se hizo validación anidada: los errores CV de selección pueden ser optimistas.

## 3. Selección cerrada antes de prueba

La regla de `models/selection.py` admite candidatos a como máximo el **1 % del
menor MAE CV** y prefiere sencillez de algoritmo, menos entradas, menor MAE y
menor dispersión, en ese orden. No recibe la prueba. El ruido añadido se analiza,
pero no es una configuración seleccionable.

| Problema | Configuración seleccionada | Entradas de inferencia | MAE CV ± desviación, kW |
|---|---|---:|---:|
| Viento | GB `sin_meteorologia` | 26 | 65,38 ± 3,85 |
| Demanda | GB `sin_historia_senal` | 14 | 465,67 ± 38,70 |

- En viento, el mínimo CV fue `sin_estaciones`: 65,31 kW, con 28 entradas.
  `sin_meteorologia` queda dentro del 1 % y usa 26, por lo que la regla la prefiere.
  Retirar ese grupo **no elimina el viento de las estaciones ni la historia eólica**.
- En demanda, el mínimo fue `sin_meteorologia`: 463,45 kW y 21 entradas.
  `sin_historia_senal` obtiene 465,67 kW, dentro de la tolerancia, y necesita 14
  entradas: 13 para el estimador y `now` como ancla de `DeltaRegressor`.
  **No es un modelo que ignore el consumo actual.**

La tolerancia es práctica, no un contraste de significación. Los hiperparámetros
de cada subconjunto no se vuelven a optimizar; la elección se limita al catálogo
ensayado. Decisiones y candidatos completos: `<problema>_seleccion.csv` y
`<problema>_resumen.json`.

### Hiperparámetros elegidos

| Parámetro | Viento | Demanda |
|---|---:|---:|
| `learning_rate` | 0,03 | 0,03 |
| `max_iter` | 200 | 200 |
| `max_leaf_nodes` | 31 | 31 |
| `min_samples_leaf` | 50 | 500 |
| `loss` | `squared_error` | `squared_error` |
| `alpha` de Ridge | 10.000 | 0,0001 |

### Comparación CV, media ± desviación en kW

| Modelo | Viento → generación | Consumo causal simulado |
|---|---:|---:|
| Seleccionado | 65,38 ± 3,85 | 465,67 ± 38,70 |
| GB completo | 65,55 ± 3,59 | 465,51 ± 40,44 |
| Ridge ajustado | 74,32 ± 2,92 | 565,86 ± 36,18 |
| Persistencia | 102,15 ± 4,14 | 951,21 ± 84,51 |
| Naive estacional | 575,82 ± 48,77 | 3.938,52 ± 237,84 |
| Media por hora | 416,62 ± 39,36 | 10.464,37 ± 4.050,67 |
| Media de entrenamiento | 1.187,45 ± 33,15 | 13.751,07 ± 2.475,95 |

La fila seleccionada corresponde a su candidato de ablación; las demás al informe
`cv_comparacion`. Las desviaciones entre folds **no son intervalos de confianza**.

## 4. Redundancia y ablación

Se calculan únicamente en desarrollo, excluyendo `day_of_week` de Pearson/VIF.

| Diagnóstico numérico del catálogo completo | Viento | Demanda |
|---|---:|---:|
| Entradas numéricas | 33 | 28 |
| Pares con \|r\| ≥ 0,95 | 32 | 35 |
| VIF ≤5 | 7 | 7 |
| VIF entre 5 y 10 | 1 | 3 |
| VIF >10, finito | 14 | 13 |
| VIF infinito | 11 | 5 |

Hay dependencias deliberadas: `diff = now − lag` y, en viento, `now` como media
ponderada de las estaciones. El VIF no decide la selección ni demuestra que
una variable ayude a los árboles.

Cambios de MAE CV respecto al GB completo, en kW; positivo significa más error:

| Variante | Viento | Demanda |
|---|---:|---:|
| Sin calendario | +5,98 | +53,52 |
| Solo historia | +5,14 | +75,46 |
| Sin historia | +2,10 | +0,16 |
| Sin meteorología | −0,17 | −2,06 |
| Sin estaciones | −0,25 | — |
| Sin viento del parque | — | +1,04 |
| Todas + ruido | −0,02 | +0,11 |

El calendario produce el mayor deterioro al retirar un único grupo, compatible
tanto con la fórmula de consumo como con el patrón horario de la fuente eólica.
Los pequeños cambios de otros grupos no demuestran inutilidad general. La
variante con ruido tampoco demuestra inmunidad al sobreajuste.

## 5. Evaluación del tramo histórico de prueba

### Métricas globales

| Modelo | Viento MAE kW | RMSE kW | R² | Demanda MAE kW | RMSE kW | R² |
|---|---:|---:|---:|---:|---:|---:|
| **Seleccionado** | **63,78** | **97,88** | **0,9960** | **524,07** | **661,66** | **0,9978** |
| GB completo | 64,82 | 101,67 | 0,9956 | 525,78 | 663,03 | 0,9978 |
| Ridge ajustado | 75,21 | 146,06 | 0,9910 | 610,88 | 774,68 | 0,9970 |
| Persistencia | 106,40 | 181,61 | 0,9861 | 1.083,61 | 1.338,33 | 0,9911 |
| Naive estacional | 600,04 | 1.095,68 | 0,4939 | 4.007,78 | 5.161,02 | 0,8672 |
| Media por hora | 423,96 | 792,81 | 0,7350 | 13.143,51 | 13.963,72 | 0,0277 |
| Media de entrenamiento | 1.244,10 | 1.543,48 | −0,0044 | 16.088,34 | 19.349,54 | −0,8671 |

Los seleccionados mejoran el MAE de persistencia aproximadamente un **40,06 %**
en generación y un **51,64 %** en demanda. No son porcentajes de aciertos.
Su sesgo es −0,49 kW y +0,58 kW, respectivamente. El seleccionado eólico tiene
MAE de **0,1052 km/h**; el de demanda, MAPE de **0,4266 %**. No se usa MAPE en
generación porque puede valer cero.

### Alertas y segmentos

Las alertas se derivan del viento estimado del parque; no son eventos de seguridad
medidos. Los umbrales de velocidad invierten el 15/40 % nominales antes de pérdidas.
Tras pérdidas corresponden aproximadamente a 4.050/10.800 kW netos; el máximo
modelado es 27.000 kW frente a 30.000 nominales. Se incluye el *cut-out* ≥90 km/h.

| Modelo eólico | Acierto de alerta | Recall crítico | Falsas críticas | Críticas no avisadas | MAE cerca de déficit, kW |
|---|---:|---:|---:|---:|---:|
| Seleccionado | 98,80 % | 98,20 % | 139 | 111 | 55,83 |
| GB completo | 98,79 % | 98,15 % | 136 | 114 | 56,56 |
| Ridge | 98,18 % | 97,87 % | 243 | 131 | 73,27 |
| Persistencia | 97,58 % | 95,97 % | 245 | 248 | 104,55 |

Hay 6.152 etiquetas críticas y 10.141 ejemplos a ±2 km/h de los límites de
déficit; esa ventana de proximidad no incluye el *cut-out*. El seleccionado
reduce omisiones respecto al GB completo, pero tiene tres falsas alarmas más:
**no domina todas las métricas**.

| Modelo de demanda | MAE del 10 % de mayor consumo, kW | MAE con temperatura ≥30,3 °C en t, kW |
|---|---:|---:|
| Seleccionado | 610,59 | 539,67 |
| GB completo | 615,47 | 536,96 |
| Ridge | 778,50 | 641,86 |
| Persistencia | 1.247,86 | 1.445,43 |

Soportes: 2.113 ejemplos en pico y 8.014 con calor. El seleccionado tampoco tiene
el menor error en todos los segmentos: la decisión ya estaba cerrada en desarrollo.

### Horas locales y figuras

El seleccionado eólico tiene su mayor MAE horario a las 3 h (**82,61 kW**) y el
menor a las 12 h (**47,13 kW**). A las 18 h obtiene **71,72 kW**, frente a 225,63
de persistencia y 212,29 de Ridge. La discontinuidad de origen sigue limitando
la interpretación meteorológica de esa franja.

El seleccionado de demanda tiene su mayor MAE a las 20 h (**628,65 kW**) y el
menor a las 2 h (**421,74 kW**).

Los informes horarios incluyen `seleccionado`. Las figuras tituladas
**Gradient Boosting/GB** muestran el benchmark completo, no necesariamente el
subconjunto seleccionado: deben leerse con esa etiqueta, sin atribuirles las
métricas del paquete final.

### Otros horizontes: diagnóstico de los benchmarks completos

MAE en kW; no se vuelve a seleccionar ni se exporta un modelo final por horizonte:

| Horizonte | Viento GB | Ridge | Persistencia | Demanda GB | Ridge | Persistencia |
|---|---:|---:|---:|---:|---:|---:|
| 5 min | 38,24 | 40,05 | 46,85 | 301,19 | 319,68 | 436,71 |
| 15 min | 64,82 | 75,21 | 106,40 | 525,78 | 610,88 | 1.083,61 |
| 30 min | 92,81 | 117,31 | 193,78 | 748,14 | 976,94 | 2.027,98 |
| 1 h | 135,96 | 185,62 | 364,96 | 1.077,55 | 1.648,95 | 3.873,03 |

Se reutilizan los hiperparámetros de t+15. Objetivos, ejemplos y cortes se
reconstruyen por horizonte; no es una comparación independiente para elegirlo.

## 6. Qué cambia respecto al benchmark anterior

| Referencia | Viento, MAE prueba kW | Demanda, MAE prueba kW |
|---|---:|---:|
| GB completo del 30-nov | 64,82 | 575,72 |
| GB completo del 2-dic | 64,82 | 525,78 |
| Seleccionado del 2-dic | 63,78 | 524,07 |
| Persistencia del 30-nov | 106,40 | 1.182,64 |
| Persistencia del 2-dic | 106,40 | 1.083,61 |

La generación no cambió numéricamente en los benchmarks: no hubo imputaciones
y se conserva la misma curva. En demanda cambió **la señal objetivo simulada**;
el menor error no puede atribuirse como mejora del algoritmo sobre exactamente
el mismo problema. Las comparaciones válidas entre modelos son las realizadas
con la misma versión de señal dentro de cada ejecución.

## 7. Exportación, inferencia y entrega

- Seleccionados: `models/t15_wind.pkl` y `models/t15_demand.pkl`.
- Benchmarks completos **de esta ejecución**: `models/gb_t15_wind.pkl` y
  `models/gb_t15_demand.pkl`. Los del 30-nov están en la copia anterior.
- Exportaciones seleccionadas: 14:37:22 UTC y 14:45:06 UTC, respectivamente.
- Versiones: Python 3.14.8, scikit-learn 1.9.1, pandas 3.1.1, NumPy 2.5.4,
  joblib 1.6.0; entorno completo en `requirements-freeze.txt` del registro.
- Cada paquete conserva entradas, estaciones, periodos, selección, versiones y
  procedencia del consumo cuando corresponde. Solo cargar archivos de confianza.

Se comprobó igualdad tras recarga sobre toda la prueba, reproducción de la
selección desde los informes de desarrollo y equivalencia exacta entre API y CLI
con las lecturas completas. La emisión final es `2026-09-17 21:55 UTC` y el objetivo
`22:10 UTC`: 4.074,56 kW de generación, 22,2835 km/h y alerta `MODERATE`; demanda
142.177,38 kW. Son ejemplos de inferencia, no errores medidos de una respuesta futura.

La entrega comprimida se guarda localmente en
`models/delivery/causal_v2_20261202T142549Z.tar.gz`, con modelos, código de
inferencia, dependencias fijadas, informes y ejemplo de 48 h. Su comprobación de
extracción, huellas e inferencia aislada se registra en
`reports/closure/causal_v2_20261202T142549Z/delivery_validation.json`.
Los binarios y la copia de datos están ignorados por Git: deben entregarse aparte.

## 8. Criterio de cierre y límites

El prototipo queda ejecutado y comprobado de extremo a extremo. **No queda
certificado para producción**: faltan un periodo nuevo no consultado, mediciones
eléctricas, procedencia meteorológica aclarada y validación de latencias/operación.
Streamlit y despacho siguen sin integración completa.

La demanda causal no deja de ser simulada; la fuente eólica conserva su
discontinuidad de las 18:00; solo hay un ciclo anual y unas diez semanas de prueba;
la selección reutiliza folds y puede ser optimista. No se cambiaron parámetros,
umbrales o datos tras ver estos resultados para mejorar la prueba.

Reproducción desde la raíz, con el entorno compatible y las entradas originales:

```bash
# Conserva antes los experimentos: estos comandos sobrescriben derivados.
python scripts/run_data_pipeline.py --data-only
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/6_eda_notebook.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/7_train_t15.ipynb
python -m pytest -q
```

Configuración fijada: ambos problemas, cinco folds, prueba 0,2, tolerancia 0,01,
`RUN_WIND_AUDIT=False`. La ejecución registrada limitó OMP/OpenBLAS/MKL/NumExpr
a dos hilos; los tiempos son locales, no garantías de latencia operativa.
