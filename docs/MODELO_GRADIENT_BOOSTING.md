# Modelo actual de pronóstico eólico: Gradient Boosting

> **Cierre del 2-dic-2026:** se ha ejecutado el protocolo causal completo.
> Gradient Boosting no se impone: el notebook 7 elige algoritmo y entradas con
> desarrollo. En viento se seleccionó GB `sin_meteorologia` y se exportó
> `models/t15_wind.pkl`; el GB completo queda como benchmark. La evaluación
> reutiliza fechas conocidas y se etiqueta como reevaluación histórica.

Revisión documental: **2 de diciembre de 2026**. Describe la implementación y la
ejecución `causal_v2_20261202T142549Z`. El benchmark previo se conservó antes de
regenerar datos e informes.
El detalle numérico completo está en [RESULTADOS_T9_T10.md](RESULTADOS_T9_T10.md);
el recorrido de datos, en [METODOLOGIA.md](METODOLOGIA.md).

## 1. Qué predice y qué no

El modelo aprende **viento estimado en el parque Vader Piet a t+15, en km/h**.
Después se aplica la curva V90 para obtener generación estimada en kW. No se
predicen directamente mediciones eléctricas ni se valida producción real.

| Decisión | Implementación |
|---|---|
| Lecturas | Tres estaciones cercanas; frecuencia de cinco minutos |
| Viento del parque | Media por inversa de distancia, sin extrapolación de altura |
| Curva de potencia | Tabla digitalizada de 23 puntos e interpolación lineal |
| Parque | Diez V90 de 3 MW: 30 MW nominales; máximo modelado de 27 MW tras pérdidas del 10 % |
| Parada | Potencia cero por debajo de 4 m/s y desde 25 m/s |
| Modelo | `HistGradientBoostingRegressor`, envuelto en `DeltaRegressor` |
| Entrega | `models/t15_wind.pkl` seleccionado; `gb_t15_wind.pkl` benchmark |

Elegir el viento como respuesta mantiene la conversión física del proyecto en
una única función compartida, `wind_kmh_to_power_kw()`. Es una decisión de diseño:
no se ha hecho aquí un experimento que demuestre que entrenar directamente sobre
potencia sea siempre peor.

## 2. Qué comparaciones se han hecho

Se evaluaron en las mismas ventanas temporales cuatro referencias —persistencia,
ayer a la hora del objetivo, media de entrenamiento y media por hora—, Ridge
ajustado y Gradient Boosting ajustado.

Random Forest, ARIMA/SARIMA, redes, XGBoost y LightGBM **no forman parte de los
experimentos guardados**. No se atribuyen a esas alternativas cifras, costes o
inferioridad que no se hayan medido.

Gradient Boosting resulta adecuado para probar interacciones no lineales entre
historia, calendario y estaciones; admite ausencias sin imputación y no necesita
escalado. Estas propiedades justifican incluirlo, pero no garantizan la victoria.
Las ventajas observadas se limitan a los datos y cortes documentados.

## 3. Aprender la corrección respecto al presente

Ridge y Gradient Boosting comparten `DeltaRegressor`:

```text
respuesta de ajuste = señal(t+15) − señal(t)
predicción final    = señal(t) + corrección aprendida
persistencia        = señal(t) + 0
```

La persistencia es fuerte a quince minutos. Aprender una corrección evita dedicar
toda la capacidad a reproducir el nivel actual y permite que la predicción final
salga del rango de niveles de entrenamiento a través del ancla `now`. No demuestra
que el modelo pueda extrapolar correctamente cualquier cambio futuro.

El catálogo eólico completo contiene 34 entradas: historia, diferencias, ventanas,
meteorología ponderada, calendario objetivo y viento de estaciones. El modelo
seleccionado conserva **26**: elimina el grupo meteorología, pero mantiene viento
de estaciones, historia eólica y calendario. El calendario futuro es conocido;
la meteorología futura no se utiliza.

## 4. Controles temporales y sus límites

`features/t15.py` construye la rejilla regular y un objetivo exactamente a t+15.
Las etiquetas no son entradas y los huecos no se comprimen en retardos ficticios.
Se reserva el último 20 % de ejemplos elegibles y se purgan las etiquetas que
alcanzan la prueba. En desarrollo: cinco folds expansivos con `gap=3` filas.
Con huecos, el intervalo natural puede ser mayor; el gap no mide minutos.

Ridge imputa, estandariza y hace one-hot de `day_of_week` dentro de cada ajuste.
Gradient Boosting recibe sus códigos numéricos y realiza cortes por umbral:
no supone un efecto lineal del código, pero la codificación sí limita sus posibles
agrupaciones. Su `early_stopping` se desactiva para evitar validación aleatoria.

Estas reglas se comprueban parcialmente en `tests/test_t15.py`,
`tests/test_exact_time_features.py` y `tests/test_t15_seleccion.py`.
No significan ausencia total de fuga o de problemas de representatividad:

- El paso 0 actual arrastra solo una medida original válida anterior, a cinco minutos;
  no encadena imputaciones y trata circularmente los saltos de dirección.
- El consumo `causal_v2` ya no normaliza meses ni máximos realizados. Sus CSV ya
  se regeneraron; se comprueba procedencia por manifiesto y SHA-256.
- El origen de la discontinuidad horaria del viento sigue sin aclararse.

## 5. Ajuste y resultados disponibles

La búsqueda usa 72 configuraciones, comparadas por MAE en kW aunque el objetivo
del viento sea km/h. Configuración guardada:

```text
learning_rate=0.03, max_iter=200, max_leaf_nodes=31,
min_samples_leaf=50, loss="squared_error"
```

También se ajusta Ridge con diez valores de `alpha`; en viento se eligió `10000`.
La comparación CV reutiliza las ventanas de selección para ambos modelos y puede
ser optimista. La dispersión entre folds no es un intervalo de confianza.

| Modelo | MAE CV, media ± desviación (kW) | MAE prueba (kW) | RMSE prueba (kW) | R² prueba |
|---|---:|---:|---:|---:|
| Persistencia | 102,1 ± 4,1 | 106,4 | 181,6 | 0,986 |
| Ridge ajustado | 74,3 ± 2,9 | 75,2 | 146,1 | 0,991 |
| Gradient Boosting completo | 65,6 ± 3,6 | 64,8 | 101,7 | 0,996 |
| **Seleccionado: GB sin meteorología** | **65,4 ± 3,8** | **63,8** | **97,9** | **0,996** |

Fuente: `reports/t15/wind_cv_comparacion.csv`, `wind_seleccion.csv` y `wind_test_metricas.csv`.
La prueba tiene 21.129 ejemplos emitidos entre el 6 de julio y el 17 de septiembre
de 2026. La mejora de MAE del seleccionado frente a persistencia es aproximadamente del **40,06 %**;
no representa porcentaje de aciertos.

En las alertas de prueba, el seleccionado registra **139 falsas alarmas críticas
y 111 críticas no avisadas**; el GB completo, **136 y 114**; Ridge, **243 y 131**.
El seleccionado no domina todas las métricas. Son resultados de clasificación
derivada sobre viento estimado, no una certificación de seguridad.

Los MAE horarios de Ridge y persistencia a las 18:00 son **212,3 y 225,6 kW**.
La [auditoría del benchmark histórico](../src/energy_dispatch/evaluation/wind_diagnostics.py) encontró una transición
ya presente en el JSON original. Gradient Boosting puede anticipar parte del patrón;
su ventaja no debe presentarse como prueba equivalente sobre meteorología real.

La ablación mide grupos con parámetros fijos; sus candidatos sin ruido participan
en la elección final. Dentro del 1 % del menor MAE CV se prefiere sencillez y menos
entradas; después MAE y dispersión. Incluso `sin_historia_senal` mantiene `now` como
ancla y lo incluye en el esquema exportado. No es un contraste de significación.

El mínimo CV eólico fue `sin_estaciones`, 65,31 kW y 28 entradas. El elegido
`sin_meteorologia` obtuvo 65,38 kW y 26 entradas: queda dentro de la tolerancia y
es más pequeño. La selección se reprodujo desde los informes de desarrollo;
no se sustituyó el ganador al ver la prueba.

## 6. Uso y trabajo pendiente

`energy_dispatch.predict.predict()` carga el paquete de confianza y reconstruye
las entradas sin exigir una etiqueta futura. Requiere las estaciones seleccionadas,
meteorología actual y al menos 24 h de extensión temporal. Ese control no asegura
por sí solo ausencia de huecos.

No hay aún integración completa con Streamlit o despacho. Los diagnósticos de
5, 30 y 60 minutos reutilizan la configuración de t+15: no se exportan como modelos
operativos dedicados ni permiten elegir horizonte con una prueba independiente.

Antes de una validación de campo: aclarar la fuente, contrastar producción medida,
comprobar latencias y evaluar nuevas ventanas no usadas para corregir datos.
NWP, pérdidas cuantílicas, márgenes de alerta y otros horizontes son hipótesis
para futuros experimentos. Ningún cuantil garantiza eliminar críticas no avisadas,
y el *cut-out* exige contemplar también el extremo superior del viento.
