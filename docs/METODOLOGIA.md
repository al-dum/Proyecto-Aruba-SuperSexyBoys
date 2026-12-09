# Metodología y estado actual del proyecto

**Cierre experimental, 2 de diciembre de 2026.** Ejecución identificada como
`causal_v2_20261202T142549Z`: datos regenerados, ocho notebooks ejecutados,
modelos seleccionados en desarrollo, exportación/recarga e inferencia API/CLI
verificadas. No es un sistema desplegado ni una validación independiente.

Se conservó previamente el benchmark completo del 30-nov en
`data/interim/experiment_closure/causal_v2_20261202T142549Z/baseline/`.
Los CSV de los pasos 0–5 y el manifiesto de consumo coinciden por SHA-256 entre
pipeline y notebooks. **73 tests pasan** antes y después; EDA con 12 figuras.
Registro: `reports/closure/causal_v2_20261202T142549Z/manifest.json`.
Los datos originales no se modificaron.

El protocolo ejecutado usa limpieza causal compartida, consumo `causal_v2` sin
normalización retrospectiva y selección conjunta de algoritmo/entradas en
desarrollo. Los notebooks 6–7 rechazan consumo sin manifiesto causal válido.
Las cifras nuevas están en [RESULTADOS_T9_T10.md](RESULTADOS_T9_T10.md);
las del diagnóstico `wind_spike_*` siguen siendo históricas.

## 1. Alcance y estado de implementación

El objetivo implementado es anticipar dos señales **a quince minutos**, con lecturas
cada cinco minutos y un modelo independiente por problema:

| Problema | Respuesta aprendida | Salida evaluada |
|---|---|---|
| `wind` | Viento estimado en el parque Vader Piet, km/h | Generación estimada con la curva V90, kW |
| `demand` | Consumo modelado de Aruba, kW | Ese mismo consumo, kW |

No disponemos de producción medida del parque ni demanda medida a cinco minutos.
La meteorología procede del JSON local; su captura o generación original no está
implementada en este repositorio y sigue pendiente de aclaración.

| Componente | Estado comprobado |
|---|---|
| Preparación de datos 0–5 | Implementada en notebooks y en `scripts/run_data_pipeline.py` |
| EDA | Implementado en `notebooks/6_eda_notebook.ipynb`; no exporta datasets ni modelos |
| Entrenamiento, evaluación y exportación | Implementados en `notebooks/7_train_t15.ipynb` |
| Inferencia desde Python/CLI | Implementada en `src/energy_dispatch/predict.py` |
| Auditoría eólica de las 18:00 | Implementada; usa el modelo guardado sin reajustarlo |
| `main.py` | Carga configuración; todavía contiene un TODO para el flujo completo |
| Interfaz Streamlit | Pantalla inicial y páginas de predicción/despacho con TODO; sin integración |
| Despacho | Función básica por orden de mérito, marcada como placeholder; no está conectada al flujo t+15 |

Por tanto, el alcance terminado es un **experimento reproducible de preparación,
pronóstico y evaluación**, no un gemelo digital operativo ni un control de red validado.

## 2. Recorrido de los notebooks

Los notebooks 0–5 usan rutas relativas a `notebooks/`: abrir Jupyter desde esa carpeta
o configurar allí el directorio de ejecución. Sus carpetas de salida deben existir
antes de ejecutar las exportaciones manuales. El script las crea automáticamente.
Los notebooks 6 y 7 también admiten ejecución desde la raíz.

| Notebook | Entrada principal | Trabajo realizado | Salida |
|---|---|---|---|
| `0_data_cleaning.ipynb` | JSON de lecturas originales | Tipos, deduplicación, rangos, imputación aislada y banderas | CSV/JSON e informe en `data/processed/0_cleaning/` |
| `1_filter_stations.ipynb` | `data/raw/aruba_stations.json` | Haversine al punto del parque; tres estaciones más cercanas | JSON en `1_station_filtering/` |
| `2_data_validation.ipynb` | Lecturas limpias y estaciones seleccionadas | Filtrado por identificador y orden temporal | CSV/JSON en `2_data_validation/` |
| `3_calculate_security_umbrals.ipynb` | Tabla del paso 2 | Etiquetas eólicas actuales y *cut-out* | CSV/JSON en `3_security_thresholds/` |
| `4_eolic_generation_lag_features.ipynb` | Tabla del paso 3 y distancias | Viento ponderado, curva V90 y cuatro retardos exactos | CSV/JSON en `4_eolic_lag_features/` |
| `5_island_consumption.ipynb` | Paso 4, todas las estaciones limpias y Excel CBS | Simulación del consumo insular | CSV/JSON en `5_island_consumption/` |
| `6_eda_notebook.ipynb` | CSV del paso 5 | Calidad, distribuciones, calendario y candidatos t+15 | Tablas y figuras en memoria/salidas del notebook |
| `7_train_t15.ipynb` | Paso 5 causal; paso 4 si solo viento | CV, ajuste, ablación, selección y prueba | Informes, figuras, `models/t15_*.pkl` seleccionados y `gb_t15_*` benchmarks |

El nombre «validación» del notebook 2 no significa que aplique una nueva batería de
controles físicos: su código **filtra y ordena**. Las comprobaciones de calidad se
reparten entre el paso 0, el EDA, la construcción del dataset y los tests.

## 3. Procedencia, unidades y reglas de preparación

### 3.1 Datos de entrada y trazabilidad

- Lecturas: `data/raw/readings/aruba_readings_20260924.json`.
- Estaciones: `data/raw/aruba_stations.json`.
- Consumo mensual: `data/external/aruba_energy_consumption_2015_2024.xlsx`,
  archivo externo no versionado.
- Timestamps de trabajo en UTC; calendario y diagnósticos horarios en
  `America/Aruba` (UTC−4, sin cambio estacional).
- La clave de lectura es **estación + timestamp**. La deduplicación exacta del paso 0
  compara todos los campos salvo `id`; no resuelve automáticamente dos lecturas
  distintas para una misma clave. El EDA y `instant_table()` detectan esa situación.
- Nunca se sobrescriben los archivos de `data/raw/`. Sí se sobrescriben los artefactos
  derivados al repetir los pasos que los exportan.

### 3.2 Limpieza y límites de sus controles

El paso 0 convierte fechas/números no válidos en ausencias; elimina filas sin clave
válida; conserva una copia de cada duplicado exacto; invalida medidas fuera de
rangos conservadores y elimina filas que sigan incompletas.

La limpieza actual comparte `data/cleaning.py` entre notebook y script. Solo copia la
medida **original válida anterior**, de la misma estación exactamente cinco minutos
antes; no encadena imputaciones ni consulta futuro. No inventa filas en huecos de red.
Los saltos de dirección usan el arco mínimo (359° a 1° son 2°), no una resta lineal.
Los indicadores temporales se recalculan tras retirar filas incompletas.
`isolated_values_imputed` conserva su nombre histórico por compatibilidad, pero el
campo `imputation_policy` identifica la nueva regla causal.

Los saltos y ceros sospechosos se marcan, no se borran. Las columnas `was_imputed`,
`has_anomaly_flag`, `gap_after_previous`, `irregular_interval` y las banderas
específicas permiten revisar qué ocurrió. No equivalen a certificar la fuente.
El informe conserva recuentos, no un registro celda a celda de todas las eliminaciones.

En el informe local consultado: **1.351.008 filas originales, 82.944 duplicados
exactos eliminados, 1.268.064 filas finales, cero imputaciones y 69 filas marcadas
con anomalía**. `network_gaps_detected = 36` cuenta transiciones por estación:
no demuestra que haya 36 interrupciones de red independientes.

### 3.3 Estaciones, curva eólica y alertas

Se seleccionan San Nicolaas, Savaneta y Arikok National Park por distancia Haversine
al punto `(12.473972584225828, -69.89153669806423)`. La distancia no demuestra por
sí sola que una estación represente el viento del buje.

`src/energy_dispatch/features/wind.py` centraliza:

- Media por inversa de distancia al parque, renormalizada con las estaciones
  disponibles en cada instante.
- Curva V90 digitalizada de 23 puntos, con interpolación lineal.
- Diez turbinas de 3.000 kW: **30.000 kW nominales**.
- Pérdidas constantes del 10 %: **27.000 kW de máximo modelado**.
- Arranque a 4 m/s y parada desde 25 m/s (90 km/h); no hay extrapolación de altura.

Los umbrales de velocidad se invierten sobre la curva nominal, antes de pérdidas:
aproximadamente **22,2 y 31,4 km/h**, correspondientes al 15 % y 40 % nominales.
Después de pérdidas, esos puntos producen aproximadamente **4.050 y 10.800 kW**,
no 4.500 y 12.000 kW netos. Si existe `wind_power_kw`, el notebook 3 usa directamente
4.500/12.000 kW para el déficit; ambas ramas no son equivalentes tras aplicar pérdidas.
La revisión documenta esta convención, **no la cambia**.

Las alertas del paso 3 pertenecen a cada lectura de estación. Las del pronóstico
pertenecen al viento previsto del parque. No son órdenes automáticas de despacho ni
pruebas de suficiencia de generación.

### 3.4 Consumo simulado

`src/energy_dispatch/data/consumption.py` combina energía mensual, perfil diario,
festivos, temperatura suavizada, humedad, viento y ruido AR(1) con semilla fija.
Aunque el archivo se titula 2015–2024, el lector actual extrae los bloques
**2021–2024** (`EXCEL_BLOCK_ROWS`). Cada proyección mensual usa únicamente años
anteriores al simulado, con al menos dos años históricos. Se asume que esos bloques
históricos ya estaban publicados al emitir el pronóstico; la fecha de publicación
real debe verificarse antes de uso operativo.

La meteorología del generador es la media de todas las estaciones limpias
(12 en los datos actuales), no solo las tres del parque. El resultado se une a la
tabla del paso 4: un único consumo insular repetido en las filas de cada estación.
La salida representa **potencia en kW**, no energía mensual en kWh/MWh.

El método `causal_v2` usa perfil y coeficientes fijos, clima presente/pasado y ruido
con semilla fija. **No normaliza la media mensual realizada ni calibra pico/media
sobre máximos observados.** CBS fija un nivel de referencia; la integral realizada
no está forzada a sus totales y el cociente 172/121 es solo contexto histórico.
Manteniendo el origen y semilla, añadir/cambiar futuro no modifica consumo pasado.
El simulador no se debe reiniciar sobre cada ventana de 24 h: necesita conservar
su estado o reconstruir su historia desde el mismo origen.

El paso 5 guarda `aruba_readings_with_consumption.metadata.json`, con método y
SHA-256 del CSV. EDA y entrenamiento verifican ambos. Las entradas antiguas no se
etiquetan automáticamente como causales. Sigue siendo simulación, no demanda medida.

## 4. Del EDA al dataset de entrenamiento

El EDA no entrega un archivo que después lea el notebook 7. Ambos reconstruyen sus
tablas desde el CSV del paso 5 y sirven a fines diferentes:

| Decisión | Notebook 6: exploración | Notebook 7: entrenamiento |
|---|---|---|
| Señal eólica | Generación estimada en kW | Viento del parque en km/h; conversión posterior a kW |
| Meteorología | Media simple de las tres estaciones | Media ponderada por distancia; viento de cada estación separado |
| Retardos | Cuatro retardos eólicos y cuatro de consumo | Retardos 5 min–2 h, diferencias, ventanas móviles y ayer a la hora del objetivo |
| Calendario | Instante actual | Instante objetivo, conocido de antemano |
| Cortes | 60/20/20 por fechas observadas; exploración solo en el primer 60 % | 80/20 por ejemplos elegibles; CV temporal dentro de desarrollo |
| Ausencias | Muestras completas para ciertos análisis; no imputación automática | Sin `now` o respuesta se descarta la fila; otros `NaN` se gestionan por modelo |

Los retardos del paso 4 se invalidan cuando no corresponden al intervalo exacto y
se eliminan filas sin los cuatro. El notebook 7 **reconstruye sus propias entradas**
sobre la rejilla regular; no entrena directamente con esas cuatro columnas.

### Recuentos de la ejecución causal del 2-dic-2026

| Magnitud | Recuento |
|---|---:|
| Filas del paso 2, tres estaciones | 317.016 |
| Instantes observados del paso 2 | 105.672 |
| Filas de los pasos 4 y 5 | 316.968 |
| Instantes observados de los pasos 4 y 5 | 105.656 |
| Posiciones de la rejilla regular del entrenamiento, incluidos huecos | 109.988 |
| Ejemplos elegibles con señal actual y objetivo t+15, por problema | 105.644 |
| Desarrollo tras purga | 84.512 |
| Prueba | 21.129 |
| Ejemplos purgados en el borde desarrollo/prueba | 3 |

El primer timestamp del paso 4 es `2025-09-01 00:20 UTC`; el último,
`2026-09-17 21:55 UTC`. La prueba se emite desde `2026-07-06 13:00 UTC` hasta
`2026-09-17 21:40 UTC`. Las respuestas son quince minutos posteriores.

En el EDA actual, la validación empieza el `2026-04-17 03:45 UTC` y la prueba el
`2026-07-06 13:00 UTC`. Este último corte coincide ahora con entrenamiento,
pero se obtiene con otra regla; la coincidencia no está garantizada para nuevos datos.

## 5. Entrenamiento, selección y prueba

### 5.1 Entradas causales y validación temporal

`build_dataset()` mantiene una fila por instante y busca la respuesta exactamente
en `t+15`. `target` y `target_time` no son entradas. Los retardos, diferencias y
ventanas usan t o el pasado; el calendario futuro se conoce sin observar la respuesta.

`temporal_split()` purga de desarrollo las filas cuya respuesta alcanza prueba.
Dentro de desarrollo se usa `TimeSeriesSplit(n_splits=5, gap=3)`, con entrenamiento
expansivo. El `gap` cuenta **filas**, no minutos: sobre ejemplos originados en una
rejilla de cinco minutos deja al menos quince minutos excluidos; con huecos puede
dejar más. Los folds no representan necesariamente igual duración natural.

Ridge imputa, estandariza y codifica `day_of_week` en one-hot dentro de cada
entrenamiento. Gradient Boosting acepta `NaN`, no requiere escalado y desactiva
`early_stopping` para no introducir una validación aleatoria interna.

### 5.2 Modelos y decisiones

Se comparan persistencia, naive estacional, media de entrenamiento, media por hora,
Ridge y `HistGradientBoostingRegressor`. Ridge y Gradient Boosting aprenden el
**incremento sobre `now`** mediante `DeltaRegressor`.

Se prueban 72 configuraciones de Gradient Boosting y diez valores de `alpha` de Ridge
en las mismas cinco particiones. La selección minimiza MAE en kW. La comparación
CV reutiliza los folds de ajuste: su error puede ser optimista para ambos modelos.
No se ha hecho validación anidada.

Pearson, VIF y ablación usan desarrollo. El catálogo completo tiene 34 entradas en
viento y 29 en demanda; el modelo seleccionado puede tener menos. Se comparan
los seis modelos completos y las variantes GB de ablación sin ruido. No se vuelven
a optimizar los hiperparámetros para cada subconjunto: la elección se limita a ese
catálogo, no demuestra un óptimo global.

Regla fijada antes de prueba (`models/selection.py`): candidatos a <=1 % del menor
MAE CV; preferir sencillez de algoritmo (baseline, Ridge, GB), después menos entradas,
menor MAE y menor dispersión. Se guardan candidatos y decisión en
`<problema>_seleccion.csv` y `<problema>_resumen.json`. La CV registra también
tiempos de ajuste/predicción para informar del coste. Incluso `sin_historia_senal`
necesita `now` como ancla y lo incluye en el esquema exportado. No se selecciona
con prueba ni se interpreta la tolerancia como significación estadística.

Las desviaciones entre folds son descriptivas; **no son intervalos de confianza**.
Un delta mayor que una desviación no prueba significación, y una columna de ruido
que no empeore un ensayo no demuestra inmunidad al sobreajuste.

En la ejecución cerrada se eligió **GB `sin_meteorologia`, 26 entradas**, para
viento y **GB `sin_historia_senal`, 14 entradas contando el ancla `now`**, para
demanda. Sus MAE CV fueron 65,38 y 465,67 kW, respectivamente. La regla priorizó
menos entradas dentro de la tolerancia; no eligió simplemente la menor media ni
consultó prueba. Sus MAE del tramo histórico posterior fueron 63,78 y 524,07 kW.

### 5.3 Prueba, diagnósticos y exportación

Los modelos se reajustan con todo desarrollo y se comparan en la prueba reservada:
MAE, RMSE, R², sesgo; además MAE en km/h para viento y MAPE para demanda.
Los resultados actuales y sus fuentes están en [RESULTADOS_T9_T10.md](RESULTADOS_T9_T10.md).

Los errores horarios, alertas, picos y residuos describen la misma prueba, no una
evaluación independiente adicional. El diagnóstico a otros horizontes reutiliza
los hiperparámetros de t+15 y reconstruye ejemplos/cortes: no selecciona un horizonte
operativo ni acredita su configuración óptima.

Se exporta el modelo/subconjunto elegido con desarrollo en `models/t15_<problema>.pkl`.
La tabla de prueba incluye `seleccionado` junto a los benchmarks; no se cambia
la decisión con esa tabla. GB completo se conserva en `gb_t15_<problema>.pkl`
para comparación y diagnóstico. Cada paquete contiene esquema, estaciones,
frecuencia, horizonte, periodos, parámetros, versiones y decisión/procedencia
cuando corresponda; se comprueba la recarga. Inferencia usa el seleccionado por
defecto y sus estaciones guardadas. Los benchmarks antiguos requieren ruta explícita.

El apartado 1.8 del notebook 7 separa el experimento en diez funciones de etapa
y una celda de coordinación `run()`. Definirlas no entrena; el apartado 2 lanza
la ejecución. La sección 4.2.1 es opcional (`RUN_WIND_AUDIT=False`) y reproduce
un episodio histórico. La auditoría lee la fracción de prueba registrada, con 0,2
solo como compatibilidad de informes antiguos; no fija ese corte para nuevos ajustes.
Los segmentos sin soporte devuelven métricas ausentes, no error cero ni excepciones.

## 6. Auditoría posterior y límites de interpretación

La auditoría del 2 de diciembre encontró una discontinuidad a las **18:00 de Aruba
(22:00 UTC)** ya presente en el JSON original. Los primeros quince minutos concentran
el **67,75 % del error absoluto de persistencia de esa hora**. El modelo puede
aprender parte de ese patrón horario; no demuestra la misma capacidad ante
meteorología real. El origen anterior al pipeline sigue sin determinarse.

Véase el [código de auditoría](../src/energy_dispatch/evaluation/wind_diagnostics.py)
y los informes históricos `reports/t15/wind_spike_*`: no se eliminaron episodios,
suavizó la señal ni reajustaron modelos para ese diagnóstico.
Consultar prueba para investigar no permite después corregir o seleccionar con ella
y seguir presentándola como un periodo no consultado.

Los artefactos antiguos usaron consumo retrospectivo e interpolación potencial con
futuro; el protocolo causal ya se ha ejecutado y comprobado, conservando aquellos
artefactos en una copia separada. No convierte las fechas reutilizadas en una
evaluación independiente. Persisten representación espacial/altura del viento asumida, un único ciclo anual
y una prueba de unas diez semanas; ausencia de NWP y mediciones eléctricas reales.
La validación de índices temporales no elimina esas limitaciones de origen.

La repetición de estas fechas tras las correcciones es una **reevaluación histórica**,
no una evaluación independiente: los paquetes y resúmenes nuevos lo registran
como `historical_reassessment_not_independent`. Para evaluar generalización tras
corregir decisiones usando el diagnóstico se necesita un periodo nuevo no consultado.

## 7. Reproducción y conservación de resultados

Desde la raíz, con el entorno instalado como indica el [README](../README.md):

```bash
# Todo el flujo: sobrescribe derivados, informes y modelos; puede tardar.
python scripts/run_data_pipeline.py

# Alternativa: solo regenerar 0–5, sin EDA ni entrenamiento.
python scripts/run_data_pipeline.py --data-only

# Solo el notebook 7, si ya están sus entradas.
# Auditoría histórica solo si se activa RUN_WIND_AUDIT.
jupyter nbconvert --to notebook --execute --inplace notebooks/7_train_t15.ipynb

# Solo la auditoría, sin fit ni reentrenamiento.
python -m energy_dispatch.evaluation.wind_diagnostics

# Comprobaciones automatizadas, no una nueva validación de campo.
python -m pytest
```

El script ejecuta 0–5 como funciones y luego 6–7 en memoria: **no guarda las nuevas
salidas de las celdas dentro de los `.ipynb`**. `nbconvert --inplace`, en cambio, sí
reescribe el notebook. Una salida antigua guardada no acredita la ejecución del
código actual. Los modelos/informes derivados deben conservarse juntos para no
mezclar experimentos; las fechas y versiones de este documento identifican los
artefactos revisados, no garantizan la reproducibilidad binaria en otros entornos.

La entrega local `models/delivery/causal_v2_20261202T142549Z.tar.gz` incluye los
paquetes seleccionados y benchmarks de esta ejecución, código de inferencia,
dependencias fijadas e informes, más un recorte de 48 h. Se prueba la CLI desde
la carpeta extraída usando su propio código, sin depender de las rutas del
repositorio original. `delivery_validation.json` registra huellas y resultados.
Los archivos pesados están ignorados por Git y deben entregarse por separado.

## 8. Trabajo pendiente

1. Aclarar y contrastar la fuente meteorológica, especialmente la transición de las 18:00.
2. Conseguir mediciones eléctricas y validar el simulador causal y la publicación de sus fuentes.
3. Si cambian datos/reglas usando el diagnóstico, evaluar en un periodo nuevo no consultado.
4. Validar inferencia con llegada real de datos, latencia, cobertura y versiones controladas.
5. Integrar pronóstico, interfaz y despacho con restricciones operativas explícitas.
6. Evaluar incertidumbre, costes y episodios extremos antes de usar alertas para decisiones.

NWP, pérdidas cuantílicas, otros algoritmos y modelos dedicados por horizonte son
**propuestas futuras**, no funcionalidades ya validadas.
