# Justificación Técnica de Umbrales de Seguridad y Alerta Meteorológica
## Gemelo Digital de Aruba: Sistema de Predicción y Despacho Energético

> **Estado documental, 2 de diciembre de 2026.** Este archivo conserva contexto
> técnico heredado; las referencias numéricas `[n]` no incluyen aquí una bibliografía
> que permita verificarlas. No se presentan como fuentes auditadas en esta revisión.
> El código implementa las alertas eólicas descritas en §2.3 y usa 30,3 °C como
> segmento descriptivo de evaluación de demanda, no como control térmico validado.
> Las demás alertas y consecuencias operativas son propuestas de contexto.
> No hay integración automática con despacho, BESS o control de frecuencia.
> El estado comprobado está en [METODOLOGIA.md](METODOLOGIA.md).
>
> La entrada real del repositorio se llama
> `data/raw/readings/aruba_readings_20260924.json`, no `aruba_lecturas.json`.
> El campo `precipitation_mm` no acredita por su nombre una tasa en mm/h:
> falta confirmar el intervalo de acumulación en la fuente antes de interpretar
> los umbrales de lluvia de este documento.

Este documento establece la justificación técnica, climática y operativa para los umbrales de seguridad y alerta aplicados a los atributos del archivo de lecturas meteorológicas (`aruba_lecturas.json`) en la isla de Aruba [7, 15, 169, 170]. 

El diseño de estos umbrales responde directamente a la vulnerabilidad del sistema energético insular aislado de Aruba [132], operado por **WEB Aruba N.V.** (generación y desalinización) y **N.V. ELMAR** (distribución) [134], donde variables como la velocidad del viento y la temperatura determinan la estabilidad de la red (60 Hz) [148], el balance entre fuentes renovables y respaldo térmico (motores RECIP / Wärtsilä) [48, 136], y la demanda masiva de refrigeración [15, 141].

---

## 1. Resumen Ejecutivo de Umbrales

| Métrica (`aruba_lecturas.json`) | Rango Normal | Umbral de Alerta Moderada | Umbral de Alerta Crítica | Impacto Principal |
| :--- | :--- | :--- | :--- | :--- |
| `temperature_c` (°C) | 27.3 °C – 29.5 °C | > 30.3 °C | > 33.0 °C | Disparo de demanda por A/C (~50% del total) y picos de carga en red [15, 109, 141]. |
| `humidity_pct` (%) | 65% – 75% | > 80% | > 90% | Incremento de sensación térmica y aceleración de corrosión salina en aisladores y turbinas [9, 105]. |
| `wind_direction_deg` (°) | 80° – 110° (Alisios del E/ENE) | < 60° ó > 120° | < 40° ó > 140° | *Wind Reversal* (reversión del viento), indicador de sistemas ciclónicos o tormentas [128]. |
| `pressure_hpa` (hPa) | 1013 – 1016 hPa | < 1008 hPa | < 1000 – 1004 hPa | Inestabilidad barométrica y aproximación de depresión/tormenta tropical [96]. |
| `precipitation_mm` (mm/h) | 0.0 mm/h | > 5.0 mm/h | > 25.0 mm/h | Caída de generación solar por sombreado / Inundación repentina en infraestructura eléctrica [96]. |
| `visibility_km` (km) | 10.0 – 12.0 km | < 8.0 km | < 4.0 km | Polvo del Sahara (*Saharan Dust*), afectación al aeropuerto Reina Beatrix y menor irradiancia [85, 98]. |
| `uv_index` | 8 – 10 (Mediodía) | ≥ 11 | ≥ 12+ | Radiación extrema, estrés térmico en campo y degradación de revestimientos fotovoltaicos [13]. |

---

## 2. Justificación Detallada por Métrica

### 2.1. `temperature_c` (Temperatura Ambiental en °C)
* **Línea de Base Promedio:** La temperatura media anual de Aruba es de **28.5 °C**, con variaciones estacionales muy estrechas entre 27.3 °C (meses frescos) y 29.5 °C (meses cálidos) [97, 104].
* **Umbral de Alerta Moderada (> 30.3 °C):** Según las proyecciones climáticas del *Royal Netherlands Meteorological Institute* (KNMI), una temperatura media diaria superior a **30.3 °C** se clasifica formalmente como un "día caluroso" (*hot day*) [109]. En Aruba, la climatización (aire acondicionado y refrigeración) representa aproximadamente el **50% del consumo eléctrico total de la isla** [15, 141]. Superar los 30.3 °C desencadena un encendido masivo de equipos A/C en los sectores comercial (38%) y residencial (35%) [140, 141].
* **Umbral de Alerta Crítica (> 33.0 °C):** Temperaturas extremas por encima de 33.0 °C generan sobrecargas térmicas en los transformadores de distribución de N.V. ELMAR y reducen la eficiencia de conversión de los paneles fotovoltaicos (Parque Solar Sunrise y autoconsumo) [134, 147]. Adicionalmente, obligan a activar capacidad térmica adicional en la planta central de WEB Aruba (motores Wärtsilä 50DF / RECIP) para mantener el margen de reserva [137, 138].

---

### 2.2. `humidity_pct` (Humedad Relativa en %)
* **Línea de Base Promedio:** El rango habitual se ubica entre **65% y 75%**, representativo de un clima tropical semiárido [97].
* **Umbral de Alerta Moderada (> 80%):** Altas concentraciones de humedad atmosférica combinadas con temperaturas elevadas incrementan la sensación térmica percibida por la población [105], prolongando la curva de demanda eléctrica nocturna.
* **Umbral de Alerta Crítica (> 90%):** Dada la ubicación costera e insular de Aruba, una humedad relativa persistente superior al 90% actúa como vehículo para la acumulación de aerosol salino (*salt spray*) [9]. Esto genera un alto riesgo de **corrosión galvánica y arcos eléctricos en la aislación de líneas de distribución de alta tensión**, requiriendo un monitoreo preventivo en subestaciones y en los aerogeneradores expuestos [9, 65].

---

### 2.3. `wind_speed_kmh` (Velocidad del Viento en km/h)

La implementación está en `src/energy_dispatch/features/wind.py` y el notebook 3;
la curva V90 y el *cut-out* proceden del folleto local
`ProductbrochureV90_3_0_UK.pdf`.

- Diez turbinas V90 de 3 MW: **30 MW nominales**.
- La generación calculada aplica pérdidas fijas del 10 %: máximo de **27 MW**.
- Déficit crítico: viento inferior a aproximadamente **22,2 km/h**.
- Déficit moderado: desde ese límite hasta aproximadamente **31,4 km/h**.
- Parada de protección: viento **≥90 km/h** (25 m/s), también `CRITICAL`.
- `NORMAL` comprende el intervalo restante por debajo del *cut-out*.

Los límites de déficit invierten el **15 % y 40 % de la curva nominal antes de
pérdidas**. Por eso corresponden aproximadamente a 4.050 y 10.800 kW netos en la
función de generación, no a 4.500 y 12.000 kW netos. Si la entrada contiene
`wind_power_kw`, el notebook 3 compara directamente con 4.500/12.000 kW:
son dos ramas de la implementación, no una equivalencia exacta tras pérdidas.
No se ha cambiado esa convención en la revisión documental.

Se asume que el viento de estación representa el de referencia de la turbina,
sin extrapolación de altura. La etiqueta del notebook 3 es por lectura de
estación; `predict.py` la aplica al viento previsto del parque. No activa reservas
ni acredita por sí sola el estado real de las turbinas o la seguridad de la red.

---

### 2.4. `wind_direction_deg` (Dirección del Viento en Grados °)
* **Línea de Base Promedio:** Entre **80° y 110°** (vientos alisios predominantes que soplan de manera estable desde el Este / Estenoreste) [97, 117].
* **Umbral de Alerta Moderada (< 60° ó > 120°):** Desviación moderada en el patrón habitual de circulación costera.
* **Umbral Crítico por Reversión del Viento (*Wind Reversal*: < 40° ó > 140°):** Una alteración severa en la dirección del viento (vientos del Oeste, Suroeste o Sur) señala la presencia de una **reversión del viento** (*wind reversal*) [128]. Meteorológicamente, este fenómeno acompaña la aproximación de sistemas de baja presión, ondas tropicales o ciclones en el Caribe [96, 128]. Al perder la ventilación natural del Este, las temperaturas en zonas urbanas aumentan significativamente y se generan marejadas en las costas protegidas del oeste [96].

---

### 2.5. `pressure_hpa` (Presión Atmosférica en hPa)
* **Línea de Base Promedio:** **1013 – 1016 hPa**, correspondiente a la presión barométrica estándar al nivel del mar en la franja ecuatorial/caribeña [85, 97].
* **Umbral de Alerta Moderada (< 1008 hPa):** Pérdida de presión que indica inestabilidad atmosférica local o convergencia de humedad.
* **Umbral de Alerta Crítica (< 1000 – 1004 hPa):** Caída barométrica severa vinculada a la proximidad de una **depresión tropical, tormenta o huracán** [96]. Aunque Aruba está ubicada al sur del cinturón principal de huracanes, estos eventos provocan precipitaciones intensas, marejadas ciclónicas y riesgos directos sobre las tuberías y la infraestructura costera de la planta de agua y energía [49, 96].

---

### 2.6. `precipitation_mm` (Precipitación Acumulada en mm/h)
* **Línea de Base Promedio:** **0.0 mm/h** la mayor parte del año. Aruba posee un clima semiárido con un promedio anual de apenas 498 mm de lluvia [97, 111].
* **Umbral de Alerta por Sombreado Solar (> 5.0 mm/h):** Precipitaciones moderadas asociadas a densa cobertura nubosa. Provocan caídas abruptas en la curva de generación de los parques solares (como el Parque Solar Sunrise de 6.1 MW y techos solares) [138, 147], requiriendo un incremento rápido en la generación de respaldo.
* **Umbral de Alerta Crítica por Inundación (> 25.0 mm/h):** Lluvias torrenciales de alta intensidad. Dado el suelo árido con baja capacidad de absorción en Aruba, este volumen genera escorrentías e inundaciones repentinas en zonas bajas [96], amenazando líneas subterráneas y subestaciones de distribución de N.V. ELMAR [65, 96].

---

### 2.7. `visibility_km` (Visibilidad Horizontal en km)
* **Línea de Base Promedio:** **10.0 – 12.0 km** bajo condiciones de atmósfera limpia [85, 97].
* **Umbral de Alerta Moderada (< 8.0 km):** Reducción ocasionada por intrusión de nubes de **Polvo del Sahara** (*Saharan Dust*) o bruma marina (*calima*).
* **Umbral de Alerta Crítica (< 4.0 km):** Visibilidad severamente comprometida por polvo denso o lluvias extremas. Impacta directamente la seguridad de las operaciones en el **Aeropuerto Internacional Reina Beatrix** (donde se ubica la estación meteorológica principal) [85, 124] y atenúa de forma significativa la irradiancia solar global horizontal (GHI), reduciendo la eficiencia fotovoltaica.

---

### 2.8. `uv_index` (Índice Ultravioleta)
* **Línea de Base Promedio (Horas Pico):** **8 – 10 (Muy Alto)**, dado que Aruba recibe más de 2.500 horas de sol anuales [2, 5].
* **Umbral de Alerta Extrema (≥ 11):** Nivel extremadamente alto de radiación UV [13]. Representa riesgos inmediatos para la salud del personal operativo en campo y acelera la fotodegradación de materiales poliméricos, aislantes de red y cubiertas de paneles solares expuestos [13].

---

## 3. Conclusión e Integración en el Gemelo Digital

La integración de alertas con decisiones de despacho es un **objetivo futuro**,
no una funcionalidad terminada. El estado actual permite etiquetar viento y
evaluar pronósticos sobre señales estimadas; no activa motores, BESS o reservas,
ni ha demostrado prevenir interrupciones o desbalances de frecuencia. Antes de
dar uso operativo a estos umbrales se necesitan fuentes trazables, mediciones,
validación de falsas alarmas/omisiones y restricciones de despacho explícitas.
