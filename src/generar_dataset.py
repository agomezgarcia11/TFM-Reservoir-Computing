import pandas as pd
import numpy as np

from datetime import timedelta
from pathlib import Path

from skyfield.api import (
    EarthSatellite,
    load,
    wgs84
)

# ==========================================
# CONFIGURACION
# ==========================================

ARCHIVO_TLE = Path(
    "BBDD/TLE_ASTROCAST0401_todos.csv"
)

ARCHIVO_SALIDA = Path(
    "results/astrocast_simulacion_madrid_15s.csv"
)

# Sensor del escenario original
LAT_SENSOR = 40.26561738168963
LON_SENSOR = -3.7126420342441246
ALT_SENSOR_M = 670

UMBRAL_ELEVACION = 10.0

PASO_SEGUNDOS = 15
DURACION_HORAS = 24

# ==========================================
# 1. CARGAR TLE
# ==========================================

print("\n=== CARGANDO TLE ===")

df_tle = pd.read_csv(
    ARCHIVO_TLE,
    encoding="utf-8-sig",
    dtype=str
)

ts = load.timescale()

satelites = []

for _, fila in df_tle.iterrows():

    satelite = EarthSatellite(
        fila["TLE Line 1"],
        fila["TLE Line 2"],
        fila["Satellite Name"],
        ts
    )

    satelites.append(satelite)

# Ordenar por epoca orbital
satelites.sort(
    key=lambda sat: sat.epoch.tt
)

print("TLE cargados:", len(satelites))

# Seleccionar el mas reciente
satelite = satelites[-1]

print("Satelite:", satelite.name)
print("Epoca:", satelite.epoch.utc_iso())

# ==========================================
# 2. DEFINIR SENSOR
# ==========================================

sensor = wgs84.latlon(
    LAT_SENSOR,
    LON_SENSOR,
    elevation_m=ALT_SENSOR_M
)

# ==========================================
# 3. GENERAR TIEMPOS
# ==========================================

print("\n=== GENERANDO SIMULACION ===")

inicio = satelite.epoch.utc_datetime()

numero_muestras = (
    DURACION_HORAS * 3600
    // PASO_SEGUNDOS
)

fechas = [
    inicio + timedelta(
        seconds=i * PASO_SEGUNDOS
    )
    for i in range(numero_muestras)
]

tiempos = ts.from_datetimes(fechas)

# ==========================================
# 4. PROPAGACION ORBITAL
# ==========================================

geocentrico = satelite.at(tiempos)

subpunto = wgs84.subpoint(geocentrico)

latitud = subpunto.latitude.degrees
longitud = subpunto.longitude.degrees
altitud = subpunto.elevation.km

# ==========================================
# 5. GEOMETRIA SENSOR-SATELITE
# ==========================================

diferencia = satelite - sensor

topocentrico = diferencia.at(tiempos)

elevacion, azimut, distancia = (
    topocentrico.altaz()
)

# ==========================================
# 6. VISIBILIDAD
# ==========================================

visible = (
    elevacion.degrees > UMBRAL_ELEVACION
).astype(int)

# ==========================================
# 7. CREAR DATASET
# ==========================================

df = pd.DataFrame({

    "satelite": satelite.name,

    "tle_epoca": satelite.epoch.utc_iso(),

    "timestamp": fechas,

    "latitud": latitud,

    "longitud": longitud,

    "altitud": altitud,

    "elevacion": elevacion.degrees,

    "azimut": azimut.degrees,

    "distancia": distancia.km,

    "visible": visible

})

# ==========================================
# 8. GUARDAR RESULTADOS
# ==========================================

ARCHIVO_SALIDA.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(
    ARCHIVO_SALIDA,
    index=False,
    encoding="utf-8-sig"
)

# ==========================================
# 9. MOSTRAR RESULTADOS
# ==========================================

print("\n=== RESULTADOS ===")

print("Registros:", len(df))

print(
    "Visibles:",
    int(df["visible"].sum())
)

print(
    "Porcentaje visible:",
    round(df["visible"].mean() * 100, 4),
    "%"
)

print(
    "Elevacion maxima:",
    round(df["elevacion"].max(), 3)
)

print(
    "Altitud media:",
    round(df["altitud"].mean(), 3)
)

print("\nArchivo generado:")
print(ARCHIVO_SALIDA)

print("\n=== SIMULACION COMPLETADA ===")