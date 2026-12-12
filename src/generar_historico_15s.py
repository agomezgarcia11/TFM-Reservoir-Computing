import pandas as pd
import numpy as np

from datetime import timedelta
from pathlib import Path

from skyfield.api import EarthSatellite, load, wgs84


# ==========================================
# CONFIGURACION
# ==========================================

ARCHIVO_TLE = Path(
    "BBDD/TLE_ASTROCAST0401_todos.csv"
)

CARPETA_SALIDA = Path("results")

ESTACIONES = {
    "referencia_documentada": {
        "lat": 34.0816,
        "lon": 71.1805,
        "alt_m": 670
    },
    "historico_inferido": {
        "lat": 40.26561738168963,
        "lon": -3.7126420342441246,
        "alt_m": 670
    }
}

PASO_SEGUNDOS = 15
DURACION_HORAS = 24
UMBRAL_ELEVACION = 10.0


# ==========================================
# CARGAR TLE
# ==========================================

print("\n=== CARGANDO TLE ===")

df_tle = pd.read_csv(
    ARCHIVO_TLE,
    encoding="utf-8-sig",
    dtype=str
)

originales = len(df_tle)

df_tle = df_tle.drop_duplicates(
    subset=["TLE Line 1", "TLE Line 2"]
).copy()

print("TLE originales:", originales)
print("TLE unicos:", len(df_tle))


# ==========================================
# PREPARAR SKYFIELD
# ==========================================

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

satelites.sort(
    key=lambda sat: sat.epoch.tt
)


# ==========================================
# GENERAR SIMULACIONES
# ==========================================

CARPETA_SALIDA.mkdir(
    parents=True,
    exist_ok=True
)

numero_muestras = (
    DURACION_HORAS * 3600
    // PASO_SEGUNDOS
)

for nombre_estacion, config in ESTACIONES.items():

    print("\n=== ESTACION:", nombre_estacion, "===")

    sensor = wgs84.latlon(
        config["lat"],
        config["lon"],
        elevation_m=config["alt_m"]
    )

    resultados = []

    for indice, satelite in enumerate(satelites, start=1):

        inicio = satelite.epoch.utc_datetime()

        fechas = [
            inicio + timedelta(
                seconds=i * PASO_SEGUNDOS
            )
            for i in range(numero_muestras)
        ]

        tiempos = ts.from_datetimes(fechas)

        geocentrico = satelite.at(tiempos)

        subpunto = wgs84.subpoint(geocentrico)

        topocentrico = (
            satelite - sensor
        ).at(tiempos)

        elevacion, azimut, distancia = (
            topocentrico.altaz()
        )

        visible = (
            elevacion.degrees > UMBRAL_ELEVACION
        ).astype(int)

        df = pd.DataFrame({

            "estacion": nombre_estacion,

            "satelite": satelite.name,

            "tle_epoca": satelite.epoch.utc_iso(),

            "timestamp": fechas,

            "latitud": subpunto.latitude.degrees,

            "longitud": subpunto.longitude.degrees,

            "altitud": subpunto.elevation.km,

            "elevacion": elevacion.degrees,

            "azimut": azimut.degrees,

            "distancia": distancia.km,

            "visible": visible

        })

        resultados.append(df)

        print(
            f"TLE {indice}/{len(satelites)} "
            f"| Visibles: {int(df['visible'].sum())}"
        )

    # ======================================
    # CONSOLIDAR
    # ======================================

    dataset = pd.concat(
        resultados,
        ignore_index=True
    )

    dataset = dataset.sort_values(
        ["satelite", "tle_epoca", "timestamp"]
    ).reset_index(drop=True)

    archivo_salida = CARPETA_SALIDA / (
        f"astrocast_{nombre_estacion}_15s.csv"
    )

    dataset.to_csv(
        archivo_salida,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n=== RESUMEN ===")

    print("Estacion:", nombre_estacion)
    print("Registros:", len(dataset))
    print("Epocas TLE:", dataset["tle_epoca"].nunique())
    print("Visibles:", int(dataset["visible"].sum()))

    print(
        "Porcentaje visible:",
        round(dataset["visible"].mean() * 100, 4),
        "%"
    )

    print("Archivo:", archivo_salida)

print("\n=== GENERACION COMPLETADA ===")