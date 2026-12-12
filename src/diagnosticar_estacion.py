import pandas as pd
import numpy as np

from scipy.optimize import minimize

from skyfield.api import EarthSatellite, load, wgs84

# ==========================================
# CONFIGURACION
# ==========================================

TLE_FILE = "BBDD/TLE_ASTROCAST0401_todos.csv"

DATA_FILE = "results/astrocast_historico_limpio_30s.csv"

EPOCA = "2025-11-08T04:44:23.402112Z"

# ==========================================
# CARGAR DATOS
# ==========================================

tle = pd.read_csv(
    TLE_FILE,
    encoding="utf-8-sig",
    dtype=str
)

ts = load.timescale()

satelites = [
    EarthSatellite(
        fila["TLE Line 1"],
        fila["TLE Line 2"],
        fila["Satellite Name"],
        ts
    )
    for _, fila in tle.iterrows()
]

satelites.sort(key=lambda s: s.epoch.tt)

satelite = satelites[-1]

df = pd.read_csv(DATA_FILE)

df["tle_epoca"] = pd.to_datetime(
    df["tle_epoca"], utc=True
)

df["timestamp"] = pd.to_datetime(
    df["timestamp"], utc=True
)

df = df[
    df["tle_epoca"] == pd.Timestamp(EPOCA)
].copy()

# Usar muestras distribuidas durante las 24 horas
df = df.iloc[::30].copy()

tiempos = ts.from_datetimes(
    df["timestamp"].dt.to_pydatetime()
)

elevacion_original = df["elevacion"].to_numpy()
distancia_original = df["distancia"].to_numpy()

# ==========================================
# FUNCION DE ERROR
# ==========================================

def calcular_error(parametros):

    lat, lon = parametros

    sensor = wgs84.latlon(
        lat,
        lon,
        elevation_m=670
    )

    topocentrico = (satelite - sensor).at(tiempos)

    elevacion, azimut, distancia = (
        topocentrico.altaz()
    )

    error_elevacion = np.mean(
        (elevacion.degrees - elevacion_original) ** 2
    )

    error_distancia = np.mean(
        ((distancia.km - distancia_original) / 100) ** 2
    )

    return error_elevacion + error_distancia

# ==========================================
# BUSQUEDA
# ==========================================

print("\n=== DIAGNOSTICO DE ESTACION ===")

# Distintos puntos iniciales para evitar
# depender de una unica solucion local

puntos_iniciales = [
    [34.0816, 71.1805],
    [34.0816, -71.1805],
    [0, 0],
    [40, -3],
    [-30, 70]
]

resultados = []

for punto in puntos_iniciales:

    resultado = minimize(
        calcular_error,
        punto,
        method="L-BFGS-B",
        bounds=[
            (-90, 90),
            (-180, 180)
        ]
    )

    resultados.append(resultado)

mejor = min(
    resultados,
    key=lambda r: r.fun
)

print("\n=== RESULTADO ===")

print("Latitud estimada:", mejor.x[0])
print("Longitud estimada:", mejor.x[1])
print("Error:", mejor.fun)
print("Optimizacion correcta:", mejor.success)

print("\n=== REFERENCIA DOCUMENTADA ===")
print("Latitud:", 34.0816)
print("Longitud:", 71.1805)

print("\n=== FIN ===")