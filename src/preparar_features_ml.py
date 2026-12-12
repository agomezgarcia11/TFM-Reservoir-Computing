import numpy as np
import pandas as pd
from pathlib import Path

origen = Path("results/ml")
destino = Path("results/ml/features_h30_corregidas")

destino.mkdir(parents=True, exist_ok=True)

# Periodo orbital aproximado: 95 minutos
PERIODO_ORBITAL = 95 * 60

def preparar(df):

    df = df.copy()

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        utc=True
    )

    # Tiempo absoluto UTC en segundos Unix.
    # Conversion independiente de la resolucion
    # interna del datetime de pandas.

    origen_unix = pd.Timestamp(
       "1970-01-01",
       tz="UTC"
    )

    tiempo = (
       df["timestamp"] - origen_unix
    ).dt.total_seconds()

    # Codificacion periodica
    fase = 2 * np.pi * tiempo / PERIODO_ORBITAL

    df["tiempo_sin"] = np.sin(fase)
    df["tiempo_cos"] = np.cos(fase)

    return df


# Escenario A: geometria completa
features_a = [
    "latitud",
    "longitud",
    "altitud",
    "elevacion",
    "azimut",
    "distancia",
    "tiempo_sin",
    "tiempo_cos"
]

# Escenario B: variables temporales
features_b = [
    "tiempo_sin",
    "tiempo_cos"
]

for particion in [
    "train",
    "validation",
    "test"
]:

    archivo = origen / f"{particion}.csv"

    df = pd.read_csv(
        archivo,
        encoding="utf-8-sig"
    )

    df = preparar(df)

    columnas_comunes = [
        "tle_epoca",
        "timestamp",
        "visible"
    ]

    # Escenario A
    datos_a = df[
        columnas_comunes + features_a
    ].copy()

    datos_a.to_csv(
        destino / f"{particion}_A.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Escenario B
    datos_b = df[
        columnas_comunes + features_b
    ].copy()

    datos_b.to_csv(
        destino / f"{particion}_B.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\n{particion.upper()}")

    print("Registros:", len(df))
    print("Features A:", len(features_a))
    print("Features B:", len(features_b))

print("\n=== FEATURES GENERADAS ===")