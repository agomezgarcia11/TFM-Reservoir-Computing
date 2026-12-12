import pandas as pd
from pathlib import Path

# ==========================================
# CONFIGURACION
# ==========================================

origen = Path(
    "referencia_original/BBDD/"
    "ASTROCAST0401_visibilidad_24h.csv"
)

destino = Path(
    "results/astrocast_historico_ml_limpio.csv"
)

# ==========================================
# CARGAR DATOS
# ==========================================

df = pd.read_csv(
    origen,
    encoding="utf-8-sig"
)

df.columns = [
    "satelite",
    "tle_epoca",
    "timestamp",
    "latitud",
    "longitud",
    "altitud",
    "elevacion",
    "azimut",
    "distancia",
    "visible"
]

df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    utc=True
)

df["tle_epoca"] = pd.to_datetime(
    df["tle_epoca"],
    utc=True
)

print("\n=== DATASET ORIGINAL ===")

print("Registros:", len(df))

# ==========================================
# DETECTAR DUPLICADOS EXACTOS
# ==========================================

duplicados = df.duplicated(
    keep="first"
)

print("\n=== DUPLICADOS ===")

print(
    "Filas completamente duplicadas:",
    int(duplicados.sum())
)

# ==========================================
# ELIMINAR DUPLICADOS EXACTOS
# ==========================================

df = df.drop_duplicates().copy()

# ==========================================
# ORDENAR
# ==========================================

df = df.sort_values(
    ["tle_epoca", "timestamp"]
).reset_index(drop=True)

# ==========================================
# VALIDACIONES
# ==========================================

print("\n=== DATASET LIMPIO ===")

print("Registros:", len(df))

print(
    "Epocas TLE:",
    df["tle_epoca"].nunique()
)

print(
    "Timestamps duplicados:",
    df["timestamp"].duplicated().sum()
)

print(
    "Duplicados por TLE y timestamp:",
    df.duplicated(
        subset=["tle_epoca", "timestamp"]
    ).sum()
)

print(
    "Registros visibles:",
    int(df["visible"].sum())
)

print("\n=== REGISTROS POR EPOCA ===")

resumen = df.groupby("tle_epoca").size()

print(resumen.describe())

# ==========================================
# GUARDAR RESULTADO
# ==========================================

destino.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(
    destino,
    index=False,
    encoding="utf-8-sig"
)

print("\nArchivo generado:", destino)

print("\n=== FIN ===")