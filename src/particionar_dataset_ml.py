import pandas as pd
from pathlib import Path

# ==========================================
# CONFIGURACION
# ==========================================

origen = Path(
    "results/astrocast_historico_ml_limpio.csv"
)

destino = Path("results/ml")

destino.mkdir(
    parents=True,
    exist_ok=True
)

# ==========================================
# CARGAR DATOS
# ==========================================

df = pd.read_csv(
    origen,
    encoding="utf-8-sig"
)

df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    utc=True
)

df["tle_epoca"] = pd.to_datetime(
    df["tle_epoca"],
    utc=True
)

# ==========================================
# RESUMEN POR EPOCA TLE
# ==========================================

resumen = (
    df.groupby("tle_epoca")
    .agg(
        inicio=("timestamp", "min"),
        fin=("timestamp", "max"),
        registros=("timestamp", "size"),
        visibles=("visible", "sum")
    )
    .sort_values("inicio")
    .reset_index()
)

# ==========================================
# PARTICION INICIAL
# ==========================================

n = len(resumen)

n_train = int(n * 0.70)
n_val = int(n * 0.15)

train = resumen.iloc[:n_train].copy()

validation = resumen.iloc[
    n_train:n_train+n_val
].copy()

test = resumen.iloc[
    n_train+n_val:
].copy()

# ==========================================
# EXCLUIR SOLAPAMIENTOS
# ==========================================

fin_train = train["fin"].max()

validation = validation[
    validation["inicio"] > fin_train
].copy()

if validation.empty:
    raise ValueError(
        "Validation ha quedado vacia"
    )

fin_validation = validation["fin"].max()

test = test[
    test["inicio"] > fin_validation
].copy()

if test.empty:
    raise ValueError(
        "Test ha quedado vacio"
    )

# ==========================================
# VALIDACION TEMPORAL
# ==========================================

assert (
    train["fin"].max()
    < validation["inicio"].min()
)

assert (
    validation["fin"].max()
    < test["inicio"].min()
)

# ==========================================
# EXTRAER REGISTROS
# ==========================================

particiones = {
    "train": train,
    "validation": validation,
    "test": test
}

print("\n=== GENERACION PARTICIONES ML ===")

for nombre, epocas in particiones.items():

    datos = df[
        df["tle_epoca"].isin(
            epocas["tle_epoca"]
        )
    ].copy()

    datos = datos.sort_values(
        ["tle_epoca", "timestamp"]
    ).reset_index(drop=True)

    archivo_salida = destino / f"{nombre}.csv"

    datos.to_csv(
        archivo_salida,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\n{nombre.upper()}")

    print("Registros:", len(datos))
    print("Epocas:", datos["tle_epoca"].nunique())
    print("Visibles:", int(datos["visible"].sum()))

    print("Archivo:", archivo_salida)

# ==========================================
# GUARDAR RESUMEN DE PARTICIONES
# ==========================================

resumenes = []

for nombre, epocas in particiones.items():

    temporal = epocas.copy()

    temporal["particion"] = nombre

    resumenes.append(temporal)

resumen_final = pd.concat(
    resumenes,
    ignore_index=True
)

resumen_final.to_csv(
    destino / "resumen_particiones.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nSeparacion temporal verificada")
print("\n=== FIN ===")