import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.preprocessing import StandardScaler
import joblib

# ==========================================
# CONFIGURACION
# ==========================================

BASE = Path("results/ml/features")
DESTINO = Path("results/ml/secuencias_h30")

DESTINO.mkdir(parents=True, exist_ok=True)

LONGITUD = 10
CADENCIA = 30

FEATURES = {
    "A": [
        "latitud",
        "longitud",
        "altitud",
        "elevacion",
        "azimut",
        "distancia",
        "tiempo_sin",
        "tiempo_cos"
    ],
    "B": [
        "tiempo_sin",
        "tiempo_cos"
    ]
}

# ==========================================
# CONSTRUIR SECUENCIAS
# ==========================================

def generar_ventanas(df, columnas):

    df = df.copy()

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        utc=True
    )

    df = df.sort_values(
        ["tle_epoca", "timestamp"]
    )

    X = []
    y = []
    tiempos = []
    epocas = []

    for epoca, grupo in df.groupby("tle_epoca"):

        grupo = grupo.sort_values("timestamp")

        valores = grupo[columnas].to_numpy(
            dtype=np.float32
        )

        etiquetas = grupo["visible"].to_numpy(
            dtype=np.int8
        )

        fechas = grupo["timestamp"].to_numpy()

       # Prediccion a un paso futuro
        HORIZONTE = 1

        for i in range(
            LONGITUD - 1,
            len(grupo) - HORIZONTE
        ):

            inicio = i - LONGITUD + 1

            ventana = valores[inicio:i + 1]

            # Comprobar continuidad
            intervalo = np.diff(
                fechas[inicio:i + 1]
            ) / np.timedelta64(1, "s")

            if not np.all(intervalo == CADENCIA):
                continue

            X.append(ventana)

            # Etiqueta del instante futuro
            objetivo = i + HORIZONTE

            # Comprobar continuidad hasta el objetivo
            delta_objetivo = (
                fechas[objetivo] - fechas[i]
            ) / np.timedelta64(1, "s")

            if delta_objetivo != CADENCIA * HORIZONTE:
                continue

            y.append(etiquetas[objetivo])

            # Timestamp del instante que queremos predecir
            tiempos.append(fechas[objetivo])

            epocas.append(epoca)


    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y, dtype=np.int8),
        np.asarray(tiempos),
        np.asarray(epocas)
    )


# ==========================================
# PROCESAR ESCENARIOS
# ==========================================

for escenario, columnas in FEATURES.items():

    print(f"\n=== ESCENARIO {escenario} ===")

    datos = {}

    for particion in [
        "train",
        "validation",
        "test"
    ]:

        df = pd.read_csv(
            BASE / f"{particion}_{escenario}.csv",
            encoding="utf-8-sig"
        )

        X, y, tiempos, epocas = generar_ventanas(
            df,
            columnas
        )

        datos[particion] = (
            X, y, tiempos, epocas
        )

        print(
            f"{particion}: "
            f"X={X.shape}, "
            f"y={y.shape}, "
            f"positivos={y.sum()}"
        )

    # ======================================
    # NORMALIZACION
    # ======================================

    scaler = StandardScaler()

    X_train = datos["train"][0]

    scaler.fit(
        X_train.reshape(
            -1,
            len(columnas)
        )
    )

    joblib.dump(
        scaler,
        DESTINO / f"scaler_{escenario}.joblib"
    )

    # ======================================
    # GUARDAR DATOS
    # ======================================

    for particion, contenido in datos.items():

        X, y, tiempos, epocas = contenido

        forma_original = X.shape

        X = scaler.transform(
            X.reshape(-1, len(columnas))
        ).reshape(forma_original)

        X = X.astype(np.float32)

        # Formato secuencial LSTM / ESN
        np.savez_compressed(
            DESTINO / f"{particion}_{escenario}.npz",
            X=X,
            y=y,
            timestamps=tiempos,
            tle_epocas=epocas
        )

        # Formato tabular Random Forest
        X_rf = X.reshape(
            X.shape[0],
            -1
        )

        np.savez_compressed(
            DESTINO / f"{particion}_{escenario}_RF.npz",
            X=X_rf,
            y=y,
            timestamps=tiempos,
            tle_epocas=epocas
        )

print("\n=== SECUENCIAS GENERADAS ===")
