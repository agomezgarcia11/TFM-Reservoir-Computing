import numpy as np
import pandas as pd

# ==========================================
# PARAMETROS DEL ESCENARIO ORIGINAL
# ==========================================

F_GHZ = 1.9
LATITUD = 34.0816

H_R = 4.86
H_S = 0.670

R001 = 35.0

K = 0.00009225
ALPHA = 1.0077

# ==========================================
# FUNCION DE ATENUACION
# ==========================================

def calcular_lluvia(elevacion):

    theta = np.asarray(elevacion, dtype=float)

    resultado = np.zeros_like(theta)

    mascara = theta > 5.0

    th = np.radians(theta[mascara])

    if len(th) == 0:
        return resultado

    # Atenuacion especifica
    gamma_r = K * (R001 ** ALPHA)

    # Trayecto bajo lluvia
    ls = (H_R - H_S) / np.sin(th)

    # Proyeccion horizontal
    lg = ls * np.cos(th)

    # Factor reduccion horizontal
    r001 = 1 / (
        1
        + 0.78 * np.sqrt(
            lg * gamma_r / F_GHZ
        )
        - 0.38 * (1 - np.exp(-2 * lg))
    )

    # Longitud reducida
    lr = ls * r001

    # Factor latitudinal
    chi = max(0, 36 - abs(LATITUD))

    # Factor vertical
    v001 = 1 / (
        1
        + np.sqrt(np.sin(th)) * (
            31 * (
                1 - np.exp(
                    -np.degrees(th) / (1 + chi)
                )
            )
            * np.sqrt(
                lr * gamma_r
            )
            / (F_GHZ ** 2)
            - 0.45
        )
    )

    # Trayecto efectivo
    le = lr * v001

    # Atenuacion final
    resultado[mascara] = gamma_r * le

    return resultado


# ==========================================
# CARGAR DATASET ORIGINAL
# ==========================================

archivo = "BBDD/ASTROCAST0401_visibilidad_conjunto.csv"

df = pd.read_csv(
    archivo,
    encoding="utf-8-sig"
)

df.columns = [
    "satelite", "tle_epoca", "timestamp",
    "latitud", "longitud", "altitud",
    "elevacion", "azimut", "distancia",
    "fspl", "lluvia", "snr",
    "visible", "transmision"
]

# ==========================================
# VALIDACION
# ==========================================

df["lluvia_calculada"] = calcular_lluvia(
    df["elevacion"].to_numpy()
)

diferencia = abs(
    df["lluvia"] - df["lluvia_calculada"]
)

print("\n=== VALIDACION LLUVIA ===")

print("Registros:", len(df))

print(
    "Error medio:",
    diferencia.mean()
)

print(
    "Error maximo:",
    diferencia.max()
)

print("\n=== VALORES ===")

print(
    df[
        [
            "elevacion",
            "lluvia",
            "lluvia_calculada"
        ]
    ][df["elevacion"] > 5]
    .head(20)
    .to_string(index=False)
)

print("\n=== FIN ===")