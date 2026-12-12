import argparse
import time
from pathlib import Path

import joblib
import numpy as np

from scipy.special import expit

from sklearn.linear_model import Ridge
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix
)

# ==========================================
# CONFIGURACION
# ==========================================

BASE = Path("results/ml/secuencias_h30_corregidas")
DESTINO = Path("results/ml/modelos_h30_corregidos")

DESTINO.mkdir(parents=True, exist_ok=True)

# ==========================================
# SELECCION DE ESCENARIO
# ==========================================

parser = argparse.ArgumentParser(
    description="Entrenamiento ESN H30"
)

parser.add_argument(
    "--escenario",
    choices=["A", "B"],
    required=True,
    help="Escenario de caracteristicas"
)

args = parser.parse_args()

ESCENARIO = args.escenario

N_RESERVOIR = 100
SPECTRAL_RADIUS = 0.9
LEAKING_RATE = 0.3
SPARSITY = 0.1
INPUT_SCALING = 0.5
RIDGE_ALPHA = 0.001
SEED = 42

BATCH_SIZE = 1024

# ==========================================
# CARGAR DATOS
# ==========================================

def cargar(particion):

    archivo = BASE / f"{particion}_{ESCENARIO}.npz"

    with np.load(archivo) as datos:

        X = datos["X"].astype(np.float32)
        y = datos["y"].astype(np.int8)

    return X, y


X_train, y_train = cargar("train")
X_val, y_val = cargar("validation")

print("\n=== ESN H30 ===")
print("Escenario:", ESCENARIO)

print("Train:", X_train.shape)
print("Validation:", X_val.shape)

print("Positivos train:", int(y_train.sum()))
print("Positivos validation:", int(y_val.sum()))

assert X_train.ndim == 3
assert X_val.ndim == 3

assert X_train.shape[1] == 10
assert X_val.shape[1] == 10

assert X_train.shape[2] == X_val.shape[2]

assert np.isfinite(X_train).all()
assert np.isfinite(X_val).all()

# ==========================================
# INICIALIZAR RESERVORIO
# ==========================================

rng = np.random.default_rng(SEED)

n_features = X_train.shape[2]

W_in = rng.uniform(
    -INPUT_SCALING,
    INPUT_SCALING,
    size=(n_features, N_RESERVOIR)
).astype(np.float32)

W = rng.uniform(
    -1,
    1,
    size=(N_RESERVOIR, N_RESERVOIR)
).astype(np.float32)

# Mantener el 10 % de conexiones
mascara = (
    rng.random(W.shape) < SPARSITY
)

W *= mascara

# Ajustar radio espectral
autovalores = np.linalg.eigvals(W)

radio_actual = np.max(
    np.abs(autovalores)
)

if radio_actual == 0:
    raise ValueError(
        "Radio espectral nulo"
    )

W *= SPECTRAL_RADIUS / radio_actual

print("\nReservorio inicializado")
print("Neuronas:", N_RESERVOIR)
print("Radio espectral:", SPECTRAL_RADIUS)
print("Conectividad:", SPARSITY)

# ==========================================
# EXTRAER ESTADOS
# ==========================================

def extraer_estados(X):

    n_muestras = X.shape[0]

    estados_finales = np.empty(
        (n_muestras, N_RESERVOIR),
        dtype=np.float32
    )

    for inicio in range(
        0,
        n_muestras,
        BATCH_SIZE
    ):

        fin = min(
            inicio + BATCH_SIZE,
            n_muestras
        )

        lote = X[inicio:fin]

        estado = np.zeros(
            (len(lote), N_RESERVOIR),
            dtype=np.float32
        )

        for t in range(lote.shape[1]):

            entrada = lote[:, t, :]

            activacion = (
                entrada @ W_in
                + estado @ W
            )

            nuevo_estado = np.tanh(
                activacion
            )

            estado = (
                (1 - LEAKING_RATE) * estado
                + LEAKING_RATE * nuevo_estado
            )

        estados_finales[inicio:fin] = estado

    return estados_finales


# ==========================================
# ENTRENAMIENTO
# ==========================================

inicio = time.perf_counter()

print("\nExtrayendo estados train...")

H_train = extraer_estados(X_train)

print("Estados train:", H_train.shape)

print("\nExtrayendo estados validation...")

H_val = extraer_estados(X_val)

print("Estados validation:", H_val.shape)

# ==========================================
# LECTURA RIDGE PONDERADA
# ==========================================

positivos = float(y_train.sum())
negativos = float(len(y_train) - positivos)

peso_positivo = negativos / positivos

pesos = np.where(
    y_train == 1,
    peso_positivo,
    1.0
)

print("\nPeso positivo:", peso_positivo)

lectura = Ridge(
    alpha=RIDGE_ALPHA
)

lectura.fit(
    H_train,
    y_train.astype(np.float32),
    sample_weight=pesos
)

# ==========================================
# VALIDACION
# ==========================================

# ==========================================
# AJUSTE DE UMBRAL EN VALIDACION
# ==========================================

scores = lectura.predict(H_val)

# Ridge produce puntuaciones, no probabilidades.
# Se selecciona el umbral exclusivamente
# utilizando el conjunto de validacion.

umbrales = np.unique(
    np.concatenate([
        [np.nextafter(scores.max(), np.inf)],
        scores
    ])
)

mejor_f1 = -1.0
mejor_umbral = None

for umbral in umbrales:

    pred = (
        scores >= umbral
    ).astype(int)

    f1_actual = f1_score(
        y_val,
        pred,
        zero_division=0
    )

    if f1_actual > mejor_f1:

        mejor_f1 = f1_actual
        mejor_umbral = float(umbral)

predicciones = (
    scores >= mejor_umbral
).astype(int)

print("\n=== AJUSTE DE UMBRAL ===")

print("Umbral seleccionado:", mejor_umbral)
print("Mejor F1 validacion:", mejor_f1)

precision = precision_score(
    y_val,
    predicciones,
    zero_division=0
)

recall = recall_score(
    y_val,
    predicciones,
    zero_division=0
)

f1 = f1_score(
    y_val,
    predicciones,
    zero_division=0
)

pr_auc = average_precision_score(
    y_val,
    scores
)

roc_auc = roc_auc_score(
    y_val,
    scores
)

duracion = time.perf_counter() - inicio

print("\n=== RESULTADOS VALIDACION ===")

print("Precision:", precision)
print("Recall:", recall)
print("F1:", f1)
print("PR-AUC:", pr_auc)
print("ROC-AUC:", roc_auc)

print("\nMatriz de confusion:")

print(
    confusion_matrix(
        y_val,
        predicciones,
        labels=[0, 1]
    )
)

print("\nTiempo entrenamiento (s):", duracion)

# ==========================================
# GUARDAR MODELO
# ==========================================

modelo = {
    "W_in": W_in,
    "W": W,
    "lectura": lectura,
    "umbral": mejor_umbral,
    "leaking_rate": LEAKING_RATE,
    "input_scaling": INPUT_SCALING,
    "spectral_radius": SPECTRAL_RADIUS,
    "conectividad": SPARSITY,
    "ridge_alpha": RIDGE_ALPHA,
    "criterio_umbral": "max_f1_validation",
    "n_reservoir": N_RESERVOIR,
    "escenario": ESCENARIO,
    "horizonte_segundos": 30,
    "longitud_secuencia": 10,
    "seed": SEED
}

archivo_modelo = (
    DESTINO / f"esn_{ESCENARIO}.joblib"
)

joblib.dump(
    modelo,
    archivo_modelo
)

print("\nModelo guardado:", archivo_modelo)

print("\n=== FIN ===")