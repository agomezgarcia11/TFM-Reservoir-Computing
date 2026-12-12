import numpy as np
import pandas as pd
import joblib
import argparse

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier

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
    description="Entrenamiento Random Forest H30"
)

parser.add_argument(
    "--escenario",
    choices=["A", "B"],
    required=True,
    help="Escenario de caracteristicas"
)

args = parser.parse_args()

ESCENARIO = args.escenario

# ==========================================
# CARGAR DATOS
# ==========================================

def cargar(particion):

    archivo = BASE / (
        f"{particion}_{ESCENARIO}_RF.npz"
    )

    datos = np.load(archivo)

    return datos["X"], datos["y"]


X_train, y_train = cargar("train")
X_val, y_val = cargar("validation")

print("\n=== RANDOM FOREST ===")

print("Escenario:", ESCENARIO)

print("Train:", X_train.shape)
print("Validation:", X_val.shape)

print("Positivos train:", y_train.sum())
print("Positivos validation:", y_val.sum())

# ==========================================
# ENTRENAMIENTO
# ==========================================

modelo = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

print("\nEntrenando modelo...")

modelo.fit(X_train, y_train)

print("Entrenamiento completado")

# ==========================================
# VALIDACION
# ==========================================

probabilidades = modelo.predict_proba(
    X_val
)[:, 1]

predicciones = (
    probabilidades >= 0.5
).astype(int)

print("\n=== RESULTADOS VALIDACION ===")

print(
    "Precision:",
    precision_score(
        y_val,
        predicciones,
        zero_division=0
    )
)

print(
    "Recall:",
    recall_score(
        y_val,
        predicciones,
        zero_division=0
    )
)

print(
    "F1:",
    f1_score(
        y_val,
        predicciones,
        zero_division=0
    )
)

print(
    "PR-AUC:",
    average_precision_score(
        y_val,
        probabilidades
    )
)

print(
    "ROC-AUC:",
    roc_auc_score(
        y_val,
        probabilidades
    )
)

print("\nMatriz de confusion:")

print(
    confusion_matrix(
        y_val,
        predicciones
    )
)

# ==========================================
# GUARDAR MODELO
# ==========================================

archivo_modelo = (
    DESTINO / f"rf_{ESCENARIO}.joblib"
)

joblib.dump(
    modelo,
    archivo_modelo
)

print("\nModelo guardado:", archivo_modelo)

print("\n=== FIN ===")