import argparse
import copy
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import (
    TensorDataset,
    DataLoader
)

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
    description="Entrenamiento LSTM H30"
)

parser.add_argument(
    "--escenario",
    choices=["A", "B"],
    required=True,
    help="Escenario de caracteristicas"
)

args = parser.parse_args()

ESCENARIO = args.escenario

SEED = 42
BATCH_SIZE = 256
HIDDEN_SIZE = 32
DROPOUT = 0.2
LEARNING_RATE = 0.001
EPOCHS = 20
PATIENCE = 5

DEVICE = torch.device("cpu")

# ==========================================
# REPRODUCIBILIDAD
# ==========================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ==========================================
# CARGAR DATOS
# ==========================================

def cargar(particion):

    archivo = BASE / f"{particion}_{ESCENARIO}.npz"

    with np.load(archivo) as datos:

        X = datos["X"].astype(np.float32)
        y = datos["y"].astype(np.float32)

    return X, y


X_train, y_train = cargar("train")
X_val, y_val = cargar("validation")

print("\n=== LSTM H30 ===")
print("Escenario:", ESCENARIO)
print("Dispositivo:", DEVICE)

print("\nTrain:", X_train.shape)
print("Validation:", X_val.shape)

print("Positivos train:", int(y_train.sum()))
print("Positivos validation:", int(y_val.sum()))

assert X_train.ndim == 3
assert X_val.ndim == 3

assert X_train.shape[1] == 10
assert X_train.shape[2] == X_val.shape[2]

assert np.isfinite(X_train).all()
assert np.isfinite(X_val).all()

# ==========================================
# DATASETS
# ==========================================

train_dataset = TensorDataset(
    torch.from_numpy(X_train),
    torch.from_numpy(y_train)
)

val_dataset = TensorDataset(
    torch.from_numpy(X_val),
    torch.from_numpy(y_val)
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# ==========================================
# MODELO LSTM
# ==========================================

class ModeloLSTM(nn.Module):

    def __init__(self, input_size):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=HIDDEN_SIZE,
            num_layers=1,
            batch_first=True
        )

        self.dropout = nn.Dropout(DROPOUT)

        self.fc = nn.Linear(
            HIDDEN_SIZE,
            1
        )

    def forward(self, x):

        salida, _ = self.lstm(x)

        ultimo_estado = salida[:, -1, :]

        ultimo_estado = self.dropout(
            ultimo_estado
        )

        logits = self.fc(ultimo_estado)

        return logits.squeeze(-1)


modelo = ModeloLSTM(
    input_size=X_train.shape[2]
).to(DEVICE)

# ==========================================
# PERDIDA PONDERADA
# ==========================================

positivos = float(y_train.sum())
negativos = float(len(y_train) - positivos)

if positivos == 0:
    raise ValueError(
        "No existen positivos en entrenamiento"
    )

peso_positivo = negativos / positivos

print("\nPeso positivo:", peso_positivo)

criterio = nn.BCEWithLogitsLoss(
    pos_weight=torch.tensor(
        peso_positivo,
        dtype=torch.float32,
        device=DEVICE
    )
)

optimizador = torch.optim.Adam(
    modelo.parameters(),
    lr=LEARNING_RATE
)

# ==========================================
# EVALUACION
# ==========================================

def evaluar(loader):

    modelo.eval()

    probabilidades = []
    etiquetas = []

    perdida_total = 0.0

    with torch.no_grad():

        for X_batch, y_batch in loader:

            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)

            logits = modelo(X_batch)

            perdida = criterio(
                logits,
                y_batch
            )

            perdida_total += (
                perdida.item() * len(y_batch)
            )

            probs = torch.sigmoid(logits)

            probabilidades.append(
                probs.cpu().numpy()
            )

            etiquetas.append(
                y_batch.cpu().numpy()
            )

    probabilidades = np.concatenate(
        probabilidades
    )

    etiquetas = np.concatenate(
        etiquetas
    )

    predicciones = (
        probabilidades >= 0.5
    ).astype(int)

    return {
        "loss": perdida_total / len(loader.dataset),
        "precision": precision_score(
            etiquetas,
            predicciones,
            zero_division=0
        ),
        "recall": recall_score(
            etiquetas,
            predicciones,
            zero_division=0
        ),
        "f1": f1_score(
            etiquetas,
            predicciones,
            zero_division=0
        ),
        "pr_auc": average_precision_score(
            etiquetas,
            probabilidades
        ),
        "roc_auc": roc_auc_score(
            etiquetas,
            probabilidades
        ),
        "matriz": confusion_matrix(
            etiquetas,
            predicciones,
            labels=[0, 1]
        )
    }


# ==========================================
# ENTRENAMIENTO
# ==========================================

mejor_loss = float("inf")
mejor_estado = None

epocas_sin_mejora = 0

inicio = time.perf_counter()

print("\n=== ENTRENAMIENTO ===")

for epoch in range(EPOCHS):

    modelo.train()

    perdida_train = 0.0

    for X_batch, y_batch in train_loader:

        X_batch = X_batch.to(DEVICE)
        y_batch = y_batch.to(DEVICE)

        optimizador.zero_grad()

        logits = modelo(X_batch)

        perdida = criterio(
            logits,
            y_batch
        )

        perdida.backward()

        torch.nn.utils.clip_grad_norm_(
            modelo.parameters(),
            max_norm=1.0
        )

        optimizador.step()

        perdida_train += (
            perdida.item() * len(y_batch)
        )

    perdida_train /= len(train_dataset)

    resultados = evaluar(val_loader)

    print(
        f"Epoch {epoch + 1:02d} | "
        f"Train loss: {perdida_train:.5f} | "
        f"Val loss: {resultados['loss']:.5f} | "
        f"F1: {resultados['f1']:.5f} | "
        f"PR-AUC: {resultados['pr_auc']:.5f}"
    )

    if resultados["loss"] < mejor_loss:

        mejor_loss = resultados["loss"]

        mejor_estado = copy.deepcopy(
            modelo.state_dict()
        )

        epocas_sin_mejora = 0

    else:

        epocas_sin_mejora += 1

    if epocas_sin_mejora >= PATIENCE:

        print("\nEarly stopping activado")

        break

duracion = time.perf_counter() - inicio

# ==========================================
# RECUPERAR MEJOR MODELO
# ==========================================

if mejor_estado is None:
    raise RuntimeError(
        "No se ha seleccionado ningun modelo"
    )

modelo.load_state_dict(mejor_estado)

resultados = evaluar(val_loader)

# ==========================================
# RESULTADOS FINALES
# ==========================================

print("\n=== RESULTADOS VALIDACION ===")

print("Precision:", resultados["precision"])
print("Recall:", resultados["recall"])
print("F1:", resultados["f1"])
print("PR-AUC:", resultados["pr_auc"])
print("ROC-AUC:", resultados["roc_auc"])

print("\nMatriz de confusion:")
print(resultados["matriz"])

print("\nTiempo entrenamiento (s):", duracion)

# ==========================================
# GUARDAR MODELO
# ==========================================

archivo_modelo = (
    DESTINO / f"lstm_{ESCENARIO}.pt"
)

torch.save(
    {
        "model_state_dict": modelo.state_dict(),
        "input_size": X_train.shape[2],
        "hidden_size": HIDDEN_SIZE,
        "dropout": DROPOUT,
        "escenario": ESCENARIO,
        "horizonte_segundos": 30,
        "longitud_secuencia": 10,
        "seed": SEED
    },
    archivo_modelo
)

print("\nModelo guardado:", archivo_modelo)

print("\n=== FIN ===")