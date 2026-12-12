import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn

from pathlib import Path

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
    precision_recall_curve
)

# ==========================================
# CONFIGURACION
# ==========================================

BASE = Path("results/ml/secuencias_h30_corregidas")
MODELOS = Path("results/ml/modelos_h30_corregidos")
DESTINO = Path("results/ml/evaluacion_h30_corregida")

DESTINO.mkdir(parents=True, exist_ok=True)

ESCENARIOS = ["A", "B"]

DEVICE = torch.device("cpu")

# ==========================================
# MODELO LSTM
# ==========================================

class ModeloLSTM(nn.Module):

    def __init__(
        self,
        input_size,
        hidden_size=32,
        dropout=0.2
    ):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True
        )

        self.dropout = nn.Dropout(dropout)

        self.fc = nn.Linear(
            hidden_size,
            1
        )

    def forward(self, x):

        salida, _ = self.lstm(x)

        ultimo = salida[:, -1, :]

        ultimo = self.dropout(ultimo)

        return self.fc(ultimo).squeeze(-1)


# ==========================================
# CARGAR DATOS
# ==========================================

def cargar(escenario, rf=False):

    sufijo = "_RF" if rf else ""

    archivo = (
        BASE /
        f"validation_{escenario}{sufijo}.npz"
    )

    with np.load(archivo) as datos:

        X = datos["X"].astype(np.float32)
        y = datos["y"].astype(int)

    return X, y


# ==========================================
# RANDOM FOREST
# ==========================================

def evaluar_rf(escenario):

    modelo = joblib.load(
        MODELOS / f"rf_{escenario}.joblib"
    )

    X, y = cargar(escenario, rf=True)

    scores = modelo.predict_proba(X)[:, 1]

    return y, scores


# ==========================================
# LSTM
# ==========================================

def evaluar_lstm(escenario):

    checkpoint = torch.load(
        MODELOS / f"lstm_{escenario}.pt",
        map_location=DEVICE,
        weights_only=True
    )

    X, y = cargar(escenario)

    modelo = ModeloLSTM(
        input_size=checkpoint["input_size"],
        hidden_size=checkpoint["hidden_size"],
        dropout=checkpoint["dropout"]
    )

    modelo.load_state_dict(
        checkpoint["model_state_dict"]
    )

    modelo.eval()

    resultados = []

    with torch.no_grad():

        for inicio in range(0, len(X), 1024):

            lote = torch.from_numpy(
                X[inicio:inicio + 1024]
            )

            logits = modelo(lote)

            probs = torch.sigmoid(logits)

            resultados.append(
                probs.numpy()
            )

    scores = np.concatenate(resultados)

    return y, scores


# ==========================================
# ESN
# ==========================================

def evaluar_esn(escenario):

    modelo = joblib.load(
        MODELOS / f"esn_{escenario}.joblib"
    )

    X, y = cargar(escenario)

    W = modelo["W"]
    W_in = modelo["W_in"]

    leaking_rate = modelo["leaking_rate"]

    n_reservoir = modelo["n_reservoir"]

    estados = np.empty(
        (len(X), n_reservoir),
        dtype=np.float32
    )

    for inicio in range(0, len(X), 1024):

        fin = min(inicio + 1024, len(X))

        lote = X[inicio:fin]

        estado = np.zeros(
            (len(lote), n_reservoir),
            dtype=np.float32
        )

        for t in range(lote.shape[1]):

            activacion = (
                lote[:, t, :] @ W_in
                + estado @ W
            )

            estado = (
                (1 - leaking_rate) * estado
                + leaking_rate * np.tanh(activacion)
            )

        estados[inicio:fin] = estado

    scores = modelo["lectura"].predict(
        estados
    )

    return y, scores


# ==========================================
# OPTIMIZAR UMBRAL
# ==========================================

def optimizar_umbral(y, scores):

    precision, recall, umbrales = (
        precision_recall_curve(y, scores)
    )

    # El ultimo punto no tiene umbral asociado.
    p = precision[:-1]
    r = recall[:-1]

    denominador = p + r

    f1 = np.divide(
        2 * p * r,
        denominador,
        out=np.zeros_like(p),
        where=denominador > 0
    )

    indice = np.argmax(f1)

    return float(umbrales[indice])


# ==========================================
# CALCULAR METRICAS
# ==========================================

def calcular_metricas(y, scores, umbral):

    pred = (scores >= umbral).astype(int)

    matriz = confusion_matrix(
        y,
        pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = matriz.ravel()

    return {
        "precision": precision_score(
            y, pred, zero_division=0
        ),
        "recall": recall_score(
            y, pred, zero_division=0
        ),
        "f1": f1_score(
            y, pred, zero_division=0
        ),
        "pr_auc": average_precision_score(
            y, scores
        ),
        "roc_auc": roc_auc_score(
            y, scores
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


# ==========================================
# COMPARACION
# ==========================================

resultados = []

for escenario in ESCENARIOS:

    print(f"\n=== ESCENARIO {escenario} ===")

    funciones = {
        "RF": evaluar_rf,
        "LSTM": evaluar_lstm,
        "ESN": evaluar_esn
    }

    referencia_y = None

    for nombre, funcion in funciones.items():

        print(f"\nEvaluando {nombre}...")

        y, scores = funcion(escenario)

        if referencia_y is None:

            referencia_y = y.copy()

        elif not np.array_equal(y, referencia_y):

            raise ValueError(
                f"Etiquetas diferentes en {nombre} "
                f"del escenario {escenario}"
            )

        if not np.isfinite(scores).all():
            raise ValueError(
                f"Puntuaciones no finitas: {nombre}"
            )

        umbral = optimizar_umbral(y, scores)

        metricas = calcular_metricas(
            y, scores, umbral
        )

        print("Umbral:", umbral)
        print("Precision:", metricas["precision"])
        print("Recall:", metricas["recall"])
        print("F1:", metricas["f1"])
        print("PR-AUC:", metricas["pr_auc"])
        print("ROC-AUC:", metricas["roc_auc"])

        print(
            "Matriz:",
            [
                [metricas["tn"], metricas["fp"]],
                [metricas["fn"], metricas["tp"]]
            ]
        )

        resultados.append({
            "modelo": nombre,
            "escenario": escenario,
            "umbral": umbral,
            **metricas
        })

        # Conservar las puntuaciones de validacion
        np.savez_compressed(
            DESTINO /
            f"predicciones_{nombre}_{escenario}.npz",
            y=y,
            scores=scores,
            umbral=umbral
        )


# ==========================================
# GUARDAR RESULTADOS
# ==========================================

df = pd.DataFrame(resultados)

archivo = DESTINO / "comparativa_validacion.csv"

df.to_csv(
    archivo,
    index=False,
    encoding="utf-8-sig"
)

print("\n=== COMPARATIVA FINAL VALIDACION ===")

print(
    df[
        [
            "modelo",
            "escenario",
            "umbral",
            "precision",
            "recall",
            "f1",
            "pr_auc",
            "roc_auc",
            "fp",
            "fn"
        ]
    ].to_string(index=False)
)

print("\nResultados guardados:", archivo)

print("\n=== FIN ===")