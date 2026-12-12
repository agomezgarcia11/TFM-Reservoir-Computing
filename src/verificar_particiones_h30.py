import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path("results/ml/secuencias_h30")

PARTICIONES = ["train", "validation", "test"]
ESCENARIOS = ["A", "B"]

print("\n=== AUDITORIA DE PARTICIONES H30 ===")

for escenario in ESCENARIOS:

    print(f"\n=== ESCENARIO {escenario} ===")

    datos = {}

    for particion in PARTICIONES:

        archivo = BASE / f"{particion}_{escenario}.npz"

        with np.load(
            archivo,
            allow_pickle=True
        ) as f:

            timestamps = pd.to_datetime(
                f["timestamps"],
                utc=True
            )

            epocas = f["tle_epocas"].astype(str)

        datos[particion] = {
            "timestamps": timestamps,
            "epocas": epocas
        }

        print(f"\n{particion.upper()}")
        print("Muestras:", len(timestamps))
        print("Primer timestamp:", timestamps.min())
        print("Ultimo timestamp:", timestamps.max())
        print("Epocas TLE distintas:", len(set(epocas)))

    print("\n=== SOLAPAMIENTOS ===")

    for i, p1 in enumerate(PARTICIONES):

        for p2 in PARTICIONES[i + 1:]:

            t1 = set(datos[p1]["timestamps"])
            t2 = set(datos[p2]["timestamps"])

            e1 = set(datos[p1]["epocas"])
            e2 = set(datos[p2]["epocas"])

            claves1 = set(zip(
                datos[p1]["epocas"],
                datos[p1]["timestamps"]
            ))

            claves2 = set(zip(
                datos[p2]["epocas"],
                datos[p2]["timestamps"]
            ))

            print(f"\n{p1} vs {p2}")

            print(
                "Timestamps compartidos:",
                len(t1 & t2)
            )

            print(
                "Epocas TLE compartidas:",
                len(e1 & e2)
            )

            print(
                "Pares TLE-timestamp duplicados:",
                len(claves1 & claves2)
            )

    print("\n=== ORDEN CRONOLOGICO ===")

    train_max = datos["train"]["timestamps"].max()
    val_min = datos["validation"]["timestamps"].min()
    val_max = datos["validation"]["timestamps"].max()
    test_min = datos["test"]["timestamps"].min()

    print(
        "Train anterior a validation:",
        train_max < val_min
    )

    print(
        "Validation anterior a test:",
        val_max < test_min
    )

print("\n=== FIN ===")