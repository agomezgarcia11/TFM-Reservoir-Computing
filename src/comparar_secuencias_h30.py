import numpy as np
from pathlib import Path

BASE = Path("results/ml")

ORIGINAL = BASE / "secuencias_h30"
REVISION = BASE / "secuencias_h30_revision"

print("\n=== COMPARACION DE SECUENCIAS ===")

if not ORIGINAL.is_dir() or not REVISION.is_dir():
    raise SystemExit(
        "ERROR: falta una de las carpetas. "
        "Comprueba DESTINO en el generador."
    )

todo_correcto = True

for escenario in ["A", "B"]:

    print(f"\n=== ESCENARIO {escenario} ===")

    for particion in [
        "train",
        "validation",
        "test"
    ]:

        archivo = f"{particion}_{escenario}.npz"

        with np.load(
			ORIGINAL / archivo,
			allow_pickle=True
		) as a, np.load(
			REVISION / archivo,
			allow_pickle=True
		) as b:

            claves = [
                "X",
                "y",
                "timestamps",
                "tle_epocas"
            ]

            resultados = {}

            for clave in claves:

                resultados[clave] = np.array_equal(
                    a[clave],
                    b[clave],
                    equal_nan=False
                )

            iguales = all(resultados.values())

            todo_correcto &= iguales

            print(
                f"{particion}: "
                f"{'IDENTICO' if iguales else 'DIFERENTE'}"
            )

            if not iguales:
                print("Detalle:", resultados)

print("\n=== RESULTADO FINAL ===")

if todo_correcto:
    print("TODAS LAS SECUENCIAS SON IDENTICAS")
else:
    print("SE HAN DETECTADO DIFERENCIAS")

print("\n=== FIN ===")
