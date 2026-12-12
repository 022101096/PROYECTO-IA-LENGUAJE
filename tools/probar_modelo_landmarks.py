import json
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from src.palabras import RedPalabras  # noqa: E402

datos = json.loads((RAIZ / "reports" / "landmarks_prueba.json").read_text(encoding="utf-8"))
modelo = RedPalabras().cargar()


def vector(dato, invertir=False):
    izq = np.zeros(63, dtype=np.float32)
    der = np.zeros(63, dtype=np.float32)
    for puntos, etiquetas in zip(dato["landmarks"], dato["handednesses"]):
        mano = etiquetas[0].lower() if etiquetas else "left"
        destino = izq if mano.startswith("left") else der
        destino[:] = np.asarray(puntos, dtype=np.float32).reshape(-1)
    if invertir:
        izq, der = der, izq
    return np.concatenate([izq, der])


def variantes(v):
    fuera = {}
    fuera["crudo"] = v
    # centrar en la muñeca
    for nombre, escala in [("muneca", None), ("bbox", "bbox"), ("max", "max")]:
        partes = []
        for mano in (v[:63].reshape(21, 3), v[63:].reshape(21, 3)):
            if not np.any(mano):
                partes.append(np.zeros(63, dtype=np.float32))
                continue
            p = mano - mano[0]
            if escala is None:
                s = 1.0
            elif escala == "bbox":
                s = float(np.linalg.norm(p[9, :2])) or 1.0
            else:
                s = float(np.max(np.abs(p))) or 1.0
            partes.append((p / s).reshape(-1))
        fuera[nombre] = np.concatenate(partes)
    return fuera


def predecir(seq):
    seq = np.repeat(seq[None, :], 30, axis=0).astype(np.float32)
    p, orden = modelo.predecir(seq, top=5)
    return [(modelo.clases[int(i)], round(float(p[int(i)]), 3)) for i in orden]


for clase, dato in datos.items():
    print(f"\n=== {clase} ===")
    for invertir in (False, True):
        v = vector(dato, invertir)
        for nombre, seq in variantes(v).items():
            print(f"  invertir={invertir} {nombre:8s} -> {predecir(seq)}")
