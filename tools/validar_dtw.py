"""Valida el reconocimiento personal (DTW) con secuencias sintéticas distintas."""
import sys
import tempfile
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from src.palabras import PlantillasUsuario, normalizar_secuencia  # noqa: E402


def secuencia(tipo: str, n: int = 40, ruido: float = 0.0, semilla: int = 0):
    rng = np.random.default_rng(semilla)
    puntas = (4, 8, 12, 16, 20)
    salida = []
    for t in range(n):
        f = np.zeros(126, dtype=np.float32)
        fase = 2 * np.pi * t / 20
        for j in range(21):
            base_x = 0.4 + 0.02 * j
            base_y = 0.5 + 0.01 * j
            dx = dy = 0.0
            if j in puntas:
                if tipo == "arriba":
                    dy = 0.12 * np.sin(fase)
                elif tipo == "derecha":
                    dx = 0.12 * np.sin(fase)
                elif tipo == "circulo":
                    dx = 0.10 * np.cos(fase)
                    dy = 0.10 * np.sin(fase)
                else:
                    dx = 0.06 * np.sin(fase * 2.7 + j)
                    dy = 0.06 * np.cos(fase * 3.1 + j)
            f[j * 3] = base_x + dx + rng.normal(0, ruido)
            f[j * 3 + 1] = base_y + dy + rng.normal(0, ruido)
            f[j * 3 + 2] = rng.normal(0, ruido)
        salida.append(f)
    return np.stack(salida)


def principal():
    with tempfile.TemporaryDirectory() as tmp:
        plantillas = PlantillasUsuario(Path(tmp) / "senas.json")
        for tipo in ("arriba", "derecha", "circulo"):
            for rep in range(3):
                plantillas.agregar(tipo, secuencia(tipo, ruido=0.006, semilla=rep))
        print("plantillas:", plantillas.listar())

        aciertos = 0
        total = 0
        for tipo in ("arriba", "derecha", "circulo"):
            for rep in range(2):
                consulta = normalizar_secuencia(
                    secuencia(tipo, ruido=0.012, semilla=10 + rep), largo=24, escalar=True
                )
                r = plantillas.reconocer(consulta)
                total += 1
                ok = bool(r and r["palabra"] == tipo)
                aciertos += ok
                print(
                    f"consulta {tipo:8s} rep{rep} -> "
                    f"{r['palabra'] if r else None:8s} "
                    f"dist={r['distancia'] if r else '—'} "
                    f"conf={r['confianza'] if r else '—'} {'OK' if ok else 'FALLO'}"
                )
        consulta = normalizar_secuencia(
            secuencia("otra", ruido=0.012, semilla=99), largo=24, escalar=True
        )
        r = plantillas.reconocer(consulta)
        print("consulta desconocida ->", r)
        print(f"aciertos: {aciertos}/{total}")


if __name__ == "__main__":
    principal()
