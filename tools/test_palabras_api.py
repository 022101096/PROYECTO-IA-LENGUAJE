import json
import time
import urllib.request
from pathlib import Path

import numpy as np

BASE = "http://127.0.0.1:7861"
RAIZ = Path(__file__).resolve().parent.parent


def post(path, obj):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(obj).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read())


def secuencia(fase, n=40):
    salida = []
    for t in range(n):
        f = np.zeros(126, dtype=np.float32)
        for j in range(21):
            f[j * 3] = 0.4 + 0.15 * np.sin(t / 5 + fase) + 0.05 * np.cos(j / 3)
            f[j * 3 + 1] = 0.5 + 0.12 * np.cos(t / 7 + fase) + 0.04 * np.sin(j / 4)
            f[j * 3 + 2] = 0.01 * np.sin(t / 6 + j)
        salida.append(f.tolist())
    return salida


for palabra, fase in [("uno", 0.0), ("dos", 2.1), ("tres", 4.2)]:
    for _ in range(5):
        post("/api/ensenar", {"palabra": palabra, "seq": secuencia(fase)})
    print("enseñada", palabra)

for palabra, fase in [("uno", 0.0), ("dos", 2.1), ("tres", 4.2)]:
    inicio = time.perf_counter()
    r = post("/api/palabra", {"seq": secuencia(fase + 0.05)})
    ms = (time.perf_counter() - inicio) * 1000
    print(f"{palabra}: {r.get('palabra')} ({r.get('origen')}) conf={r.get('confianza')} "
          f"dist={r.get('distancia')} servidor={r.get('ms')} ms total={ms:.1f} ms")

datos = json.loads((RAIZ / "reports/landmarks_prueba.json").read_text(encoding="utf-8"))
if "A" in datos:
    v = np.zeros(126, dtype=np.float32)
    for puntos, etiquetas in zip(datos["A"]["landmarks"], datos["A"]["handednesses"]):
        destino = v[:63] if etiquetas[0].lower().startswith("left") else v[63:]
        destino[:] = np.asarray(puntos, dtype=np.float32).reshape(-1)
    r = post("/api/palabra", {"seq": [v.tolist()] * 30})
    print("letra A con modelo de palabras:", r.get("top", [])[:3], "->", r.get("palabra"))
