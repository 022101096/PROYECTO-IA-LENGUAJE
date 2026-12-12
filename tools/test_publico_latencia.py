"""Mide la latencia real (incluida la red) del reconocimiento personal vía el enlace público."""
import json
import sys
import time
import urllib.request

import numpy as np

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:7861"


def post(path, obj, timeout=180):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(obj).encode(),
        headers={"Content-Type": "application/json"},
    )
    inicio = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        datos = json.loads(r.read())
    return datos, (time.perf_counter() - inicio) * 1000


def secuencia(tipo, n=36, ruido=0.0, semilla=0):
    rng = np.random.default_rng(semilla)
    puntas = (4, 8, 12, 16, 20)
    salida = []
    for t in range(n):
        f = np.zeros(126, dtype=np.float32)
        fase = 2 * np.pi * t / 18
        for j in range(21):
            dx = dy = 0.0
            if j in puntas:
                if tipo == "comer":
                    dy = 0.13 * np.sin(fase)
                else:
                    dx = 0.13 * np.sin(fase)
            f[j * 3] = 0.4 + 0.02 * j + dx + rng.normal(0, ruido)
            f[j * 3 + 1] = 0.5 + 0.01 * j + dy + rng.normal(0, ruido)
            f[j * 3 + 2] = rng.normal(0, ruido)
        salida.append(f.tolist())
    return salida


def main():
    print("servidor:", BASE)
    for palabra, tipo in (("comer", "comer"), ("beber", "beber")):
        for rep in range(5):
            datos, ms = post("/api/ensenar", {"palabra": palabra, "seq": secuencia(tipo, ruido=0.006, semilla=rep)})
            print(f"ensenar {palabra} rep{rep}: {datos.get('ejemplos')} ejemplos · {ms:.0f} ms")
    for palabra, tipo in (("comer", "comer"), ("beber", "beber")):
        datos, ms = post("/api/palabra", {"seq": secuencia(tipo, ruido=0.012, semilla=50)})
        print(
            f"reconocer {palabra}: -> {datos.get('palabra')} "
            f"origen={datos.get('origen')} conf={datos.get('confianza')} "
            f"servidor={datos.get('ms')} ms · red+total={ms:.0f} ms"
        )
    for palabra in ("comer", "beber"):
        datos, _ = post("/api/olvidar", {"texto": palabra})
    print("plantillas tras limpiar:", datos.get("palabras"))


if __name__ == "__main__":
    main()
