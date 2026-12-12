"""Extrae landmarks A-Z con Chrome headless y evalúa el modelo de palabras."""
import json
import sys
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from src.palabras import normalizar_secuencia  # noqa: E402

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
BASE = "http://127.0.0.1:7861"
SALIDA = RAIZ / "reports" / "landmarks_az.json"


def extraer():
    with sync_playwright() as p:
        navegador = p.chromium.launch(executable_path=CHROME, headless=True, args=["--no-sandbox"])
        pagina = navegador.new_page()
        pagina.goto(BASE + "/dev/landmarks_multi", timeout=180000)
        pagina.wait_for_function("window.__listo === true", timeout=300000)
        datos = pagina.evaluate("window.__resultado || {}")
        error = pagina.evaluate("window.__error || null")
        navegador.close()
    if error:
        print("error navegador:", error)
    SALIDA.write_text(json.dumps(datos, ensure_ascii=False), encoding="utf-8")
    return datos


def principal():
    from src.palabras import RedPalabras

    datos = json.loads(SALIDA.read_text(encoding="utf-8")) if SALIDA.exists() else extraer()
    if not datos:
        datos = extraer()
    modelo = RedPalabras().cargar()
    aciertos = 0
    total = 0
    print(f"{'clase':5s} {'mano':6s} {'pred':10s} {'conf':>6s}  top3")
    for clase, dato in datos.items():
        v = np.zeros(126, dtype=np.float32)
        mano = "?"
        for puntos, etiquetas in zip(dato["landmarks"], dato["handednesses"]):
            etiqueta = etiquetas[0] if etiquetas else "Left"
            mano = etiqueta
            destino = v[:63] if etiqueta.lower().startswith("left") else v[63:]
            destino[:] = np.asarray(puntos, dtype=np.float32).reshape(-1)
        secuencia = normalizar_secuencia(np.repeat(v[None, :], 30, axis=0))
        p, orden = modelo.predecir(secuencia, top=5)
        top = [(modelo.clases[int(i)], round(float(p[int(i)]), 3)) for i in orden]
        total += 1
        aciertos += top[0][0] == clase
        print(f"{clase:5s} {mano:6s} {top[0][0]:10s} {top[0][1]:6.3f}  {top}")
    print(f"\nExactitud A-Z (solo muestras detectadas): {aciertos}/{total} = {aciertos / max(total, 1):.1%}")


if __name__ == "__main__":
    principal()
