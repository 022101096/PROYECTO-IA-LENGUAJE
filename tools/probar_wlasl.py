"""Valida el modelo de 77 signos con videos reales de WLASL (vía MediaPipe Web)."""
import collections
import json
import sys
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from src.palabras import RedPalabras, normalizar_secuencia  # noqa: E402

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
BASE = "http://127.0.0.1:7861"
SALIDA = RAIZ / "reports" / "wlasl_landmarks.json"


def extraer():
    with sync_playwright() as p:
        navegador = p.chromium.launch(executable_path=CHROME, headless=True, args=["--no-sandbox"])
        pagina = navegador.new_page()
        pagina.goto(BASE + "/dev/video_landmarks_multi", timeout=180000)
        pagina.wait_for_function("window.__listo === true", timeout=900000)
        datos = pagina.evaluate("window.__resultado || []")
        error = pagina.evaluate("window.__error || null")
        navegador.close()
    if error:
        print("error navegador:", error)
    SALIDA.write_text(json.dumps(datos, ensure_ascii=False), encoding="utf-8")
    return datos


def construir(frames, invertir=False):
    out = []
    for frame in frames:
        v = np.asarray(frame["v"], dtype=np.float32)
        if invertir:
            v = np.concatenate([v[63:], v[:63]])
        out.append(v)
    return np.stack(out)


def evaluar(videos, escalar, invertir):
    modelo = RedPalabras().cargar()
    aciertos = 0
    total = 0
    detalles = []
    for video in videos:
        frames = video.get("frames") or []
        if len(frames) < 12:
            continue
        seq = construir(frames, invertir)
        # ventana central de 30 cuadros
        centro = len(seq) // 2
        inicio = max(0, min(len(seq) - 30, centro - 15))
        ventana = seq[inicio:inicio + 30]
        normalizada = normalizar_secuencia(ventana, escalar=escalar)
        p, orden = modelo.predecir(normalizada, top=5)
        pred = modelo.clases[int(orden[0])]
        top = [(modelo.clases[int(i)], round(float(p[int(i)]), 3)) for i in orden]
        total += 1
        aciertos += pred == video["label"]
        detalles.append((video["label"], pred, top[0][1]))
    print(f"escalar={escalar} invertir={invertir}: {aciertos}/{total} = {aciertos / max(total, 1):.1%}")
    for etiqueta, pred, conf in detalles:
        print(f"  {etiqueta:8s} -> {pred:12s} {conf:.3f}")
    return aciertos, total


def principal():
    videos = json.loads(SALIDA.read_text(encoding="utf-8")) if SALIDA.exists() else extraer()
    if not videos:
        videos = extraer()
    print("videos:", len(videos), "con frames:", sum(1 for v in videos if v.get("frames")))
    for escalar in (False, True):
        for invertir in (False, True):
            evaluar(videos, escalar, invertir)


if __name__ == "__main__":
    principal()
