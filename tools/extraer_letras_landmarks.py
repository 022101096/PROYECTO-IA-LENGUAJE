"""Extrae landmarks de imágenes crudas del dataset usando MediaPipe en Chrome.

Requiere el servidor con ASL_DEV=1 en http://127.0.0.1:7861.
"""
import argparse
import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlencode

from playwright.sync_api import sync_playwright

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
BASE = "http://127.0.0.1:7861"
RAIZ = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clases", default="S,T,X,M,K,Y")
    ap.add_argument("--train", type=int, default=30)
    ap.add_argument("--test", type=int, default=20)
    ap.add_argument("--salida", default="reports/letras_landmarks.json")
    args = ap.parse_args()

    url = f"{BASE}/dev/raw_landmarks?" + urlencode(
        {"clases": args.clases, "n_train": args.train, "n_test": args.test}
    )
    with sync_playwright() as p:
        navegador = p.chromium.launch(executable_path=CHROME, headless=True, args=["--no-sandbox"])
        pagina = navegador.new_page()
        pagina.goto(url, timeout=180000)
        pagina.wait_for_function("window.__listo === true", timeout=1800000)
        datos = pagina.evaluate("window.__resultado || []")
        error = pagina.evaluate("window.__error || null")
        navegador.close()
    if error:
        print("error navegador:", error)
    salida = RAIZ / args.salida
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(json.dumps(datos, ensure_ascii=False), encoding="utf-8")
    conteo = Counter((d["clase"], d["split"]) for d in datos)
    print(f"guardado {salida} con {len(datos)} muestras")
    for clase in [c.strip() for c in args.clases.split(",") if c.strip()]:
        print(f"  {clase:5s} train={conteo.get((clase, 'train'), 0):3d} test={conteo.get((clase, 'test'), 0):3d}")


if __name__ == "__main__":
    main()
