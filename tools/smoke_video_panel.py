"""Prueba el panel «Probar con un video» con clips reales de WLASL.

Uso:
    python tools/smoke_video_panel.py
    python tools/smoke_video_panel.py --video data/wlasl_videos/hello/27172.mp4
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from playwright.sync_api import sync_playwright

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
BASE = os.environ.get("ASL_BASE", "http://127.0.0.1:7861")
RAIZ = Path(__file__).resolve().parent.parent


def principal():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="data/wlasl_videos/hello/27172.mp4")
    ap.add_argument("--esperado", default="hola")
    ap.add_argument(
        "--rechazar",
        action="store_true",
        help="El clip debe ser rechazado (palabra fuera del vocabulario).",
    )
    args = ap.parse_args()
    video = (RAIZ / args.video).resolve()
    if not video.exists():
        raise SystemExit(f"No existe {video}")

    errores = []
    with sync_playwright() as p:
        navegador = p.chromium.launch(
            executable_path=CHROME,
            headless=True,
            args=[
                "--no-sandbox",
                "--use-fake-ui-for-media-stream",
                "--use-fake-device-for-media-stream",
            ],
        )
        contexto = navegador.new_context(permissions=["camera"])
        pagina = contexto.new_page()
        pagina.on(
            "console",
            lambda m: errores.append(f"{m.type}: {m.text}")
            if m.type == "error" and "TensorFlow Lite" not in m.text
            else None,
        )
        pagina.on("pageerror", lambda e: errores.append(f"pageerror: {e}"))

        pagina.goto(BASE + "/", wait_until="domcontentloaded", timeout=120000)
        pagina.wait_for_function(
            "document.getElementById('txtManos') && "
            "document.getElementById('txtManos').textContent.includes('listo')",
            timeout=120000,
        )
        pagina.click("#btnCamara")
        pagina.wait_for_timeout(1500)

        pagina.set_input_files("#videoPrueba", str(video))
        pagina.wait_for_function(
            "() => { const v = document.getElementById('videoPruebaVista');"
            " return v && v.style.display !== 'none' && v.readyState >= 1; }",
            timeout=60000,
        )
        # El <video> superpuesto intercepta el puntero: se pulsa por JS.
        pagina.eval_on_selector("#btnProbarVideo", "el => el.click()")
        pagina.wait_for_function(
            "() => { const t = document.getElementById('estadoVideoPrueba').textContent;"
            " return t && (t.startsWith('Seña reconocida') || t.startsWith('Sin una seña')"
            " || t.startsWith('No se detectó') || t.startsWith('No se pudo')); }",
            timeout=180000,
        )
        estado = pagina.locator("#estadoVideoPrueba").inner_text()
        top = pagina.locator("#topVideoPrueba").inner_text()
        print("ESTADO:", estado)
        print("TOP:", " | ".join(top.splitlines()[:6]))
        if args.rechazar:
            assert "sin una seña" in estado.lower() or "no se detectó" in estado.lower(), (
                f"Se esperaba rechazo y se obtuvo: {estado}"
            )
        elif args.esperado:
            assert args.esperado.lower() in estado.lower(), (
                f"No se reconoció «{args.esperado}»: {estado}"
            )
        navegador.close()

    print("Errores de consola:", len(errores))
    for error in errores:
        print(" -", error)


if __name__ == "__main__":
    principal()
