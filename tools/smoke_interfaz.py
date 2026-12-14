"""Prueba de extremo a extremo de la interfaz con Chrome y videos reales.

Abre la página, pasa videos por el mismo camino que la cámara (MediaPipe del
navegador → WebSocket → modelo) y guarda capturas en reports/capturas_ui/.

    python tools/smoke_interfaz.py --base http://127.0.0.1:7861 --video hello=data/...mp4
"""
import argparse
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

RAIZ = Path(__file__).resolve().parent.parent
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"


def principal():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:7861")
    ap.add_argument("--video", action="append", default=[], help="id=ruta")
    a = ap.parse_args()
    capturas = RAIZ / "reports" / "capturas_ui"
    capturas.mkdir(parents=True, exist_ok=True)
    errores, bien = [], 0
    with sync_playwright() as p:
        nav = p.chromium.launch(executable_path=CHROME, headless=True, args=[
            "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream", "--autoplay-policy=no-user-gesture-required"])
        ctx = nav.new_context(viewport={"width": 1280, "height": 900}, permissions=["camera"])
        pag = ctx.new_page()
        pag.on("pageerror", lambda e: errores.append(str(e)))
        pag.on("console", lambda m: errores.append(m.text) if m.type == "error" and "TensorFlow" not in m.text and not m.text.startswith(("W0", "I0", "INFO")) else None)
        pag.goto(a.base + "/?prueba=1", wait_until="domcontentloaded")
        pag.wait_for_function("window.__asl && __asl.listo", timeout=90000)
        pag.wait_for_function("document.querySelectorAll('#lista li').length > 100", timeout=30000)
        for modo in ("letras", "palabras", "oraciones"):
            pag.click(f".modos button[data-modo={modo}]")
            visibles = pag.evaluate("[...document.querySelectorAll('.vista')].filter(v => !v.hidden).map(v => v.id)")
            assert len(visibles) == 1 and visibles[0].lower().endswith(modo), visibles
            pag.screenshot(path=str(capturas / f"{modo}.png"))
        pag.click(".modos button[data-modo=palabras]")
        pag.click("#btnCamara")
        pag.wait_for_function("__asl.activa && __asl.n > 5", timeout=90000)
        print("cámara simulada: cuadros enviados; ms por cuadro:", round(pag.evaluate("__asl.ms"), 1))
        pag.click("#btnDetener")
        pag.evaluate("document.getElementById('dVideo').open = true")
        for v in a.video:
            espera, ruta = v.split("=", 1)
            pag.evaluate("__asl.recibidos.length = 0")
            pag.set_input_files("#archivo", str((RAIZ / ruta).resolve()))
            pag.wait_for_function("__asl.activa", timeout=60000)
            pag.wait_for_function("document.getElementById('video').ended", timeout=60000)
            pag.wait_for_timeout(900)
            pag.click("#btnDetener")
            pag.wait_for_timeout(200)
            r = pag.evaluate("__asl.recibidos.filter(m => m.tipo === 'palabra' || m.tipo === 'duda')")
            hip = pag.evaluate("__asl.recibidos.filter(m => m.tipo === 'hipotesis').length")
            dicho = [m["sena"]["id"] + f" {m['sena']['prob']:.2f}" if m["tipo"] == "palabra" else "duda:" + "/".join(o["id"] for o in m["otras"][:3]) for m in r]
            bien += any(m["tipo"] == "palabra" and m["sena"]["id"] == espera for m in r)
            print(f"{espera:12s} -> {dicho} (hipótesis {hip}, cuadros {pag.evaluate('__asl.n')}, {pag.evaluate('__asl.ms'):.0f} ms)")
        movil = nav.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2, is_mobile=True, has_touch=True).new_page()
        movil.goto(a.base + "/", wait_until="domcontentloaded")
        movil.wait_for_selector("#conexion.ok", timeout=60000)
        movil.screenshot(path=str(capturas / "movil.png"), full_page=True)
        ancho = movil.evaluate("document.documentElement.scrollWidth")
        assert ancho <= 390, f"desborde horizontal en móvil: {ancho}"
        nav.close()
    if a.video:
        print(f"reconocidas {bien}/{len(a.video)}")
    print("errores de consola:", len(errores), *errores[:5], sep="\n ")
    sys.exit(1 if errores else 0)


if __name__ == "__main__":
    principal()
