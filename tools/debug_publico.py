"""Depura la carga del frontend público capturando consola y red."""
import sys
import time

from playwright.sync_api import sync_playwright

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
URL = sys.argv[1] if len(sys.argv) > 1 else "https://ef36c53bde42b0.app.lhr.life"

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
    pagina.on("console", lambda m: print("console:", m.type, m.text[:300]))
    pagina.on("pageerror", lambda e: print("pageerror:", e))
    pagina.on("requestfailed", lambda r: print("requestfailed:", r.url[:160], r.failure))
    respuesta = pagina.goto(URL + "/", wait_until="domcontentloaded", timeout=120000)
    print("goto:", respuesta.status if respuesta else None)
    for i in range(12):
        time.sleep(5)
        try:
            manos = pagina.locator("#txtManos").inner_text()
            modelo = pagina.locator("#txtModelo").inner_text()
            camara = pagina.locator("#txtCamara").inner_text()
        except Exception as exc:
            manos = f"error {exc}"
            modelo = camara = "?"
        print(f"{i*5:3d}s | {camara} | {manos} | {modelo}")
        if "listo" in manos or "no disponible" in manos:
            break
    pagina.screenshot(path="captura_publica.png", full_page=True)
    navegador.close()
