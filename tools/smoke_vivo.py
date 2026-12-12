"""Prueba de humo del frontend con Chrome headless (cámara simulada)."""
import os
from pathlib import Path

from playwright.sync_api import sync_playwright

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
BASE = os.environ.get("ASL_BASE", "http://127.0.0.1:7861")
RAIZ = Path(__file__).resolve().parent.parent


def main():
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
            "(document.getElementById('txtManos').textContent.includes('listo') || "
            " document.getElementById('txtManos').textContent.includes('no disponible'))",
            timeout=120000,
        )
        print("Manos:", pagina.locator("#txtManos").inner_text())
        print("Modelo:", pagina.locator("#txtModelo").inner_text())

        # La interfaz debe tener los controles nuevos.
        for selector in ["#listaPalabras", "#btnEntrenarLista", "#estadoLista", "#chkModelo"]:
            assert pagina.locator(selector).count() == 1, f"Falta {selector}"
        print("Controles nuevos: OK")

        pagina.click("#btnCamara")
        pagina.wait_for_timeout(4000)
        print("Cámara:", pagina.locator("#txtCamara").inner_text())
        print("videoWidth:", pagina.evaluate("document.getElementById('video').videoWidth"))
        pagina.screenshot(path=str(RAIZ / "capturas_vivo.png"), full_page=True)

        # Cambio de pestañas.
        pagina.click("#tabDeletreo")
        assert pagina.locator("#panelDeletreo").is_visible()
        assert not pagina.locator("#panelSenas").is_visible()
        pagina.click("#tabSenas")
        assert pagina.locator("#panelSenas").is_visible()
        print("Pestañas: OK")

        # Entrenamiento rápido vacío: debe avisar sin romperse.
        pagina.fill("#listaPalabras", "")
        pagina.click("#btnEntrenarLista")
        pagina.wait_for_timeout(400)
        registro = pagina.locator("#registro").inner_text()
        assert "Escribe al menos una palabra" in registro, registro[:400]
        print("Entrenamiento rápido (validación): OK")

        # Lista con palabras debe iniciar la cuenta regresiva (se cancela al recargar).
        pagina.fill("#listaPalabras", "comer, beber")
        pagina.click("#btnEntrenarLista")
        pagina.wait_for_timeout(1200)
        assert pagina.locator("#cuenta").evaluate("e => e.classList.contains('activa')") or \
            "comer" in pagina.locator("#registro").inner_text().lower()
        print("Entrenamiento rápido (inicio): OK")

        navegador.close()

    print("\nErrores de consola:")
    for error in errores:
        print(" -", error)
    print("Total errores:", len(errores))


if __name__ == "__main__":
    main()
