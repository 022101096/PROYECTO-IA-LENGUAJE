"""Prueba el frontend con Chrome real (modo headless) y extrae landmarks de muestra."""
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
BASE = "http://127.0.0.1:7861"
RAIZ = Path(__file__).resolve().parent.parent
SALIDA = RAIZ / "reports" / "landmarks_prueba.json"

MUESTRAS = [
    ("A", "A2601.jpg"),
    ("B", "B2601.jpg"),
    ("C", "C2601.jpg"),
    ("L", "L2601.jpg"),
    ("Y", "Y2601.jpg"),
    ("V", "V2601.jpg"),
]


def main():
    resultados = {}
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
        pagina.on("console", lambda m: errores.append(f"{m.type}: {m.text}") if m.type == "error" else None)
        pagina.on("pageerror", lambda e: errores.append(f"pageerror: {e}"))

        pagina.goto(BASE + "/", wait_until="domcontentloaded", timeout=120000)
        pagina.wait_for_function(
            "document.getElementById('txtManos') && "
            "(document.getElementById('txtManos').textContent.includes('listo') || "
            " document.getElementById('txtManos').textContent.includes('no disponible'))",
            timeout=120000,
        )
        print("Manos:", pagina.locator("#txtManos").inner_text())
        pagina.click("#btnCamara")
        pagina.wait_for_timeout(4000)
        print("Cámara:", pagina.locator("#txtCamara").inner_text())
        print("videoWidth:", pagina.evaluate("document.getElementById('video').videoWidth"))
        pagina.screenshot(path=str(RAIZ / "capturas_vivo.png"), full_page=True)

        for clase, archivo in MUESTRAS:
            print(f"Extrayendo {clase} ({archivo})…")
            pagina.goto(f"{BASE}/dev/landmarks?clase={clase}&archivo={archivo}", timeout=120000)
            pagina.wait_for_function("window.__listo === true", timeout=180000)
            datos = pagina.evaluate("window.__resultado || null")
            error = pagina.evaluate("window.__error || null")
            if error:
                print("  error:", error)
                errores.append(f"landmarks {clase}: {error}")
            elif datos and datos["landmarks"]:
                resultados[clase] = datos
                print("  manos:", len(datos["landmarks"]), "handedness:", datos["handednesses"])
            else:
                print("  sin mano detectada")

        navegador.close()

    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    SALIDA.write_text(json.dumps(resultados, ensure_ascii=False), encoding="utf-8")
    print(f"Guardado {SALIDA} con {len(resultados)} muestras")
    if errores:
        print("Errores de consola:")
        for error in errores[:20]:
            print(" -", error)


if __name__ == "__main__":
    main()
