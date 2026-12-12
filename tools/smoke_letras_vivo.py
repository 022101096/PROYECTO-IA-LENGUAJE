"""Prueba end-to-end del deletreo en vivo inyectando manos reales del dataset.

Verifica en un navegador real (cámara simulada) que el flujo de letras por
landmarks funciona: votación, aceptación, no duplicar la misma letra y cierre de
palabra al separar la mano.
"""
import json
import os
from pathlib import Path

from playwright.sync_api import sync_playwright

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
BASE = os.environ.get("ASL_BASE", "http://127.0.0.1:7861")
RAIZ = Path(__file__).resolve().parent.parent
DATOS = RAIZ / "reports" / "letras_landmarks_full2.json"


def cargar_letras():
    datos = json.loads(DATOS.read_text(encoding="utf-8"))
    letras = {}
    for d in datos:
        if d.get("split") == "test" and d["clase"] not in letras:
            letras[d["clase"]] = d["landmarks"]
    return letras


def main():
    letras = cargar_letras()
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

        pagina.goto(BASE + "/?devtest=1", wait_until="domcontentloaded", timeout=120000)
        pagina.wait_for_function(
            "document.getElementById('txtManos') && "
            "document.getElementById('txtManos').textContent.includes('listo')",
            timeout=120000,
        )
        pagina.click("#btnCamara")
        pagina.wait_for_timeout(2500)
        pagina.click("#tabDeletreo")

        aspecto = pagina.evaluate(
            "document.getElementById('video').videoWidth / document.getElementById('video').videoHeight"
        )
        print("aspecto del video:", round(aspecto, 3))

        def pre_corregir(landmarks):
            return [[p[0] / aspecto, p[1], p[2]] for p in landmarks]

        # Instala un landmarker falso que devuelve la mano indicada en window.__fakeLM.
        pagina.evaluate(
            """() => {
                window.__asl.landmarker = {
                    detectForVideo: () => {
                        const lm = window.__fakeLM;
                        if (!lm) return { landmarks: [], handednesses: [] };
                        return {
                            landmarks: [lm.map(p => ({ x: p[0], y: p[1], z: p[2] }))],
                            handednesses: [[{ categoryName: 'Right' }]],
                        };
                    },
                };
            }"""
        )

        def inyectar(letra):
            pagina.evaluate(
                "(lm) => { window.__fakeLM = lm; }", pre_corregir(letras[letra])
            )

        def soltar():
            pagina.evaluate("() => { window.__fakeLM = null; }")

        def actual():
            return pagina.locator("#actual").inner_text().replace(" ", "").upper()

        inyectar("A")
        pagina.wait_for_function(
            "() => document.getElementById('actual').textContent.replace(/\\s/g,'').toUpperCase().includes('A')",
            timeout=15000,
        )
        print("letra A aceptada:", actual())

        # Mantener A no debe duplicarla.
        pagina.wait_for_timeout(2600)
        texto = actual()
        print("tras mantener A:", texto)
        assert texto.count("A") == 1, f"A se duplicó: {texto!r}"

        inyectar("B")
        pagina.wait_for_function(
            "() => document.getElementById('actual').textContent.replace(/\\s/g,'').toUpperCase().includes('AB')",
            timeout=15000,
        )
        print("letras encadenadas A+B:", actual())

        soltar()
        pagina.wait_for_function(
            "() => document.getElementById('actual').textContent.trim() === ''",
            timeout=15000,
        )
        oracion = pagina.locator("#oracion").inner_text().strip()
        print("oración tras separar la mano:", oracion)
        assert oracion and oracion != "…", "La palabra no se agregó a la oración"

        navegador.close()

    print("\nErrores de consola:")
    for error in errores:
        print(" -", error)
    print("Total errores:", len(errores))


if __name__ == "__main__":
    main()
