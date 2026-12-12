import json
import time

from playwright.sync_api import sync_playwright

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
with sync_playwright() as p:
    navegador = p.chromium.launch(executable_path=CHROME, headless=True, args=["--no-sandbox"])
    pagina = navegador.new_page()
    pagina.on("console", lambda m: print("console:", m.type, m.text[:200]))
    pagina.on("pageerror", lambda e: print("pageerror:", e))
    pagina.goto("http://127.0.0.1:7861/dev/video_landmarks_multi?limite=3", timeout=120000)
    for i in range(12):
        time.sleep(5)
        print(i * 5, "s:", pagina.locator("#estado").inner_text())
        if pagina.evaluate("window.__listo === true"):
            datos = pagina.evaluate("window.__resultado")
            print("listo, videos:", len(datos), "frames:", [len(v.get("frames", [])) for v in datos])
            print("errores:", [v.get("error") for v in datos if v.get("error")])
            break
    navegador.close()
