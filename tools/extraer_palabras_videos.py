"""Extrae los 21 puntos de las manos de los videos de WLASL usando MediaPipe Web.

MediaPipe no se puede instalar en este Windows (bloqueado por la política de
Control de aplicaciones), pero sí funciona dentro de Chrome. Este script:

1. Levanta un servidor HTTP mínimo que sirve los videos y el modelo de MediaPipe.
2. Abre una página con Playwright/Chrome que procesa los videos en modo IMAGEN
   (más estable que VIDEO para videos cortos con cortes).
3. Guarda los landmarks en un JSON, por lotes y con reanudación.

Uso:
    python tools/extraer_palabras_videos.py
    python tools/extraer_palabras_videos.py --cuadros 32 --lote 8
    python tools/extraer_palabras_videos.py --limite 20

Salida: reports/wlasl_landmarks_v2.json
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import re
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

RAIZ = Path(__file__).resolve().parent.parent
VIDEOS = RAIZ / "data" / "wlasl_videos"
SALIDA = RAIZ / "reports" / "wlasl_landmarks_v2.json"
TAREA = RAIZ / "models" / "hand_landmarker.task"

# La página se rellena con los items del lote actual y el número de cuadros.
PAGINA = r"""<!doctype html>
<html lang="es">
<head><meta charset="utf-8"><title>Extracción de landmarks</title></head>
<body style="background:#111;color:#eee;font-family:sans-serif">
<p id="estado">Cargando MediaPipe…</p>
<video id="video" muted playsinline preload="auto" style="max-width:320px"></video>
<script type="module">
const items = __ITEMS__;
const CUADROS = __CUADROS__;
const estado = document.getElementById("estado");
const video = document.getElementById("video");
const salida = [];

function esperar(ms) { return new Promise((r) => setTimeout(r, ms)); }

async function cargar(url) {
  video.src = url;
  video.load();
  await new Promise((ok, mal) => {
    let hecho = false;
    const listo = () => { if (!hecho) { hecho = true; ok(); } };
    video.onloadeddata = () => {
      const revisar = () => {
        if (video.videoWidth > 0 && video.videoHeight > 0) listo();
        else setTimeout(revisar, 80);
      };
      revisar();
    };
    video.onerror = () => { if (!hecho) { hecho = true; mal(new Error("video ilegible")); } };
    setTimeout(() => { if (!hecho) { hecho = true; mal(new Error("tiempo de carga agotado")); } }, 20000);
  });
}

async function buscar(t) {
  await new Promise((ok, mal) => {
    let hecho = false;
    const listo = () => { if (!hecho) { hecho = true; video.removeEventListener("seeked", listo); ok(); } };
    video.addEventListener("seeked", listo);
    try { video.currentTime = t; } catch (e) { listo(); }
    setTimeout(() => { if (!hecho) { hecho = true; video.removeEventListener("seeked", listo); ok(); } }, 1200);
  });
}

function vector(resultado, w, h) {
  const izq = new Array(63).fill(0);
  const der = new Array(63).fill(0);
  const aspecto = h > 0 ? w / h : 1;
  (resultado.landmarks || []).forEach((puntos, i) => {
    const etiqueta = (resultado.handednesses?.[i]?.[0]?.categoryName || "Right").toLowerCase();
    const destino = etiqueta.startsWith("left") ? izq : der;
    puntos.forEach((p, j) => {
      destino[j * 3] = p.x * aspecto;
      destino[j * 3 + 1] = p.y;
      destino[j * 3 + 2] = p.z * aspecto;
    });
  });
  return { v: izq.concat(der), manos: (resultado.landmarks || []).length };
}

try {
  const tarea = await import("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs");
  const vision = await tarea.FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
  let detector = await tarea.HandLandmarker.createFromOptions(vision, {
    baseOptions: { modelAssetPath: "/task", delegate: "CPU" },
    runningMode: "IMAGE",
    numHands: 2,
    minHandDetectionConfidence: 0.25,
    minHandPresenceConfidence: 0.25,
  });
  async function recrear() {
    try { await detector.close(); } catch (e) { /* ignorar */ }
    detector = await tarea.HandLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: "/task", delegate: "CPU" },
      runningMode: "IMAGE",
      numHands: 2,
      minHandDetectionConfidence: 0.20,
      minHandPresenceConfidence: 0.20,
    });
  }

  for (let i = 0; i < items.length; i += 1) {
    const item = items[i];
    estado.textContent = `Procesando ${i + 1}/${items.length}: ${item.label}/${item.archivo}`;
    const registro = { label: item.label, archivo: item.archivo, frames: [] };
    try {
      await cargar(item.url);
      const w = video.videoWidth || item.width || 320;
      const h = video.videoHeight || item.height || 240;
      const duracion = Number(video.duration) || 2.5;
      const inicio = Math.min(duracion * 0.06, 0.4);
      const fin = Math.max(inicio + 0.2, duracion * 0.94);
      for (let k = 0; k < CUADROS; k += 1) {
        const t = inicio + ((fin - inicio) * k) / Math.max(CUADROS - 1, 1);
        await buscar(Math.min(t, duracion - 0.02));
        let resultado = null;
        for (let intento = 0; intento < 2; intento += 1) {
          try { resultado = detector.detect(video); break; }
          catch (error) {
            if (intento === 0) { await recrear(); await esperar(120); }
          }
        }
        registro.frames.push(resultado ? vector(resultado, w, h) : { v: new Array(126).fill(0), manos: 0 });
      }
      registro.ancho = w; registro.alto = h; registro.duracion = duracion;
    } catch (error) {
      registro.error = String(error);
    }
    salida.push(registro);
  }
  estado.textContent = "Listo";
} catch (error) {
  window.__error = String(error);
  estado.textContent = "Error: " + error;
}
window.__resultado = salida;
window.__listo = true;
</script>
</body></html>"""


def _puerto_libre(inicio: int) -> int:
    for puerto in range(inicio, inicio + 40):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", puerto)) != 0:
                return puerto
    raise RuntimeError("No hay puerto libre")


class Estado:
    items: list[dict] = []
    cuadros: int = 32


class Manejador(BaseHTTPRequestHandler):
    def log_message(self, formato, *args):  # silencio
        pass

    def _enviar(self, codigo, tipo, datos: bytes, extra=None):
        self.send_response(codigo)
        self.send_header("Content-Type", tipo)
        self.send_header("Content-Length", str(len(datos)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        for clave, valor in (extra or {}).items():
            self.send_header(clave, valor)
        self.end_headers()
        self.wfile.write(datos)

    def do_GET(self):
        ruta = unquote(urlparse(self.path).path)
        if ruta in ("/", "/index.html"):
            html = PAGINA.replace("__ITEMS__", json.dumps(Estado.items)).replace(
                "__CUADROS__", str(Estado.cuadros)
            )
            self._enviar(200, "text/html; charset=utf-8", html.encode("utf-8"))
            return
        if ruta == "/task":
            if not TAREA.exists():
                self._enviar(404, "text/plain", b"falta hand_landmarker.task")
                return
            self._enviar(200, "application/octet-stream", TAREA.read_bytes())
            return
        if ruta.startswith("/v/"):
            partes = ruta[3:].split("/")
            if len(partes) != 2 or not re.fullmatch(r"[a-z_]+", partes[0]):
                self._enviar(400, "text/plain", b"ruta no valida")
                return
            archivo = VIDEOS / partes[0] / partes[1]
            if not archivo.exists() or archivo.suffix.lower() != ".mp4":
                self._enviar(404, "text/plain", b"no encontrado")
                return
            datos = archivo.read_bytes()
            tipo = mimetypes.guess_type(archivo.name)[0] or "video/mp4"
            # Soporte de Range: necesario para que el navegador pueda buscar (seek).
            rango = self.headers.get("Range")
            if rango and rango.startswith("bytes="):
                try:
                    desde, _, hasta = rango[6:].partition("-")
                    ini = int(desde) if desde else 0
                    fin = int(hasta) if hasta else len(datos) - 1
                    fin = min(fin, len(datos) - 1)
                    trozo = datos[ini:fin + 1]
                    self._enviar(
                        206, tipo, trozo,
                        {"Content-Range": f"bytes {ini}-{fin}/{len(datos)}",
                         "Accept-Ranges": "bytes"},
                    )
                    return
                except ValueError:
                    pass
            self._enviar(200, tipo, datos, {"Accept-Ranges": "bytes"})
            return
        self._enviar(404, "text/plain", b"no encontrado")


def _items(videos: Path) -> list[dict]:
    salida = []
    for etiqueta in sorted(p for p in videos.iterdir() if p.is_dir()):
        for archivo in sorted(etiqueta.glob("*.mp4")):
            salida.append(
                {
                    "label": etiqueta.name,
                    "archivo": archivo.name,
                    "url": f"/v/{etiqueta.name}/{archivo.name}",
                }
            )
    return salida


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default=str(VIDEOS))
    ap.add_argument("--salida", default=str(SALIDA))
    ap.add_argument("--cuadros", type=int, default=32)
    ap.add_argument("--lote", type=int, default=8)
    ap.add_argument("--limite", type=int, default=0)
    ap.add_argument("--puerto", type=int, default=7998)
    args = ap.parse_args()

    videos = Path(args.videos)
    salida = Path(args.salida)
    items = _items(videos)
    if args.limite:
        items = items[: args.limite]
    print("videos encontrados:", len(items))

    existentes = {}
    if salida.exists():
        try:
            datos = json.loads(salida.read_text(encoding="utf-8"))
            for registro in datos:
                if registro.get("frames") and not registro.get("error"):
                    existentes[f"{registro['label']}/{registro['archivo']}"] = registro
        except Exception:
            existentes = {}
    pendientes = [i for i in items if f"{i['label']}/{i['archivo']}" not in existentes]
    print("ya extraídos:", len(existentes), "· pendientes:", len(pendientes))
    if not pendientes:
        print("nada por hacer.")
        return

    puerto = _puerto_libre(args.puerto)
    servidor = ThreadingHTTPServer(("127.0.0.1", puerto), Manejador)
    threading.Thread(target=servidor.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{puerto}"
    print("servidor local:", base)

    from playwright.sync_api import sync_playwright

    chrome = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
    resultados = dict(existentes)
    inicio_total = time.time()
    with sync_playwright() as p:
        navegador = p.chromium.launch(
            executable_path=chrome if Path(chrome).exists() else None,
            headless=True,
            args=[
                "--no-sandbox",
                "--autoplay-policy=no-user-gesture-required",
                "--use-fake-ui-for-media-stream",
                "--disable-dev-shm-usage",
            ],
        )
        pagina = navegador.new_page()
        pagina.on("pageerror", lambda e: print("pageerror:", str(e)[:200]))
        for pos in range(0, len(pendientes), args.lote):
            lote = pendientes[pos:pos + args.lote]
            Estado.items = lote
            Estado.cuadros = args.cuadros
            t0 = time.time()
            try:
                pagina.goto(base + "/", timeout=120000)
                pagina.wait_for_function("window.__listo === true", timeout=900000)
                datos = pagina.evaluate("window.__resultado || []")
            except Exception as exc:
                print("  ! lote fallido:", exc)
                continue
            for registro in datos:
                clave = f"{registro['label']}/{registro['archivo']}"
                if registro.get("frames") and not registro.get("error"):
                    resultados[clave] = registro
            salida.parent.mkdir(parents=True, exist_ok=True)
            salida.write_text(
                json.dumps(list(resultados.values()), ensure_ascii=False), encoding="utf-8"
            )
            hechos = len(resultados)
            print(
                f"lote {pos + 1}-{pos + len(lote)}/{len(pendientes)}: "
                f"{sum(1 for r in datos if r.get('frames'))}/{len(lote)} ok "
                f"({time.time() - t0:.1f} s) · total {hechos}/{len(items)}"
            )
        navegador.close()
    servidor.shutdown()

    total = len(resultados)
    con_manos = sum(
        1 for r in resultados.values() if any(f.get("manos") for f in r.get("frames", []))
    )
    print(f"\nlisto: {con_manos}/{total} videos con alguna mano")
    print(f"tiempo: {(time.time() - inicio_total) / 60:.1f} min")
    print("salida:", salida)


if __name__ == "__main__":
    main()
