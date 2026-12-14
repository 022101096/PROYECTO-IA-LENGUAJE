"""ASL en vivo: palabras y oraciones desde la cámara del navegador.

Ejecutar:
    python app/app_vivo.py
    uvicorn app.app_vivo:app --host 0.0.0.0 --port 7861

El navegador (celular o laptop) captura la cámara, extrae los 21 puntos de cada
mano con MediaPipe WebAssembly y envía las secuencias al servidor. El servidor
combina un modelo preentrenado de 77 signos con plantillas grabadas por el
usuario (DTW) y, en el modo deletreo, con el Vision Transformer de letras.
"""
from __future__ import annotations

import base64
import binascii
import io
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src import config  # noqa: E402
from src.lenguaje import completar, sugerir, formatear_oracion  # noqa: E402
from src.palabras import MotorPalabras  # noqa: E402

ESTATICOS = Path(__file__).resolve().parent / "static"
from app.vivo_ws import motor as motor_en_vivo, rutas as rutas_en_vivo  # noqa: E402

app = FastAPI(title="ASL en vivo", docs_url=None, redoc_url=None)
app.include_router(rutas_en_vivo)


@app.on_event("startup")
def precargar():
    """Carga los modelos al arrancar para que el primer visitante no espere."""
    threading.Thread(target=motor_en_vivo, daemon=True).start()

# Las rutas de diagnóstico solo se activan con ASL_DEV=1 (por ejemplo, para
# pruebas locales). En producción quedan deshabilitadas.
MODO_DEV = os.environ.get("ASL_DEV", "0") == "1"

_motor = None
_motor_lock = threading.Lock()
_predictor = None
_predictor_lock = threading.Lock()
_predictor_iniciando = False
_predictor_ejecucion = threading.Lock()


def obtener_motor() -> MotorPalabras:
    global _motor
    with _motor_lock:
        if _motor is None:
            _motor = MotorPalabras()
        return _motor


def obtener_predictor():
    """Carga perezosa del ViT de letras (343 MB) la primera vez que se usa."""
    global _predictor
    with _predictor_lock:
        if _predictor is None:
            from src.inferencia import Predictor

            _predictor = Predictor("torch", backbone="vit", con_mano=False)
        return _predictor


class Secuencia(BaseModel):
    seq: list[list[float]] = Field(..., max_length=150)
    invertir: bool = False
    sensibilidad: float = 1.0
    usar_modelo: bool = True


class Ensenar(BaseModel):
    palabra: str = Field(..., min_length=1, max_length=40)
    seq: list[list[float]] = Field(..., max_length=150)


class Texto(BaseModel):
    texto: str = Field("", max_length=60)


class Imagen(BaseModel):
    imagen: str = Field(..., max_length=3_500_000)


class Manos(BaseModel):
    manos: list[list[list[float]]] = Field(..., max_length=4)
    espejo: bool = False


def _validar_secuencia(filas):
    arreglo = np.asarray(filas, dtype=np.float32)
    if arreglo.ndim != 2 or arreglo.shape[1] < 126:
        raise HTTPException(400, "La secuencia debe tener 126 valores por cuadro.")
    if not np.isfinite(arreglo).all():
        raise HTTPException(400, "La secuencia contiene valores inválidos.")
    return arreglo[:, :126]


def _invertir_manos(arreglo: np.ndarray) -> np.ndarray:
    copia = arreglo.copy()
    copia[:, :63], copia[:, 63:] = arreglo[:, 63:].copy(), arreglo[:, :63].copy()
    return copia


def _decodificar_imagen(data_url: str) -> np.ndarray:
    encabezado, separador, contenido = (data_url or "").partition(",")
    if not separador or not encabezado.startswith("data:image/") or not contenido:
        raise HTTPException(400, "La imagen recibida no es válida.")
    try:
        datos = base64.b64decode(contenido, validate=True)
    except binascii.Error as exc:
        raise HTTPException(400, "No se pudo decodificar la imagen.") from exc
    try:
        with Image.open(io.BytesIO(datos)) as imagen:
            return np.asarray(imagen.convert("RGB"))
    except (OSError, Image.UnidentifiedImageError) as exc:
        raise HTTPException(400, "El contenido no es una imagen.") from exc


@app.get("/", response_class=HTMLResponse)
def inicio():
    ruta = ESTATICOS / "vivo.html"
    if not ruta.exists():
        raise HTTPException(500, "Falta la interfaz web.")
    return ruta.read_text(encoding="utf-8")


@app.get("/assets/pose_landmarker_lite.task")
def tarea_pose():
    ruta = config.MODELOS / "pose_landmarker_lite.task"
    if not ruta.exists():
        raise HTTPException(404, "Falta el modelo de pose de MediaPipe.")
    return FileResponse(ruta, media_type="application/octet-stream", filename=ruta.name)


@app.get("/assets/hand_landmarker.task")
def tarea_mediapipe():
    ruta = config.MODELOS / "hand_landmarker.task"
    if not ruta.exists():
        raise HTTPException(404, "Falta el modelo de manos de MediaPipe.")
    return FileResponse(ruta, media_type="application/octet-stream", filename=ruta.name)


@app.get("/api/estado")
def estado():
    global _predictor_iniciando
    motor = obtener_motor()
    # El ViT de letras tarda en cargar; se adelanta en segundo plano para que la
    # primera lectura del modo deletreo no espere.
    if (
        config.ruta_checkpoint("vit").exists()
        and _predictor is None
        and not _predictor_iniciando
    ):
        _predictor_iniciando = True

        def _cargar():
            global _predictor_iniciando
            try:
                obtener_predictor()
            finally:
                _predictor_iniciando = False

        threading.Thread(target=_cargar, daemon=True).start()
    return {
        "ok": True,
        "modelo_palabras": motor.error_modelo is None or motor.modelo.cargado,
        "error_modelo": motor.error_modelo,
        "clases_modelo": len(motor.modelo.clases),
        "modelo_videos": motor.video is not None,
        "error_video": motor.error_video,
        "clases_videos": len(motor.video.clases_validas) if motor.video is not None else 0,
        "clases_video_totales": len(motor.video.clases) if motor.video is not None else 0,
        "exactitud_videos": motor.video.exactitud if motor.video is not None else None,
        "umbral_videos": motor.video.umbral if motor.video is not None else None,
        "margen_videos": motor.video.margen if motor.video is not None else None,
        "falsos_videos": motor.video.falsos_positivos if motor.video is not None else None,
        "plantillas": motor.plantillas.total(),
        "palabras_usuario": motor.plantillas.listar(),
        "guardado_en": motor.plantillas.ruta_texto(),
        "letras_disponibles": config.ruta_checkpoint("vit").exists(),
        "letras_manos": (config.MODELOS / "letras_manos.pt").exists(),
        "dispositivo": str(motor.modelo.dispositivo),
    }


@app.post("/api/palabra")
def api_palabra(datos: Secuencia):
    arreglo = _validar_secuencia(datos.seq)
    if datos.invertir:
        arreglo = _invertir_manos(arreglo)
    try:
        return obtener_motor().reconocer(
            arreglo,
            usar_modelo=datos.usar_modelo,
            sensibilidad=datos.sensibilidad,
        )
    except Exception as exc:
        raise HTTPException(500, f"No se pudo reconocer la seña: {exc}") from exc


@app.post("/api/ensenar")
def api_ensenar(datos: Ensenar):
    arreglo = _validar_secuencia(datos.seq)
    if len(arreglo) < 8:
        raise HTTPException(400, "Graba al menos un segundo de la seña.")
    palabra = " ".join(datos.palabra.split()).lower()
    if not palabra:
        raise HTTPException(400, "Escribe la palabra que vas a enseñar.")
    motor = obtener_motor()
    try:
        guardado = motor.plantillas.agregar(palabra, arreglo)
    except Exception as exc:
        raise HTTPException(400, f"No se pudo guardar el ejemplo: {exc}") from exc
    return {
        "ok": True,
        "palabra": palabra,
        "ejemplos": guardado["ejemplos"],
        "umbral": guardado["umbral"],
        "guardado_en": guardado["guardado_en"],
        "actualizado": guardado["actualizado"],
        "persistente": True,
        "palabras_usuario": motor.plantillas.listar(),
    }


@app.get("/api/plantillas")
def api_plantillas():
    motor = obtener_motor()
    return {
        "ok": True,
        "palabras": motor.plantillas.listar(),
        "total": motor.plantillas.total(),
        "guardado_en": motor.plantillas.ruta_texto(),
        "actualizado": motor.plantillas.datos.get("actualizado"),
    }


@app.post("/api/olvidar")
def api_olvidar(datos: Texto):
    motor = obtener_motor()
    motor.plantillas.olvidar(datos.texto)
    return {
        "ok": True,
        "palabras": motor.plantillas.listar(),
        "guardado_en": motor.plantillas.ruta_texto(),
    }


@app.post("/api/letra")
def api_letra(datos: Imagen):
    inicio = time.perf_counter()
    rgb = _decodificar_imagen(datos.imagen)
    predictor = obtener_predictor()
    imagen = Image.fromarray(np.ascontiguousarray(rgb))
    with _predictor_ejecucion:
        probabilidades = predictor.probabilidades(imagen)
    orden = np.argsort(-probabilidades)[:5]
    return {
        "ok": True,
        "top": [
            {"letra": predictor.clases[int(i)], "prob": round(float(probabilidades[int(i)]), 4)}
            for i in orden
        ],
        "ms": round((time.perf_counter() - inicio) * 1000, 1),
    }


@app.post("/api/letra_manos")
def api_letra_manos(datos: Manos):
    """Clasifica una letra a partir de los landmarks de la mano (rápido y estable)."""
    inicio = time.perf_counter()
    if not datos.manos:
        raise HTTPException(400, "No se recibió ninguna mano.")
    arreglo = np.asarray(datos.manos, dtype=np.float32)
    if arreglo.ndim != 3 or arreglo.shape[1:] != (21, 3):
        raise HTTPException(400, "Cada mano debe tener 21 puntos (x, y, z).")
    if not np.isfinite(arreglo).all():
        raise HTTPException(400, "Los puntos contienen valores inválidos.")
    if datos.espejo:
        # Refleja la mano para usuarios zurdos (el dataset es mayormente diestro).
        arreglo = arreglo.copy()
        arreglo[:, :, 0] *= -1
    if not (config.MODELOS / "letras_manos.pt").exists():
        raise HTTPException(503, "El modelo de letras por landmarks no está disponible.")
    from src.letras_manos import predecir_manos

    try:
        resultado = predecir_manos([mano for mano in arreglo], top=5)
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc
    resultado["ms"] = round((time.perf_counter() - inicio) * 1000, 1)
    return resultado


@app.post("/api/completar")
def api_completar(datos: Texto):
    mejor, candidatas = completar(datos.texto, limite=5)
    return {
        "ok": True,
        "mejor": mejor,
        "candidatas": candidatas,
        "oracion": formatear_oracion(datos.texto),
    }


@app.post("/api/sugerir")
def api_sugerir(datos: Texto):
    return {"ok": True, "candidatas": sugerir(datos.texto, limite=6)}


@app.get("/dev/landmarks", response_class=HTMLResponse)
def dev_landmarks(clase: str = "A", archivo: str = "A2601.jpg"):
    """Página de diagnóstico: extrae landmarks de una imagen de prueba con MediaPipe Web."""
    if not MODO_DEV:
        raise HTTPException(404, "No encontrado.")
    if not re.fullmatch(r"[A-Za-z]+", clase) or not re.fullmatch(r"[A-Za-z0-9_.-]+\.jpg", archivo):
        raise HTTPException(400, "Parámetros no válidos.")
    ruta = config.DATA_PROC / "test" / clase / archivo
    if not ruta.exists():
        raise HTTPException(404, "Imagen de prueba no encontrada.")
    imagen = base64.b64encode(ruta.read_bytes()).decode("ascii")
    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Landmarks</title></head>
<body style="background:#111;color:#eee;font-family:sans-serif">
<p id="estado">Cargando MediaPipe…</p>
<img id="foto" src="data:image/jpeg;base64,{imagen}" style="max-width:420px">
<script type="module">
const estado = document.getElementById('estado');
try {{
  const tarea = await import('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs');
  const vision = await tarea.FilesetResolver.forVisionTasks('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm');
  const detector = await tarea.HandLandmarker.createFromOptions(vision, {{
    baseOptions: {{ modelAssetPath: '/assets/hand_landmarker.task', delegate: 'CPU' }},
    runningMode: 'IMAGE', numHands: 2,
    minHandDetectionConfidence: 0.15, minHandPresenceConfidence: 0.15
  }});
  const foto = document.getElementById('foto');
  await foto.decode();
  const resultado = detector.detect(foto);
  window.__resultado = {{
    landmarks: resultado.landmarks.map(mano => mano.map(p => [p.x, p.y, p.z])),
    handednesses: resultado.handednesses.map(h => h.map(c => c.categoryName))
  }};
  estado.textContent = 'Listo: ' + resultado.landmarks.length + ' mano(s)';
}} catch (error) {{
  window.__error = String(error);
  estado.textContent = 'Error: ' + error;
}}
window.__listo = true;
</script></body></html>"""
    return HTMLResponse(html)


@app.get("/dev/landmarks_multi", response_class=HTMLResponse)
def dev_landmarks_multi():
    """Diagnóstico: extrae landmarks de la primera imagen de prueba de A a Z."""
    if not MODO_DEV:
        raise HTTPException(404, "No encontrado.")
    items = []
    for clase in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        carpeta = config.DATA_PROC / "test" / clase
        archivos = sorted(carpeta.glob("*.jpg")) if carpeta.exists() else []
        if not archivos:
            continue
        items.append(
            {
                "clase": clase,
                "archivo": archivos[0].name,
                "b64": base64.b64encode(archivos[0].read_bytes()).decode("ascii"),
            }
        )
    html = """<!doctype html>
<html><head><meta charset="utf-8"><title>Landmarks A-Z</title></head>
<body style="background:#111;color:#eee;font-family:sans-serif">
<p id="estado">Cargando MediaPipe…</p>
<img id="foto" style="max-width:320px">
<script type="module">
const items = __ITEMS__;
const estado = document.getElementById('estado');
const foto = document.getElementById('foto');
const salida = {};
try {
  const tarea = await import('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs');
  const vision = await tarea.FilesetResolver.forVisionTasks('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm');
  const detector = await tarea.HandLandmarker.createFromOptions(vision, {
    baseOptions: { modelAssetPath: '/assets/hand_landmarker.task', delegate: 'CPU' },
    runningMode: 'IMAGE', numHands: 2,
    minHandDetectionConfidence: 0.15, minHandPresenceConfidence: 0.15
  });
  for (const item of items) {
    estado.textContent = 'Procesando ' + item.clase + '…';
    foto.src = 'data:image/jpeg;base64,' + item.b64;
    await foto.decode();
    const resultado = detector.detect(foto);
    if (resultado.landmarks.length) {
      salida[item.clase] = {
        archivo: item.archivo,
        landmarks: resultado.landmarks.map(m => m.map(p => [p.x, p.y, p.z])),
        handednesses: resultado.handednesses.map(h => h.map(c => c.categoryName))
      };
    }
  }
  estado.textContent = 'Listo';
} catch (error) {
  window.__error = String(error);
  estado.textContent = 'Error: ' + error;
}
window.__resultado = salida;
window.__listo = true;
</script></body></html>"""
    html = html.replace("__ITEMS__", json.dumps(items))
    return HTMLResponse(html)


@app.get("/dev/video_landmarks_multi", response_class=HTMLResponse)
def dev_video_landmarks_multi(limite: int = 0):
    """Diagnóstico: extrae landmarks de los videos de WLASL descargados."""
    if not MODO_DEV:
        raise HTTPException(404, "No encontrado.")
    carpeta = config.RAIZ / "data" / "wlasl_videos"
    items = []
    if carpeta.exists():
        for sub in sorted(carpeta.iterdir()):
            if not sub.is_dir():
                continue
            for video in sorted(sub.glob("*.mp4")):
                items.append(
                    {
                        "label": sub.name,
                        "archivo": video.name,
                        "url": f"/dev/videos/{sub.name}/{video.name}",
                    }
                )
    if limite > 0:
        items = items[:limite]
    html = """<!doctype html>
<html><head><meta charset="utf-8"><title>Videos WLASL</title></head>
<body style="background:#111;color:#eee;font-family:sans-serif">
<p id="estado">Cargando MediaPipe…</p>
<video id="video" muted playsinline style="max-width:320px"></video>
<script type="module">
const items = __ITEMS__;
const estado = document.getElementById('estado');
const video = document.getElementById('video');
video.muted = true;
const salida = [];
try {
  const tarea = await import('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs');
  const vision = await tarea.FilesetResolver.forVisionTasks('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm');
  const detector = await tarea.HandLandmarker.createFromOptions(vision, {
    baseOptions: { modelAssetPath: '/assets/hand_landmarker.task', delegate: 'CPU' },
    runningMode: 'VIDEO', numHands: 2,
    minHandDetectionConfidence: 0.3, minHandPresenceConfidence: 0.3, minTrackingConfidence: 0.3
  });
  let reloj = 0;
  for (let i = 0; i < items.length; i++) {
    const item = items[i];
    estado.textContent = `Procesando ${i + 1}/${items.length}: ${item.label} / ${item.archivo}`;
    try {
      video.src = item.url;
      await new Promise((ok, mal) => {
        video.onloadedmetadata = ok;
        video.onerror = () => mal(new Error('no se pudo cargar el video'));
      });
      const duracion = Math.min(Number(video.duration) || 2.5, 6);
      const frames = [];
      const pasos = 30;
      for (let k = 0; k < pasos; k++) {
        const t = (duracion * k) / (pasos - 1);
        video.currentTime = t;
        await new Promise((ok, mal) => {
          const listo = () => { video.removeEventListener('seeked', listo); ok(); };
          video.addEventListener('seeked', listo);
          setTimeout(() => { video.removeEventListener('seeked', listo); ok(); }, 700);
        });
        reloj += 50;
        const r = detector.detectForVideo(video, reloj);
        const izq = new Array(63).fill(0);
        const der = new Array(63).fill(0);
        let manos = 0;
        (r.landmarks || []).forEach((puntos, j) => {
          manos++;
          const etiqueta = r.handednesses?.[j]?.[0]?.categoryName?.toLowerCase() || 'left';
          const destino = etiqueta.startsWith('left') ? izq : der;
          puntos.forEach((p, q) => { destino[q*3]=p.x; destino[q*3+1]=p.y; destino[q*3+2]=p.z; });
        });
        frames.push({v: izq.concat(der), manos, handedness: (r.handednesses||[]).map(h=>h[0]?.categoryName)});
      }
      salida.push({label: item.label, archivo: item.archivo, frames});
    } catch (error) {
      salida.push({label: item.label, archivo: item.archivo, error: String(error), frames: []});
    }
  }
  estado.textContent = 'Listo';
} catch (error) {
  window.__error = String(error);
  estado.textContent = 'Error: ' + error;
}
window.__resultado = salida;
window.__listo = true;
</script></body></html>"""
    html = html.replace("__ITEMS__", json.dumps(items))
    return HTMLResponse(html)


@app.get("/dev/raw_img/{clase}/{archivo}")
def dev_raw_img(clase: str, archivo: str):
    """Sirve una imagen cruda del dataset solo en modo desarrollo."""
    if not MODO_DEV:
        raise HTTPException(404, "No encontrado.")
    if clase not in config.CLASES or not re.fullmatch(r"[A-Za-z0-9_.-]+\.jpg", archivo):
        raise HTTPException(400, "Parámetros no válidos.")
    ruta = config.TRAIN_RAW / clase / archivo
    if not ruta.exists():
        raise HTTPException(404, "Imagen no encontrada.")
    return FileResponse(ruta, media_type="image/jpeg")


def _muestrear(lista, cantidad):
    if cantidad <= 0 or not lista:
        return []
    if cantidad >= len(lista):
        return list(lista)
    indices = np.linspace(0, len(lista) - 1, cantidad).round().astype(int)
    return [lista[int(i)] for i in indices]


@app.get("/dev/raw_landmarks", response_class=HTMLResponse)
def dev_raw_landmarks(
    clases: str = "S,T,X,M,K,Y",
    n_train: int = 30,
    n_test: int = 20,
):
    """Extrae landmarks de imágenes crudas del dataset para entrenar un clasificador."""
    if not MODO_DEV:
        raise HTTPException(404, "No encontrado.")
    nombres = [c.strip() for c in clases.split(",") if c.strip()]
    items = []
    for clase in nombres:
        if clase not in config.CLASES:
            continue
        archivos = sorted((config.TRAIN_RAW / clase).glob("*.jpg"), key=lambda p: p.stem)
        if not archivos:
            continue
        n = len(archivos)
        train_pool = archivos[: int(n * 0.70)]
        test_pool = archivos[int(n * 0.85):]
        for archivo in _muestrear(train_pool, n_train):
            items.append({"clase": clase, "archivo": archivo.name, "split": "train"})
        for archivo in _muestrear(test_pool, n_test):
            items.append({"clase": clase, "archivo": archivo.name, "split": "test"})
    html = """<!doctype html>
<html><head><meta charset="utf-8"><title>Landmarks dataset</title></head>
<body style="background:#111;color:#eee;font-family:sans-serif">
<p id="estado">Cargando MediaPipe…</p>
<img id="foto" style="max-width:200px">
<script type="module">
const items = __ITEMS__;
const estado = document.getElementById('estado');
const foto = document.getElementById('foto');
const salida = [];
try {
  const tarea = await import('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs');
  const vision = await tarea.FilesetResolver.forVisionTasks('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm');
  const detector = await tarea.HandLandmarker.createFromOptions(vision, {
    baseOptions: { modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task', delegate: 'CPU' },
    runningMode: 'IMAGE', numHands: 1,
    minHandDetectionConfidence: 0.25, minHandPresenceConfidence: 0.25
  });
  for (let i = 0; i < items.length; i++) {
    const item = items[i];
    if (i % 10 === 0) estado.textContent = `Procesando ${i + 1}/${items.length}: ${item.clase}`;
    foto.src = `/dev/raw_img/${item.clase}/${item.archivo}`;
    try {
      await foto.decode();
      const r = detector.detect(foto);
      if (r.landmarks && r.landmarks.length) {
        salida.push({
          clase: item.clase,
          archivo: item.archivo,
          split: item.split,
          landmarks: r.landmarks[0].map(p => [p.x, p.y, p.z]),
          handedness: r.handednesses?.[0]?.[0]?.categoryName || null
        });
      }
    } catch (e) { /* imagen ilegible: se omite */ }
  }
  estado.textContent = 'Listo';
} catch (error) {
  window.__error = String(error);
  estado.textContent = 'Error: ' + error;
}
window.__resultado = salida;
window.__listo = true;
</script></body></html>"""
    html = html.replace("__ITEMS__", json.dumps(items))
    return HTMLResponse(html)


if MODO_DEV:
    app.mount(
        "/dev/videos",
        StaticFiles(directory=str(config.RAIZ / "data" / "wlasl_videos")),
        name="wlasl",
    )
app.mount("/static", StaticFiles(directory=str(ESTATICOS)), name="static")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.app_vivo:app", host="0.0.0.0", port=7861, log_level="info")
