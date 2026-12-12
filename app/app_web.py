"""Demo web de reconocimiento ASL y monitor de entrenamiento.

Uso:
    python app/app_web.py
    python app/app_web.py --entrenar
    python app/app_web.py --entrenar --compartir
"""
import argparse
import base64
import binascii
import io
import json
import os
import sys
import threading
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.entrenar import guardar_estado
from src.inferencia import Estabilizador, Predictor


_predictor = None
_predictor_lock = threading.Lock()
_recortador = None
_recortador_lock = threading.Lock()
_PREPROCESAMIENTO = None
RUTA_ESTADO = config.REPORTES / "entrenamiento_estado.json"


def _leer_estado():
    if not RUTA_ESTADO.exists():
        return None
    with open(RUTA_ESTADO, encoding="utf-8") as fp:
        return json.load(fp)


def _leer_evaluacion():
    ruta = config.REPORTES / "evaluacion_vit.json"
    if not ruta.exists():
        return None
    with open(ruta, encoding="utf-8") as fp:
        return json.load(fp)


def _preprocesamiento_manifestado():
    global _PREPROCESAMIENTO
    ruta = config.DATA_PROC / "manifiesto.csv"
    if not ruta.exists():
        return "no registrado"
    if _PREPROCESAMIENTO is None:
        import pandas as pd
        columnas = pd.read_csv(ruta, nrows=0).columns
        if "preprocesamiento" not in columnas:
            return "no registrado"
        modos = pd.read_csv(ruta, usecols=["preprocesamiento"])["preprocesamiento"].dropna().unique()
        _PREPROCESAMIENTO = modos[0] if len(modos) == 1 else "mixto/no especificado"
    return _PREPROCESAMIENTO


def _formato_porcentaje(valor):
    return "—" if valor is None else f"{100 * valor:.2f} %"


def _figura_entrenamiento(estado):
    historial = estado.get("historial", []) if estado else []
    if not historial:
        return None

    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    fig, ejes = plt.subplots(1, 2, figsize=(10, 3.5))
    epocas = [fila["epoca"] for fila in historial]
    for eje, campo_train, campo_val, titulo in (
        (ejes[0], "perdida_train", "perdida_val", "Pérdida"),
        (ejes[1], "exactitud_train", "exactitud_val", "Exactitud"),
    ):
        eje.plot(epocas, [fila[campo_train] for fila in historial], "o-", label="Entrenamiento")
        eje.plot(epocas, [fila[campo_val] for fila in historial], "o-", label="Validación")
        eje.set_title(titulo)
        eje.set_xlabel("Época")
        eje.grid(alpha=0.3)
        eje.legend()
        eje.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    plt.close(fig)
    return fig


def _actualizar_monitor():
    estado = _leer_estado()
    if not estado:
        return (
            "Aún no hay una sesión de entrenamiento registrada. Inicia la aplicación con "
            "`--entrenar` para comenzar el entrenamiento local.",
            None,
            {"estado": "sin iniciar", "fuente": "https://www.kaggle.com/datasets/grassknoted/asl-alphabet"},
        )

    fases = {
        "cargando_modelo": "Cargando el modelo base",
        "entrenando": "Entrenamiento en curso",
        "validando": "Validación de la época",
        "completado": "Entrenamiento completado",
        "fallido": "Entrenamiento fallido",
    }
    fase = fases.get(estado.get("estado"), estado.get("estado", "Estado desconocido"))
    epoca = estado.get("epoca", 0)
    total_epocas = estado.get("epocas", 0)
    paso = estado.get("paso", 0)
    total_pasos = estado.get("pasos_epoca", 0)
    muestras = estado.get("muestras", {})
    avance = 100 * paso / total_pasos if total_pasos else 0

    lineas = [
        f"### {fase}",
        f"- **Modelo:** {estado.get('backbone', '—')} · **Modo:** {estado.get('modo', '—')}",
        f"- **Época:** {epoca}/{total_epocas} · **Lote:** {paso}/{total_pasos} ({avance:.1f} %)",
        f"- **Pérdida de entrenamiento:** {estado.get('perdida_train') if estado.get('perdida_train') is not None else '—'}",
        f"- **Exactitud de entrenamiento:** {_formato_porcentaje(estado.get('exactitud_train'))}",
        f"- **Exactitud de validación:** {_formato_porcentaje(estado.get('exactitud_val'))}",
        f"- **GPU:** {estado.get('gpu', '—')}",
        f"- **Preprocesamiento:** {estado.get('preprocesamiento') or _preprocesamiento_manifestado()}",
    ]
    if muestras:
        lineas.append(
            "- **Particiones del manifiesto:** "
            + " · ".join(f"{nombre}: {cantidad:,}" for nombre, cantidad in muestras.items())
        )
    muestras_por_fuente = estado.get("muestras_por_fuente", {})
    for fuente, cantidades in muestras_por_fuente.items():
        detalle = " · ".join(
            f"{conjunto}: {cantidad:,}" for conjunto, cantidad in cantidades.items()
        )
        lineas.append(f"- **{fuente}:** {detalle}")
    ruta_dataset = config.REPORTES / "dataset_sign_mnist.json"
    if ruta_dataset.exists():
        with open(ruta_dataset, encoding="utf-8") as fp:
            dataset = json.load(fp)
        test_aislado = dataset["source_rows"]["test_held_out"]
        lineas.append(
            f"- **Prueba externa retenida:** {test_aislado:,} imágenes; no se usa para "
            "entrenar ni elegir checkpoints."
        )
        duplicados = dataset.get("integrity_checks", {}).get(
            "exact_duplicate_pixel_images_across_source_splits"
        )
        if duplicados is not None:
            lineas.append(
                f"- **Duplicados exactos entre Train/Test de origen:** {duplicados:,} imágenes."
            )
    if estado.get("estado") == "fallido":
        lineas.append(f"- **Error:** {estado.get('error', 'Error sin detalle')}")
    evaluacion = _leer_evaluacion()
    ruta_evaluacion_externa = config.REPORTES / "evaluacion_sign_mnist_test.json"
    evaluacion_externa = None
    if ruta_evaluacion_externa.exists():
        with open(ruta_evaluacion_externa, encoding="utf-8") as fp:
            evaluacion_externa = json.load(fp)
        metricas_externas = evaluacion_externa["metrics"]
        lineas.append(
            "- **Test externo Sign Language MNIST (medición final única):** "
            f"exactitud {_formato_porcentaje(metricas_externas['exactitud'])} · "
            "F1 macro "
            f"{_formato_porcentaje(metricas_externas['f1_macro_24_clases'])}"
        )
    if evaluacion:
        prueba = evaluacion.get("test", {})
        latencia = evaluacion.get("latencia", {})
        lineas.append(
            "- **Prueba reservada (diagnóstica; consultada durante el desarrollo):** "
            f"exactitud {_formato_porcentaje(prueba.get('exactitud'))} · "
            f"F1 macro {_formato_porcentaje(prueba.get('f1_macro'))}"
        )
        if latencia.get("fps_total") is not None:
            lineas.append(f"- **Rendimiento medido:** {latencia['fps_total']:.1f} cuadros/s")
    lineas.append(
        "- **Dataset principal:** [ASL Alphabet (Kaggle)]"
        "(https://www.kaggle.com/datasets/grassknoted/asl-alphabet)"
    )
    lineas.append(
        "- **Dataset complementario:** [Sign Language MNIST (CC0)]"
        "(https://huggingface.co/datasets/Royi/AmericanSignLanguageMNIST)"
    )
    datos_detallados = dict(estado)
    if evaluacion:
        datos_detallados["evaluacion"] = evaluacion
    if evaluacion_externa:
        datos_detallados["evaluacion_externa_sign_mnist"] = evaluacion_externa
    return "\n".join(lineas), _figura_entrenamiento(estado), datos_detallados


def _obtener_predictor():
    global _predictor
    with _predictor_lock:
        if _predictor is None:
            checkpoint = config.ruta_checkpoint("vit")
            if not checkpoint.exists():
                return None
            _predictor = Predictor("torch", backbone="vit", con_mano=False)
        return _predictor


def _obtener_recortador():
    global _recortador
    with _recortador_lock:
        if _recortador is None:
            from src.mano import RecortadorMano
            _recortador = RecortadorMano(modo="imagen", confianza=0.4)
        return _recortador


def _imagen_a_data_url(imagen):
    if imagen is None:
        return ""
    rgb = np.asarray(imagen)
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError("La imagen debe ser una captura RGB válida.")
    imagen_pil = Image.fromarray(np.ascontiguousarray(rgb[..., :3], dtype=np.uint8))
    imagen_pil.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
    salida = io.BytesIO()
    imagen_pil.save(salida, format="JPEG", quality=90)
    codificada = base64.b64encode(salida.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{codificada}"


def _decodificar_data_url(data_url):
    if not data_url:
        return None
    encabezado, separador, contenido = data_url.partition(",")
    if not separador or not encabezado.startswith("data:image/") or not contenido:
        raise ValueError("La foto recibida no tiene un formato de imagen válido.")
    try:
        datos = base64.b64decode(contenido, validate=True)
    except binascii.Error as exc:
        raise ValueError("No se pudo decodificar la foto recibida.") from exc
    try:
        with Image.open(io.BytesIO(datos)) as imagen:
            return np.asarray(imagen.convert("RGB"))
    except (OSError, Image.UnidentifiedImageError) as exc:
        raise ValueError("El contenido recibido no es una imagen válida.") from exc


def _html_vista_previa(data_url):
    if not data_url:
        return "<p>La foto capturada aparecerá aquí.</p>"
    return (
        f'<img src="{data_url}" alt="Foto lista para detectar" '
        'style="display:block;max-width:100%;max-height:420px;object-fit:contain;margin:auto;">'
    )


def _preparar_subida(imagen):
    if imagen is None:
        return "", _html_vista_previa(""), "Elige una imagen o toma una foto."
    data_url = _imagen_a_data_url(imagen)
    return data_url, _html_vista_previa(data_url), "Imagen lista. Pulsa **Detectar letra**."


def _clasificar_data_url(data_url, usar_mano=True):
    imagen = _decodificar_data_url(data_url)
    if imagen is None:
        return {}, None, "Activa la cámara y pulsa **Tomar foto**, o elige una imagen."
    return _clasificar(imagen, usar_mano=usar_mano)


def _clasificar(imagen, usar_mano=True):
    if imagen is None:
        return {}, None, "Selecciona una imagen o toma una foto para analizar."

    estado = _leer_estado()
    if estado and estado.get("estado") in {"cargando_modelo", "entrenando", "validando"}:
        return {}, None, "El modelo está entrenándose localmente; la inferencia estará disponible al finalizar."

    predictor = _obtener_predictor()
    if predictor is None:
        return {}, None, "No hay un modelo entrenado. Añade el dataset y ejecuta el entrenamiento."

    rgb = np.asarray(imagen[..., :3], dtype=np.uint8)
    rgb = np.ascontiguousarray(rgb)
    img = Image.fromarray(rgb)
    caja = None
    if usar_mano:
        recortador = _obtener_recortador()
        puntos = recortador.detectar(rgb)
        if puntos is None:
            return {"Sin mano detectada": 1.0}, None, "No se detectó una mano en la imagen."
        from src.mano import caja_cuadrada
        caja = caja_cuadrada(puntos, img.width, img.height)
    from src.mano import preparar_imagen
    recorte, _ = preparar_imagen(img.crop(caja) if caja else img, None, quitar_marco=False)
    probabilidades = predictor.probabilidades(recorte)
    orden = np.argsort(-probabilidades)[:5]
    vista = img.copy()
    if caja is not None:
        ImageDraw.Draw(vista).rectangle(caja, outline=(60, 194, 176), width=5)
    etiquetas = {predictor.clases[i]: float(probabilidades[i]) for i in orden}
    mensaje = "Predicción generada en el equipo anfitrión; no se recopila intencionalmente."
    if not usar_mano:
        mensaje += " Sin detector automático: centra la mano y usa un fondo despejado."
    return etiquetas, vista, mensaje


def _procesar_deletreo_en_vivo(imagen, estabilizador, usar_mano=True):
    estabilizador = estabilizador or Estabilizador()
    if imagen is None:
        return None, {}, estabilizador.texto, estabilizador, "Esperando un cuadro de cámara."

    etiquetas, vista, mensaje = _clasificar(imagen, usar_mano=usar_mano)
    if not etiquetas:
        return vista, etiquetas, estabilizador.texto, estabilizador, mensaje

    if "Sin mano detectada" in etiquetas:
        letra, confianza = "nothing", 1.0
    else:
        letra, confianza = max(etiquetas.items(), key=lambda item: item[1])
    aceptada = estabilizador.actualizar(letra, confianza)
    if aceptada:
        mensaje += f" Letra aceptada: {aceptada}. Usa SPACE para separar palabras."
    return vista, etiquetas, estabilizador.texto, estabilizador, mensaje


def _editar_texto_deletreado(estabilizador, accion):
    estabilizador = estabilizador or Estabilizador()
    if accion == "espacio":
        estabilizador.texto += " "
        mensaje = "Se añadió un espacio."
    elif accion == "borrar":
        estabilizador.texto = estabilizador.texto[:-1]
        mensaje = "Se borró el último carácter."
    elif accion == "limpiar":
        estabilizador.limpiar()
        mensaje = "Texto borrado."
    else:
        raise ValueError(f"Acción de edición desconocida: {accion}")
    return estabilizador.texto, estabilizador, mensaje


def _ejecutar_entrenamiento(epocas=None, batch=config.BATCH):
    from src.entrenar import entrenar

    try:
        if not config.TRAIN_RAW.exists():
            raise FileNotFoundError(
                f"No se encontró el dataset de entrenamiento: {config.TRAIN_RAW}. "
                "Coloca y descomprime el archive.zip original de Kaggle en data/raw."
            )
        entrenar("vit", "online", epocas=epocas, batch=batch)
    except Exception as exc:
        import torch

        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        estado = _leer_estado() or {}
        estado.update({"estado": "fallido", "error": f"{type(exc).__name__}: {exc}",
                       "backbone": "vit", "modo": "online", "gpu": gpu})
        guardar_estado(estado)
        raise


def construir(entrenar_al_iniciar=False, epocas=None, batch=config.BATCH, sin_mano=False):
    import gradio as gr

    with gr.Blocks(title="Reconocimiento de señas ASL") as demo:
        gr.Markdown(
            "# Reconocimiento del alfabeto ASL\n"
            "Prototipo de clasificación de señas estáticas con Vision Transformer y transfer learning. "
            "Reconoce letras ASL; no traduce señas dinámicas ni lengua de señas peruana."
        )
        if sin_mano:
            gr.Markdown(
                "**Modo compatible sin MediaPipe:** centra la mano en la imagen y usa un fondo despejado; "
                "el sistema clasificará la imagen completa."
            )
        evaluacion_actual = _leer_evaluacion()
        if evaluacion_actual:
            prueba_actual = evaluacion_actual.get("test", {})
            exactitud = prueba_actual.get("exactitud")
            f1_macro = prueba_actual.get("f1_macro")
            if exactitud is not None and f1_macro is not None and (exactitud < 0.90 or f1_macro < 0.90):
                gr.Markdown(
                    f"**Aviso: modelo experimental.** Evaluación diagnóstica "
                    "(conjunto reservado consultado durante el desarrollo): "
                    f"{100 * exactitud:.1f} % de exactitud y {100 * f1_macro:.1f} % de F1 macro "
                    "(meta del proyecto: 90 %); las predicciones pueden fallar."
                )
        with gr.Tabs():
            with gr.Tab("Probar el reconocimiento"):
                with gr.Row():
                    with gr.Column():
                        gr.HTML(
                            '<video id="asl-camera-video" autoplay playsinline '
                            'style="display:block;width:100%;max-height:420px;object-fit:contain;'
                            'background:#111;border-radius:8px;"></video>',
                            label="Cámara",
                            show_label=True,
                            min_height=260,
                            container=True,
                            padding=False,
                        )
                        with gr.Row():
                            activar_camara = gr.Button("Activar cámara")
                            tomar = gr.Button("Tomar foto")
                            apagar_camara = gr.Button("Apagar cámara")
                        estado_camara = gr.Markdown(
                            "Pulsa **Activar cámara** y permite el acceso del navegador."
                        )
                        imagen_subida = gr.Image(
                            sources=["upload"],
                            type="numpy",
                            label="O selecciona una imagen de tu dispositivo",
                        )
                    with gr.Column():
                        foto_data = gr.Textbox(value="", visible="hidden", interactive=False)
                        foto_vista = gr.HTML(
                            _html_vista_previa(""),
                            label="Foto lista para detectar",
                            show_label=True,
                            min_height=260,
                            container=True,
                            padding=False,
                        )
                with gr.Row():
                    analizar = gr.Button("Detectar letra", variant="primary")
                with gr.Row():
                    resultado = gr.Label(num_top_classes=5, label="Predicción y alternativas")
                    mano = gr.Image(label="Imagen analizada" if sin_mano else "Mano detectada")
                mensaje = gr.Markdown()

                activar_camara.click(
                    fn=None,
                    inputs=[],
                    outputs=[estado_camara],
                    js="""async () => {
                        const video = document.getElementById("asl-camera-video");
                        if (!video) return ["No se encontró el visor de la cámara."];
                        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
                            return ["Este navegador no permite acceso a la cámara. Abre el enlace HTTPS."];
                        }
                        try {
                            if (window.aslCameraStream) {
                                window.aslCameraStream.getTracks().forEach(track => track.stop());
                            }
                            window.aslCameraStream = await navigator.mediaDevices.getUserMedia({
                                audio: false,
                                video: { facingMode: { ideal: "environment" } }
                            });
                            video.srcObject = window.aslCameraStream;
                            await video.play();
                            return ["Cámara activa. Encuadra la mano y pulsa **Tomar foto**."];
                        } catch (error) {
                            const reason = error && error.name ? error.name : "error";
                            return [`No se pudo activar la cámara (${reason}). Revisa los permisos del navegador.`];
                        }
                    }""",
                )
                apagar_camara.click(
                    fn=None,
                    inputs=[],
                    outputs=[estado_camara],
                    js="""() => {
                        if (window.aslCameraStream) {
                            window.aslCameraStream.getTracks().forEach(track => track.stop());
                            window.aslCameraStream = null;
                        }
                        const video = document.getElementById("asl-camera-video");
                        if (video) video.srcObject = null;
                        return ["Cámara apagada."];
                    }""",
                )
                tomar.click(
                    fn=None,
                    inputs=[],
                    outputs=[foto_data, foto_vista, mensaje],
                    js="""() => {
                        const video = document.getElementById("asl-camera-video");
                        if (!video || !video.videoWidth || !video.videoHeight) {
                            return [
                                "",
                                "<p>Activa la cámara y espera a que aparezca la imagen en vivo.</p>",
                                "Primero pulsa **Activar cámara** y permite el acceso."
                            ];
                        }
                        const escala = Math.min(1, 1280 / video.videoWidth);
                        const canvas = document.createElement("canvas");
                        canvas.width = Math.round(video.videoWidth * escala);
                        canvas.height = Math.round(video.videoHeight * escala);
                        canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
                        const foto = canvas.toDataURL("image/jpeg", 0.9);
                        const vista = `<img src="${foto}" alt="Foto lista para detectar"
                            style="display:block;max-width:100%;max-height:420px;object-fit:contain;margin:auto;">`;
                        return [foto, vista, "Foto lista. Pulsa **Detectar letra** para analizarla."];
                    }""",
                )
                imagen_subida.change(
                    _preparar_subida,
                    inputs=imagen_subida,
                    outputs=[foto_data, foto_vista, mensaje],
                    concurrency_limit=1,
                )
                analizar.click(
                    lambda data: _clasificar_data_url(data, usar_mano=not sin_mano),
                    inputs=foto_data,
                    outputs=[resultado, mano, mensaje],
                    concurrency_limit=1,
                )
                gr.Markdown(
                    "Flujo de cámara: pulsa **Activar cámara** y permite el acceso; encuadra la mano, "
                    "pulsa **Tomar foto** y confirma la vista previa. Luego pulsa **Detectar letra**. "
                    "Para una foto de galería, selecciónala en el control inferior y pulsa **Detectar letra**."
                )
                gr.Markdown(
                    "La cámara funciona en este dispositivo; la imagen se transmite al anfitrión para procesarla "
                    "y la aplicación no la conserva intencionalmente."
                )

            with gr.Tab("Deletreo en vivo"):
                gr.Markdown(
                    "Escribe palabras y oraciones deletreándolas con el alfabeto ASL. "
                    "Este modo reconoce letras cuadro a cuadro; no reconoce señas léxicas ni traduce la gramática ASL. "
                    "Mantén cada letra quieta hasta que se acepte y retira la mano brevemente antes de repetirla."
                )
                gr.Markdown(
                    "Mientras la cámara está activa, sus cuadros se envían al servidor para analizarlos y no se "
                    "guardan intencionalmente. Detén la cámara al terminar."
                )
                if sin_mano:
                    gr.Markdown(
                        "**Modo sin detector de mano:** coloca una sola mano centrada, con buena iluminación "
                        "y un fondo despejado. El modelo puede producir letras erróneas si la mano no está visible."
                    )
                with gr.Row():
                    camara_viva = gr.Image(
                        sources=["webcam"],
                        type="numpy",
                        streaming=True,
                        mirror_webcam=True,
                        webcam_constraints={
                            "width": {"ideal": 640, "max": 1280},
                            "height": {"ideal": 480, "max": 720},
                            "frameRate": {"ideal": 10, "max": 12},
                        },
                        label="Cámara en vivo — inicia la cámara para empezar",
                        show_download_button=False,
                    )
                    cuadro_vivo = gr.Image(
                        label="Cuadro analizado",
                        interactive=False,
                        show_download_button=False,
                    )
                with gr.Row():
                    letra_viva = gr.Label(num_top_classes=3, label="Letra candidata")
                    texto_vivo = gr.Textbox(
                        label="Texto deletreado",
                        lines=3,
                        interactive=False,
                        placeholder="Las letras aceptadas formarán palabras y oraciones aquí.",
                    )
                estado_vivo = gr.Markdown("Permite el acceso a la cámara y mantén una seña visible.")
                estado_deletreo = gr.State(None)
                with gr.Row():
                    espacio = gr.Button("Insertar espacio")
                    borrar = gr.Button("Borrar último carácter")
                    limpiar = gr.Button("Limpiar texto")
                opciones_evento = {
                    "inputs": estado_deletreo,
                    "outputs": [texto_vivo, estado_deletreo, estado_vivo],
                    "concurrency_limit": 1,
                    "concurrency_id": "asl-live-spelling",
                }
                camara_viva.stream(
                    fn=lambda imagen, estado: _procesar_deletreo_en_vivo(
                        imagen, estado, usar_mano=not sin_mano
                    ),
                    inputs=[camara_viva, estado_deletreo],
                    outputs=[
                        cuadro_vivo,
                        letra_viva,
                        texto_vivo,
                        estado_deletreo,
                        estado_vivo,
                    ],
                    stream_every=0.15,
                    concurrency_limit=1,
                    concurrency_id="asl-live-spelling",
                    show_progress="hidden",
                )
                espacio.click(
                    fn=lambda estado: _editar_texto_deletreado(estado, "espacio"),
                    **opciones_evento,
                )
                borrar.click(
                    fn=lambda estado: _editar_texto_deletreado(estado, "borrar"),
                    **opciones_evento,
                )
                limpiar.click(
                    fn=lambda estado: _editar_texto_deletreado(estado, "limpiar"),
                    **opciones_evento,
                )

            with gr.Tab("Entrenamiento en vivo"):
                gr.Markdown(
                    "El entrenamiento se realiza localmente en la GPU NVIDIA antes de publicar la demo. "
                    "Este panel presenta el estado y las métricas reales guardadas durante ese entrenamiento."
                )
                monitor = gr.Markdown()
                grafico = gr.Plot(label="Curvas de entrenamiento y validación")
                datos_estado = gr.JSON(label="Estado y métricas detalladas")
                temporizador = gr.Timer(2)
                temporizador.tick(_actualizar_monitor, outputs=[monitor, grafico, datos_estado])

        demo.load(_actualizar_monitor, outputs=[monitor, grafico, datos_estado])

    if entrenar_al_iniciar:
        guardar_estado({"estado": "cargando_modelo", "backbone": "vit", "modo": "online",
                        "epocas": epocas or config.EPOCAS, "epoca": 0, "paso": 0,
                        "pasos_epoca": 0, "perdida_train": None, "exactitud_train": None,
                        "exactitud_val": None, "gpu": "NVIDIA GeForce RTX 5060 Ti", "historial": []})
        hilo = threading.Thread(target=_ejecutar_entrenamiento, args=(epocas, batch), daemon=True)
        hilo.start()
    return demo


if __name__ == "__main__":
    import gradio as gr

    ap = argparse.ArgumentParser()
    ap.add_argument("--compartir", action="store_true", help="crear un enlace público temporal de Gradio")
    ap.add_argument("--entrenar", action="store_true", help="entrenar el ViT localmente al iniciar la app")
    ap.add_argument("--epocas", type=int, default=None)
    ap.add_argument("--batch", type=int, default=config.BATCH)
    ap.add_argument("--sin-mano", action="store_true", help="clasificar la imagen completa sin MediaPipe")
    a = ap.parse_args()
    en_space = bool(os.environ.get("SPACE_ID"))
    if en_space and a.entrenar:
        ap.error("El entrenamiento debe ejecutarse localmente antes de publicar el Space.")
    construir(
        entrenar_al_iniciar=a.entrenar,
        epocas=a.epocas,
        batch=a.batch,
        sin_mano=a.sin_mano or en_space,
    ).launch(
        share=a.compartir,
        inbrowser=not en_space,
        show_error=True,
        max_threads=8,
        max_file_size="10mb",
        server_name="0.0.0.0" if en_space else None,
    )
