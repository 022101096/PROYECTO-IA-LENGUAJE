"""Inferencia para la aplicación (fase 6): predicción a partir de un cuadro de la cámara
y estabilización de las letras para formar palabras.

Motores:
  torch     usa el checkpoint de models/ (necesita PyTorch y transformers)
  onnx      usa models/asl_vit.onnx con onnxruntime (más liviano)
  openvino  usa models/openvino/asl_vit.xml (dispositivo CPU, GPU o NPU)
"""
import json
from collections import Counter, deque

import numpy as np
from PIL import Image

from . import config


class Predictor:
    def __init__(self, motor="torch", backbone="vit", dispositivo=None, con_mano=True):
        self.motor = motor
        if motor == "torch":
            import torch
            from .modelo import cargar_modelo
            self.torch = torch
            self.disp = torch.device(dispositivo or ("cuda" if torch.cuda.is_available() else "cpu"))
            self.modelo, meta = cargar_modelo(backbone, self.disp)
        else:
            meta = json.load(open(config.MODELOS / "etiquetas.json", encoding="utf-8"))
            if motor == "onnx":
                import onnxruntime as ort
                prov = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider")
                        if p in ort.get_available_providers()]
                self.sesion = ort.InferenceSession(str(config.MODELOS / f"asl_{backbone}.onnx"), providers=prov)
            elif motor == "openvino":
                import openvino as ov
                core = ov.Core()
                self.compilado = core.compile_model(str(config.MODELOS / "openvino" / f"asl_{backbone}.xml"),
                                                    dispositivo or "CPU")
            else:
                raise ValueError(motor)
        self.clases = meta["clases"]; self.tam = meta["tam"]
        self.media = np.array(meta["media"], dtype=np.float32); self.desv = np.array(meta["desv"], dtype=np.float32)
        self.recortador = None
        if con_mano:
            try:
                from .mano import RecortadorMano
                self.recortador = RecortadorMano(modo="video", confianza=0.5)
            except Exception as exc:
                print(
                    "MediaPipe no pudo iniciarse; se continuará con clasificación "
                    f"de la imagen completa. Detalle: {type(exc).__name__}: {exc}",
                    flush=True,
                )

    def _tensor(self, img):
        a = np.asarray(img.convert("RGB").resize((self.tam, self.tam), Image.BILINEAR), dtype=np.float32) / 255
        a = (a - self.media) / self.desv
        return a.transpose(2, 0, 1)[None].astype(np.float32)

    def probabilidades(self, img):
        x = self._tensor(img)
        if self.motor == "torch":
            with self.torch.no_grad():
                logits = self.modelo(self.torch.from_numpy(x).to(self.disp)).float().cpu().numpy()[0]
        elif self.motor == "onnx":
            logits = self.sesion.run(None, {"imagen": x})[0][0]
        else:
            logits = self.compilado(x)[0][0]
        e = np.exp(logits - logits.max())
        return e / e.sum()

    def predecir_cuadro(self, rgb):
        """rgb: arreglo (alto, ancho, 3) de la cámara. Devuelve un diccionario con la letra, la confianza,
        el top 3, la caja de la mano y el recorte usado."""
        from .mano import caja_cuadrada, preparar_imagen
        img = Image.fromarray(rgb)
        puntos = self.recortador.detectar(rgb) if self.recortador else None
        if self.recortador and puntos is None:
            return {"letra": "nothing", "confianza": 1.0, "top3": [("nothing", 1.0)], "caja": None, "puntos": None, "recorte": None}
        caja = caja_cuadrada(puntos, img.width, img.height) if puntos is not None else None
        recorte, _ = preparar_imagen(img.crop(caja) if caja else img, None, quitar_marco=False, tam=self.tam)
        p = self.probabilidades(recorte)
        orden = np.argsort(-p)[:3]
        return {"letra": self.clases[orden[0]], "confianza": float(p[orden[0]]),
                "top3": [(self.clases[i], float(p[i])) for i in orden], "caja": caja, "puntos": puntos, "recorte": recorte}


class Estabilizador:
    """Convierte predicciones cuadro a cuadro en texto.

    Una letra se acepta cuando aparece en al menos MIN_VOTOS de los últimos VENTANA_ESTABLE cuadros
    con confianza media >= MIN_CONFIANZA. Para repetir la MISMA letra (por ejemplo, la LL) hay que
    retirar la mano o cambiar de seña antes. «space» agrega un espacio y «del» borra la última letra.
    """
    def __init__(self, ventana=config.VENTANA_ESTABLE, votos=config.MIN_VOTOS, confianza=config.MIN_CONFIANZA):
        self.hist = deque(maxlen=ventana); self.votos = votos; self.min_conf = confianza
        self.texto = ""; self.bloqueada = None; self.vacios = 0

    def actualizar(self, letra, conf):
        # 5 cuadros seguidos sin mano = la mano se retiró: se desbloquea la última letra
        self.vacios = self.vacios + 1 if letra == "nothing" else 0
        if self.vacios >= 5:
            self.bloqueada = None; self.hist.clear()
            return None
        self.hist.append((letra, conf))
        if len(self.hist) < self.hist.maxlen:
            return None
        cuenta = Counter(l for l, _ in self.hist)
        top, n = cuenta.most_common(1)[0]
        conf_media = np.mean([c for l, c in self.hist if l == top])
        if n < self.votos or conf_media < self.min_conf or top == "nothing":
            return None
        if top == self.bloqueada:
            return None
        self.bloqueada = top
        if top == "space":
            self.texto += " "
        elif top == "del":
            self.texto = self.texto[:-1]
        else:
            self.texto += top
        return top

    def progreso(self):
        """Fracción (0-1) de votos de la letra dominante, para dibujar una barra de avance."""
        if not self.hist:
            return 0.0
        top, n = Counter(l for l, _ in self.hist).most_common(1)[0]
        return 0.0 if top in ("nothing", self.bloqueada) else min(1.0, n / self.votos)

    def limpiar(self):
        self.texto = ""; self.hist.clear(); self.bloqueada = None; self.vacios = 0
