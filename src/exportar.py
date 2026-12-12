"""Fase 6: exportación del modelo completo (backbone + cabeza) para el despliegue.

- ONNX: se ejecuta con onnxruntime en cualquier PC, sin PyTorch.
- OpenVINO (opcional): permite usar la NPU Intel AI Boost o la GPU integrada.

Uso:  python -m src.exportar            (ONNX)
      python -m src.exportar --openvino (ONNX + OpenVINO)
"""
import argparse
import json

import numpy as np
import torch

from . import config
from .modelo import cargar_modelo


def exportar_onnx(backbone="vit"):
    modelo, ck = cargar_modelo(backbone, "cpu", eager=True)
    ruta = config.MODELOS / f"asl_{backbone}.onnx"
    x = torch.randn(1, 3, config.TAM_ENTRADA, config.TAM_ENTRADA)
    kw = dict(input_names=["imagen"], output_names=["logits"], opset_version=17,
              dynamic_axes={"imagen": {0: "lote"}, "logits": {0: "lote"}})
    try:  # exportador clásico (TorchScript), el más compatible con ViT
        torch.onnx.export(modelo, x, str(ruta), dynamo=False, **kw)
    except TypeError:  # versiones antiguas de PyTorch sin el argumento dynamo
        torch.onnx.export(modelo, x, str(ruta), **kw)
    except Exception as e:  # versiones nuevas sin el exportador clásico (requiere: pip install onnxscript)
        print("Exportador clásico no disponible, se usa dynamo:", str(e)[:120])
        torch.onnx.export(modelo, (x,), str(ruta), dynamo=True, input_names=["imagen"], output_names=["logits"],
                          dynamic_shapes={"x": {0: torch.export.Dim("lote", max=256)}})
    meta = {"backbone": backbone, "clases": ck["clases"], "tam": ck["tam"], "media": ck["media"], "desv": ck["desv"]}
    with open(config.MODELOS / "etiquetas.json", "w", encoding="utf-8") as fp:
        json.dump(meta, fp, ensure_ascii=False, indent=2)
    # Verificación: misma salida en PyTorch y en ONNX
    import onnxruntime as ort
    sesion = ort.InferenceSession(str(ruta), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = modelo(x).numpy()
    out = sesion.run(None, {"imagen": x.numpy()})[0]
    dif = float(np.abs(ref - out).max())
    print(f"ONNX guardado en {ruta} ({ruta.stat().st_size/1e6:.0f} MB). Diferencia máxima con PyTorch: {dif:.2e}")
    return ruta, dif


def exportar_openvino(backbone="vit"):
    import openvino as ov
    onnx = config.MODELOS / f"asl_{backbone}.onnx"
    modelo = ov.convert_model(str(onnx))
    destino = config.MODELOS / "openvino" / f"asl_{backbone}.xml"
    destino.parent.mkdir(parents=True, exist_ok=True)
    ov.save_model(modelo, str(destino), compress_to_fp16=True)
    print(f"OpenVINO guardado en {destino}. Dispositivos disponibles: {ov.Core().available_devices}")
    return destino


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="vit")
    ap.add_argument("--openvino", action="store_true")
    a = ap.parse_args()
    exportar_onnx(a.backbone)
    if a.openvino:
        exportar_openvino(a.backbone)
