"""Fase 4: modelo con TRANSFER LEARNING.

Un backbone preentrenado (Vision Transformer, o ResNet50 para comparar) se CONGELA por completo
y se entrena una cabeza de clasificación nueva de 29 salidas. El checkpoint también puede guardar
el backbone cuando se hace ajuste fino.
"""
import os

import torch
from torch import nn

from . import config


class BackboneViT(nn.Module):
    """Vision Transformer de Hugging Face. Devuelve el token [CLS] (768 valores)."""
    def __init__(self, nombre, eager=False):
        super().__init__()
        from transformers import ViTModel
        kw = {"attn_implementation": "eager"} if eager else {}
        try:
            self.vit = ViTModel.from_pretrained(nombre, add_pooling_layer=False, **kw)
        except TypeError:  # versiones antiguas de transformers
            self.vit = ViTModel.from_pretrained(nombre, add_pooling_layer=False)
        self.dim = self.vit.config.hidden_size

    def forward(self, x, output_attentions=False):
        out = self.vit(pixel_values=x, output_attentions=output_attentions)
        cls = out.last_hidden_state[:, 0]
        return (cls, out.attentions) if output_attentions else cls


class BackboneResNet(nn.Module):
    """ResNet50 de torchvision preentrenada en ImageNet (para la comparación con una CNN)."""
    def __init__(self, pesos="IMAGENET1K_V2"):
        super().__init__()
        from torchvision.models import resnet50, ResNet50_Weights
        self.net = resnet50(weights=getattr(ResNet50_Weights, pesos))
        self.dim = self.net.fc.in_features
        self.net.fc = nn.Identity()

    def forward(self, x):
        return self.net(x)


def construir_backbone(backbone="vit", eager=False):
    ident, tipo, _, _ = config.BACKBONES[backbone]
    m = BackboneViT(ident, eager=eager) if tipo == "vit" else BackboneResNet(ident)
    for p in m.parameters():          # TRANSFER LEARNING: backbone congelado
        p.requires_grad = False
    return m.eval()


def construir_cabeza(dim, num_clases=config.NUM_CLASES):
    return nn.Sequential(nn.LayerNorm(dim), nn.Dropout(0.1), nn.Linear(dim, num_clases))


class ClasificadorASL(nn.Module):
    """Modelo completo (backbone congelado + cabeza). Es el que se exporta y se usa en la aplicación."""
    def __init__(self, backbone, cabeza):
        super().__init__()
        self.backbone, self.cabeza = backbone, cabeza

    def forward(self, x):
        return self.cabeza(self.backbone(x))


def contar_parametros(modelo):
    total = sum(p.numel() for p in modelo.parameters())
    entrenables = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
    return total, entrenables


def guardar_cabeza(cabeza, backbone, dim, extra=None, ruta=None, backbone_state=None):
    ruta = ruta or config.ruta_checkpoint(backbone)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    _, _, media, desv = config.BACKBONES[backbone]
    datos = {"backbone": backbone, "dim": dim, "clases": config.CLASES, "tam": config.TAM_ENTRADA,
             "media": media, "desv": desv, "cabeza": cabeza.state_dict(), "extra": extra or {}}
    if backbone_state is not None:
        datos["backbone_state"] = {
            nombre: tensor.detach().cpu() for nombre, tensor in backbone_state.items()
        }
    temporal = ruta.with_name(ruta.name + ".tmp")
    torch.save(datos, temporal)
    os.replace(temporal, ruta)
    return ruta


def cargar_modelo(backbone="vit", dispositivo="cpu", eager=False, ruta=None):
    ruta = ruta or config.ruta_checkpoint(backbone)
    ck = torch.load(ruta, map_location="cpu", weights_only=True)
    bb = construir_backbone(ck["backbone"], eager=eager)
    if "backbone_state" in ck:
        bb.load_state_dict(ck["backbone_state"])
    cabeza = construir_cabeza(ck["dim"], len(ck["clases"]))
    cabeza.load_state_dict(ck["cabeza"])
    modelo = ClasificadorASL(bb, cabeza).to(dispositivo).eval()
    return modelo, ck
