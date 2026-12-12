"""Mapas de atención del Vision Transformer (attention rollout, Abnar y Zuidema, 2020).

Muestra en qué parches de la imagen se fijó el token [CLS] para decidir la letra.
"""
import numpy as np
import torch


@torch.no_grad()
def attention_rollout(modelo_vit, x, descartar=0.0):
    """modelo_vit: ClasificadorASL con BackboneViT cargado en modo eager.
    x: tensor (1, 3, 224, 224). Devuelve (mapa 14x14 normalizado 0-1, logits)."""
    cls, atenciones = modelo_vit.backbone(x, output_attentions=True)
    logits = modelo_vit.cabeza(cls)
    resultado = None
    for a in atenciones:                      # (1, cabezas, 197, 197)
        a = a.mean(dim=1)[0]                  # promedio de cabezas
        if descartar > 0:
            plano = a.flatten(); k = int(plano.numel() * descartar)
            if k > 0:
                idx = plano.topk(k, largest=False).indices; plano[idx] = 0
        a = a + torch.eye(a.size(-1), device=a.device)
        a = a / a.sum(dim=-1, keepdim=True)
        resultado = a if resultado is None else a @ resultado
    mascara = resultado[0, 1:]                # del [CLS] a los 196 parches
    lado = int(mascara.numel() ** 0.5)
    m = mascara.reshape(lado, lado).float().cpu().numpy()
    m = (m - m.min()) / (m.max() - m.min() + 1e-8)
    return m, logits


def superponer(img_pil, mapa, alfa=0.5):
    """Devuelve un arreglo RGB con el mapa de atención superpuesto a la imagen."""
    import matplotlib.cm as cm
    from PIL import Image
    img = np.asarray(img_pil.convert("RGB").resize((224, 224))).astype(np.float32) / 255
    m = np.asarray(Image.fromarray((mapa * 255).astype(np.uint8)).resize((224, 224), Image.BILINEAR)) / 255
    color = cm.jet(m)[..., :3]
    return np.clip((1 - alfa) * img + alfa * color, 0, 1)
