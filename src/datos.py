"""Conjuntos de datos de PyTorch y transformaciones (aumento de datos)."""
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from . import config
from .preparar_datos import cargar_manifiesto


def transformaciones(backbone="vit", entrenamiento=False):
    _, _, media, desv = config.BACKBONES[backbone]
    norm = [T.ToTensor(), T.Normalize(media, desv)]
    if entrenamiento:
        return T.Compose([
            T.RandomResizedCrop(config.TAM_ENTRADA, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
            T.RandomAffine(degrees=8, translate=(0.05, 0.05), scale=(0.95, 1.05)),
            T.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.25, hue=0.02),
            *norm])
    return T.Compose([T.Resize((config.TAM_ENTRADA, config.TAM_ENTRADA)), *norm])


class ASLDataset(Dataset):
    def __init__(self, df, transform):
        self.rutas = [config.DATA_PROC / r for r in df.ruta]
        self.etiquetas = df.etiqueta.tolist()
        self.transform = transform

    def __len__(self):
        return len(self.rutas)

    def __getitem__(self, i):
        img = Image.open(self.rutas[i]).convert("RGB")
        return self.transform(img), self.etiquetas[i]


class ListaImagenes(Dataset):
    """Imágenes PIL ya cargadas (prueba original de Kaggle o fotos propias)."""
    def __init__(self, imagenes, etiquetas, transform):
        self.imagenes, self.etiquetas, self.transform = imagenes, etiquetas, transform

    def __len__(self):
        return len(self.imagenes)

    def __getitem__(self, i):
        return self.transform(self.imagenes[i]), self.etiquetas[i]


def cargadores(backbone="vit", batch=config.BATCH, workers=config.NUM_WORKERS, aumentar=True):
    df = cargar_manifiesto()
    pin = torch.cuda.is_available()
    out = {}
    for conjunto in ("train", "val", "test"):
        sub = df[df.conjunto == conjunto]
        tf = transformaciones(backbone, entrenamiento=(conjunto == "train" and aumentar))
        out[conjunto] = DataLoader(ASLDataset(sub, tf), batch_size=batch, shuffle=(conjunto == "train"),
                                   num_workers=workers, pin_memory=pin,
                                   persistent_workers=workers > 0, drop_last=False)
    return out
