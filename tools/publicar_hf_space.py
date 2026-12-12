"""Prepara y publica solo la aplicación y el modelo entrenado en un Hugging Face Space público.

Requiere autenticar previamente con `hf auth login` y definir HF_SPACE_ID=usuario/nombre-space.
Nunca se suben el dataset, las fotos de visitantes ni los modelos ONNX.
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from huggingface_hub import HfApi, get_token
from huggingface_hub.errors import HfHubHTTPError

from src import config


RAIZ = config.RAIZ
RUTA_ESTADO = config.REPORTES / "entrenamiento_estado.json"
RUTA_CHECKPOINT = config.ruta_checkpoint("vit")
FUENTE_DATASET = "https://www.kaggle.com/datasets/grassknoted/asl-alphabet"
FUENTE_SIGN_MNIST = "https://huggingface.co/datasets/Royi/AmericanSignLanguageMNIST"


def preparar_paquete(destino):
    if not RUTA_CHECKPOINT.exists():
        raise FileNotFoundError(f"No existe el checkpoint entrenado: {RUTA_CHECKPOINT}")
    if not RUTA_ESTADO.exists():
        raise FileNotFoundError(f"No existe el estado de entrenamiento: {RUTA_ESTADO}")

    with open(RUTA_ESTADO, encoding="utf-8") as fp:
        estado = json.load(fp)
    if estado.get("estado") != "completado" or estado.get("backbone") != "vit":
        raise RuntimeError("Solo se publica un entrenamiento ViT completado.")

    (destino / "app").mkdir(parents=True)
    (destino / "src").mkdir()
    (destino / "models").mkdir()
    (destino / "reports").mkdir()
    shutil.copy2(RAIZ / "app" / "app_web.py", destino / "app" / "app_web.py")
    for archivo in (RAIZ / "src").glob("*.py"):
        shutil.copy2(archivo, destino / "src" / archivo.name)
    shutil.copy2(RUTA_CHECKPOINT, destino / "models" / RUTA_CHECKPOINT.name)
    shutil.copy2(RUTA_ESTADO, destino / "reports" / RUTA_ESTADO.name)
    ruta_evaluacion = config.REPORTES / "evaluacion_vit.json"
    if ruta_evaluacion.exists():
        shutil.copy2(ruta_evaluacion, destino / "reports" / ruta_evaluacion.name)
    for nombre in ("dataset_sign_mnist.json", "evaluacion_sign_mnist_test.json"):
        ruta = config.REPORTES / nombre
        if ruta.exists():
            shutil.copy2(ruta, destino / "reports" / ruta.name)
    ruta_mano = config.MODELOS / "hand_landmarker.task"
    if ruta_mano.exists():
        shutil.copy2(ruta_mano, destino / "models" / ruta_mano.name)

    (destino / "README.md").write_text(
        "---\n"
        "title: Reconocimiento ASL con ViT\n"
        "emoji: 🤟\n"
        "colorFrom: blue\n"
        "colorTo: teal\n"
        "sdk: gradio\n"
        "sdk_version: 5.50.0\n"
        "python_version: 3.11\n"
        "app_file: app/app_web.py\n"
        "pinned: false\n"
        "---\n\n"
        "# Reconocimiento del alfabeto ASL\n\n"
        "Demo pública de señas estáticas ASL con un Vision Transformer entrenado localmente "
        "mediante transfer learning. La aplicación no traduce señas dinámicas ni lengua de señas peruana.\n\n"
        "La inferencia procesa la imagen completa sin detector automático; centra la mano y usa un fondo despejado.\n\n"
        f"Dataset principal: [{FUENTE_DATASET}]({FUENTE_DATASET}). "
        f"Dataset complementario CC0: [{FUENTE_SIGN_MNIST}]({FUENTE_SIGN_MNIST}). "
        "El dataset original y las imágenes de visitantes no forman parte de este Space.\n\n"
        "El alojamiento CPU gratuito puede entrar en reposo cuando está inactivo.\n",
        encoding="utf-8",
    )
    (destino / "requirements.txt").write_text(
        "--index-url https://download.pytorch.org/whl/cpu\n"
        "--extra-index-url https://pypi.org/simple\n"
        "torch\n"
        "torchvision\n"
        "numpy\n"
        "pandas>=2,<3\n"
        "matplotlib\n"
        "pillow<12\n"
        "transformers==4.57.6\n"
        "gradio==5.50.0\n",
        encoding="utf-8",
    )


def publicar(repo_id):
    token = get_token()
    if not token:
        raise RuntimeError("No hay sesión local de Hugging Face. Ejecuta `hf auth login` en PowerShell.")

    api = HfApi(token=token)
    try:
        api.create_repo(
            repo_id=repo_id,
            repo_type="space",
            space_sdk="gradio",
            private=False,
            exist_ok=True,
        )
    except HfHubHTTPError as exc:
        if getattr(exc.response, "status_code", None) == 402:
            raise RuntimeError(
                "Hugging Face rechazó crear el Space público: actualmente exige "
                "una suscripción PRO para Spaces Gradio CPU. No se contrató ningún plan."
            ) from exc
        raise
    api.update_repo_visibility(repo_id=repo_id, repo_type="space", private=False)
    with tempfile.TemporaryDirectory(prefix="asl-hf-space-") as carpeta:
        paquete = Path(carpeta)
        preparar_paquete(paquete)
        api.upload_folder(
            repo_id=repo_id,
            repo_type="space",
            folder_path=str(paquete),
            commit_message="Publicar demo ASL ViT entrenada localmente",
        )
    print(f"Space publicado: https://huggingface.co/spaces/{repo_id}")
    print(f"Enlace de la aplicación: https://{repo_id.replace('/', '-')}.hf.space")


if __name__ == "__main__":
    espacio = os.environ.get("HF_SPACE_ID", "").strip()
    if not espacio or "/" not in espacio:
        raise SystemExit("Define HF_SPACE_ID con el formato usuario/nombre-space.")
    publicar(espacio)
