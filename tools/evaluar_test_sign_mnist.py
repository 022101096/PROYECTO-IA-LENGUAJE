"""Evalúa una sola vez el split de prueba reservado de Sign Language MNIST."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.datos import ListaImagenes, transformaciones
from src.evaluar import predecir
from src.modelo import cargar_modelo


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fp:
        for bloque in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(bloque)
    return digest.hexdigest()


def _cargar_split_test(parquet_path, expected_sha256):
    if _sha256(parquet_path) != expected_sha256:
        raise ValueError("El SHA-256 del Parquet no coincide con la fuente registrada.")
    parquet = pq.ParquetFile(parquet_path)
    pixel_columns = [f"pixel{i}" for i in range(1, 785)]
    required = {"label", "datasetType", *pixel_columns}
    if not required.issubset(parquet.schema_arrow.names):
        raise ValueError("Faltan columnas requeridas en el Parquet.")

    images, labels = [], []
    for batch in parquet.iter_batches(
        batch_size=256, columns=["label", "datasetType", *pixel_columns]
    ):
        source_splits = batch.column(batch.schema.get_field_index("datasetType")).to_pylist()
        batch_labels = batch.column(batch.schema.get_field_index("label")).to_numpy(
            zero_copy_only=False
        )
        test_offsets = [i for i, split in enumerate(source_splits) if split == "Test"]
        if not test_offsets:
            continue
        pixels = np.column_stack(
            [
                batch.column(batch.schema.get_field_index(name)).to_numpy(
                    zero_copy_only=False
                )
                for name in pixel_columns
            ]
        ).astype(np.uint8, copy=False)
        for offset in test_offsets:
            label = int(batch_labels[offset])
            letter = chr(ord("A") + label)
            if letter not in config.IDX:
                raise ValueError(f"Etiqueta no reconocida en el split Test: {label}")
            image = Image.fromarray(pixels[offset].reshape(28, 28)).convert("RGB")
            images.append(image)
            labels.append(config.IDX[letter])

    if len(images) != 7172:
        raise ValueError(f"Se esperaban 7.172 imágenes de prueba; se encontraron {len(images)}.")
    if set(labels) != {config.IDX[c] for c in "ABCDEFGHI"} | {
        config.IDX[c] for c in "KLMNOPQRSTUVWXY"
    }:
        raise ValueError("El split Test no contiene exactamente las 24 clases estáticas.")
    return images, labels


def evaluar(workers=4, batch_size=32):
    config.asegurar_carpetas()
    output = config.REPORTES / "evaluacion_sign_mnist_test.json"
    if output.exists():
        raise FileExistsError(
            f"{output} ya existe; el conjunto reservado ya fue evaluado y no se repetirá."
        )

    source_info_path = config.REPORTES / "dataset_sign_mnist.json"
    source_info = json.loads(source_info_path.read_text(encoding="utf-8"))
    parquet_path = (
        config.DATA_RAW
        / "sign_language_mnist"
        / "Royi_AmericanSignLanguageMNIST_v1.parquet"
    )
    images, labels = _cargar_split_test(
        parquet_path, source_info["sha256_parquet"]
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = cargar_modelo("vit", device)
    checkpoint_path = config.ruta_checkpoint("vit")
    loader = DataLoader(
        ListaImagenes(images, labels, transformaciones("vit")),
        batch_size=batch_size,
        num_workers=workers,
        pin_memory=device.type == "cuda",
    )
    y_true, y_pred, _ = predecir(model, loader, device)
    target_labels = sorted(set(y_true.tolist()))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=target_labels,
        average="macro",
        zero_division=0,
    )
    results = {
        "exactitud": float(accuracy_score(y_true, y_pred)),
        "precision_macro_24_clases": float(precision),
        "exhaustividad_macro_24_clases": float(recall),
        "f1_macro_24_clases": float(f1),
        "predicciones_fuera_de_clases_presentes": int(
            np.count_nonzero(~np.isin(y_pred, target_labels))
        ),
        "n": int(len(y_true)),
    }
    report = classification_report(
        y_true,
        y_pred,
        labels=range(config.NUM_CLASES),
        target_names=config.CLASES,
        output_dict=True,
        zero_division=0,
    )
    confusion = confusion_matrix(
        y_true,
        y_pred,
        labels=range(config.NUM_CLASES),
    )
    confusion_path = config.FIGURAS / "evaluacion_sign_mnist_test_confusion.png"
    fig, ax = plt.subplots(figsize=(10, 9))
    image = ax.imshow(confusion, cmap="Blues", vmin=0)
    ax.set_xticks(range(config.NUM_CLASES))
    ax.set_xticklabels(config.CLASES, rotation=90, fontsize=8)
    ax.set_yticks(range(config.NUM_CLASES))
    ax.set_yticklabels(config.CLASES, fontsize=8)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Etiqueta real")
    ax.set_title("Matriz de confusión — Sign Language MNIST, test reservado")
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(confusion_path, dpi=150)
    plt.close(fig)

    f1_path = config.FIGURAS / "evaluacion_sign_mnist_test_f1.png"
    class_f1 = [report[config.CLASES[index]]["f1-score"] for index in target_labels]
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(
        [config.CLASES[index] for index in target_labels],
        class_f1,
        color=["#E76F51" if score < 0.9 else "#2A9D8F" for score in class_f1],
    )
    ax.axhline(0.9, color="black", linestyle="--", linewidth=0.8)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("F1")
    ax.set_title("F1 por letra — Sign Language MNIST, test reservado")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(f1_path, dpi=150)
    plt.close(fig)

    pd.DataFrame(report).T.round(4).to_csv(
        config.TABLAS / "evaluacion_sign_mnist_test_por_clase.csv"
    )
    result = {
        "dataset": "Sign Language MNIST",
        "evaluated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source": source_info["mirror"],
        "original_source": source_info["original_source"],
        "license": source_info["license"],
        "split": "Test oficial reservado; excluido de train y validación",
        "target_classes": [config.CLASES[index] for index in target_labels],
        "n": len(y_true),
        "checkpoint": str(checkpoint_path.relative_to(config.RAIZ)),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "checkpoint_epoch": checkpoint.get("extra", {}).get("epoca"),
        "checkpoint_validation_accuracy": checkpoint.get("extra", {}).get(
            "exactitud_val"
        ),
        "metrics": results,
        "per_class": report,
        "confusion_figure": str(confusion_path.relative_to(config.RAIZ)),
        "f1_figure": str(f1_path.relative_to(config.RAIZ)),
        "selection_policy": (
            "Checkpoint seleccionado exclusivamente por validación; este split se "
            "evalúa una sola vez como diagnóstico final."
        ),
        "limitations": source_info["limitations"],
    }
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"metrics": results, "report": str(output)}, ensure_ascii=False))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    evaluar(workers=args.workers, batch_size=args.batch)
