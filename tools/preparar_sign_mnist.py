"""Importa la particion de entrenamiento de ASL-MNIST CC0 al manifiesto local."""
import hashlib
import json
import os
import sys
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.preparar_datos import cargar_manifiesto

DATASET_URL = "https://huggingface.co/datasets/Royi/AmericanSignLanguageMNIST"
KAGGLE_URL = "https://www.kaggle.com/datasets/datamunge/sign-language-mnist"
PARQUET_URL = (
    "https://huggingface.co/datasets/Royi/AmericanSignLanguageMNIST/"
    "resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"
)
PARQUET_SHA256 = "cb2bd9b64c51d8643baaf1c4a76b51498b95bba006c6e1df8ff0d20ddf49345c"
ROWS_TRAIN = 27455
ROWS_TEST = 7172
PROP_VAL = 0.15
SEED = 42
SOURCE = "Sign Language MNIST (Royi; CC0-1.0)"


def _descargar(ruta):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    if not ruta.exists():
        temporal = ruta.with_suffix(ruta.suffix + ".part")
        try:
            urlretrieve(PARQUET_URL, temporal)
            os.replace(temporal, ruta)
        finally:
            temporal.unlink(missing_ok=True)
    digest = hashlib.sha256(ruta.read_bytes()).hexdigest()
    if digest != PARQUET_SHA256:
        raise ValueError(f"SHA-256 inesperado para {ruta}: {digest}")
    return digest


def _particionar(labels, source_splits):
    labels = np.asarray(labels, dtype=np.int64)
    source_splits = np.asarray(source_splits)
    expected_labels = set(range(9)) | set(range(10, 25))
    if set(labels.tolist()) != expected_labels:
        raise ValueError("El dataset no tiene el mapeo de 24 letras esperado.")
    if set(source_splits.tolist()) != {"Train", "Test"}:
        raise ValueError("Las particiones de origen no son las esperadas.")
    if int(np.sum(source_splits == "Train")) != ROWS_TRAIN:
        raise ValueError("El numero de ejemplos de entrenamiento no coincide.")
    if int(np.sum(source_splits == "Test")) != ROWS_TEST:
        raise ValueError("El numero de ejemplos de prueba no coincide.")

    rng = np.random.default_rng(SEED)
    val_indices = set()
    for label in sorted(expected_labels):
        indices = np.flatnonzero((source_splits == "Train") & (labels == label))
        count = max(1, round(len(indices) * PROP_VAL))
        val_indices.update(rng.permutation(indices)[:count].tolist())
    return val_indices


def importar():
    raw = config.DATA_RAW / "sign_language_mnist" / "Royi_AmericanSignLanguageMNIST_v1.parquet"
    digest = _descargar(raw)
    parquet = pq.ParquetFile(raw)
    schema = parquet.schema_arrow
    pixel_columns = [f"pixel{i}" for i in range(1, 785)]
    required = {"label", "datasetType", *pixel_columns}
    if not required.issubset(schema.names):
        raise ValueError("El Parquet no contiene las columnas pixel/label esperadas.")

    index = pq.read_table(raw, columns=["label", "datasetType"])
    labels = index.column("label").to_numpy(zero_copy_only=False)
    source_splits = np.asarray(index.column("datasetType").to_pylist())
    val_indices = _particionar(labels, source_splits)

    manifest_path = config.DATA_PROC / "manifiesto.csv"
    original = cargar_manifiesto()
    if "fuente" not in original:
        original["fuente"] = "ASL Alphabet (grassknoted; GPL-2)"
    if "particion_fuente" not in original:
        original["particion_fuente"] = "asl_alphabet_train"
    original = original[original["fuente"] != SOURCE].copy()

    new_rows = []
    counts = {"train": {}, "val": {}}
    train_hashes, test_hashes = set(), set()
    pixel_indices = [schema.get_field_index(name) for name in pixel_columns]
    row_offset = 0

    for batch in parquet.iter_batches(
        batch_size=256,
        columns=["label", "datasetType", *pixel_columns],
    ):
        batch_labels = batch.column(batch.schema.get_field_index("label")).to_numpy(
            zero_copy_only=False
        )
        batch_splits = batch.column(batch.schema.get_field_index("datasetType")).to_pylist()
        pixels = np.column_stack(
            [
                batch.column(batch.schema.get_field_index(name)).to_numpy(
                    zero_copy_only=False
                )
                for name in pixel_columns
            ]
        ).astype(np.uint8, copy=False)

        for offset, (label, source_split) in enumerate(zip(batch_labels, batch_splits)):
            row_index = row_offset + offset
            image_hash = hashlib.sha256(pixels[offset].tobytes()).digest()
            if source_split != "Train":
                test_hashes.add(image_hash)
                continue
            train_hashes.add(image_hash)
            letter = chr(ord("A") + int(label))
            if letter not in config.IDX:
                raise ValueError(f"Etiqueta ASL no reconocida: {label}")
            subset = "val" if row_index in val_indices else "train"
            relative = Path("sign_mnist") / subset / letter / f"mnist_{row_index:05d}.png"
            destination = config.DATA_PROC / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(pixels[offset].reshape(28, 28)).save(destination, format="PNG")
            new_rows.append(
                {
                    "ruta": str(relative),
                    "clase": letter,
                    "etiqueta": config.IDX[letter],
                    "conjunto": subset,
                    "numero": row_index,
                    "mano_detectada": False,
                    "preprocesamiento": "sin MediaPipe",
                    "fuente": SOURCE,
                    "particion_fuente": "Train",
                }
            )
            counts[subset][letter] = counts[subset].get(letter, 0) + 1
        row_offset += len(batch_labels)

    if len(new_rows) != ROWS_TRAIN or row_offset != ROWS_TRAIN + ROWS_TEST:
        raise ValueError("El numero de imagenes importadas no coincide con los splits de origen.")
    combined = pd.concat([original, pd.DataFrame(new_rows)], ignore_index=True)
    if not combined["ruta"].map(lambda p: (config.DATA_PROC / p).is_file()).all():
        raise FileNotFoundError("Falta al menos una imagen referenciada por el manifiesto.")

    temporal = manifest_path.with_suffix(".csv.tmp")
    combined.to_csv(temporal, index=False)
    os.replace(temporal, manifest_path)

    report = {
        "dataset": "Sign Language MNIST",
        "mirror": DATASET_URL,
        "original_source": KAGGLE_URL,
        "license": "CC0-1.0 (public domain, per dataset card)",
        "version": 1,
        "sha256_parquet": digest,
        "source_rows": {"train": ROWS_TRAIN, "test_held_out": ROWS_TEST},
        "integrity_checks": {
            "exact_duplicate_pixel_images_across_source_splits": len(
                train_hashes & test_hashes
            )
        },
        "imported_rows": {"train": len(new_rows) - len(val_indices), "val": len(val_indices)},
        "val_fraction_from_train": PROP_VAL,
        "seed": SEED,
        "classes": sorted({chr(ord("A") + i) for i in (set(range(9)) | set(range(10, 25)))}),
        "per_class": counts,
        "test_usage": "The provided Test split is excluded from the training manifest and held for one final diagnostic evaluation.",
        "limitations": [
            "28x28 grayscale images; the model resizes them to its 224x224 input.",
            "Contains only static letters A-I and K-Y; J and Z require motion and are absent.",
            "The original dataset is augmented from a limited set of source images; its split is not signer-independent.",
        ],
    }
    report_path = config.REPORTES / "dataset_sign_mnist.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"Imported {len(new_rows):,} source-train images "
        f"({report['imported_rows']['train']:,} train, {len(val_indices):,} validation)."
    )
    print(f"Held out {ROWS_TEST:,} source-test images. Manifest: {manifest_path}")
    return report


if __name__ == "__main__":
    importar()
