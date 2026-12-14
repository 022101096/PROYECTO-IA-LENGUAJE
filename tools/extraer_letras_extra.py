"""Landmarks de letras de ASL-HG (10 personas) y ASLNow (varias personas).

Salida: data/letras_extra.json con el formato de letras_landmarks_full2.json más
el campo ``persona``. Así se puede medir con personas que el modelo no ha visto.
"""
import io, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
_det = None

def detector():
    global _det
    if _det is None:
        from mediapipe.tasks import python as p
        from mediapipe.tasks.python import vision as v
        b = (RAIZ / "models/hand_landmarker.task").read_bytes()
        _det = v.HandLandmarker.create_from_options(v.HandLandmarkerOptions(
            base_options=p.BaseOptions(model_asset_buffer=b), num_hands=1, min_hand_detection_confidence=0.25))
    return _det

def procesar(a):
    import mediapipe as mp
    from PIL import Image
    datos, nombre, clase, split = a
    im = Image.open(io.BytesIO(datos)).convert("RGB")
    # Margen: las fotos vienen recortadas al ras y el detector necesita contexto.
    w, h = im.size; m = int(max(w, h) * .25); L = max(w, h) + 2 * m
    c = Image.new("RGB", (L, L), (127, 127, 127)); c.paste(im, ((L - w) // 2, (L - h) // 2))
    if L < 320: c = c.resize((320, 320))
    r = detector().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.array(c)))
    if not r.hand_landmarks: return None
    return {"clase": clase, "archivo": nombre, "split": split, "persona": "HG_" + nombre.split("_")[0],
            "landmarks": [[round(q.x, 5), round(q.y, 5), round(q.z, 5)] for q in r.hand_landmarks[0]],
            "handedness": r.handedness[0][0].category_name}

if __name__ == "__main__":
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    tareas = []
    for parte in ("train", "test"):
        t = pq.read_table(hf_hub_download("juanjodurillo/asl-hg", f"data/{parte}-00000-of-00001.parquet", repo_type="dataset"))
        meta = json.loads(t.schema.metadata[b"huggingface"])["info"]["features"]
        nombres = meta["label"].get("names")
        for fila in t.to_pylist():
            c = nombres[fila["label"]] if nombres else str(fila["label"])
            im = fila["image"]; n = fila.get("filename") or im.get("path") or ""
            if len(c) == 1 and c.isalpha(): tareas.append((im["bytes"], Path(n).name, c.upper(), parte))
    print(len(tareas), "fotos de letras", tareas[0][1:], flush=True)
    with ProcessPoolExecutor(8) as ex:
        sal = [r for r in ex.map(procesar, tareas, chunksize=100) if r]
    print("ASL-HG con mano:", len(sal), flush=True)
    d = RAIZ / "data/aslnow"  # git clone https://huggingface.co/datasets/sid220/asl-now-fingerspelling
    for f in d.glob("?/*.json"):
        q = json.loads(f.read_text())
        # ASLNow guarda x/ancho e y/alto de una webcam 4:3 sin corregir.
        if len(q) == 21:
            sal.append({"clase": f.parent.name, "archivo": f.name, "split": "now", "persona": "now",
                        "landmarks": [[p["x"], p["y"], p["z"]] for p in q]})
    (RAIZ / "data/letras_extra.json").write_text(json.dumps(sal))
    print("total", len(sal))
