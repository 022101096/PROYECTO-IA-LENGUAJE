"""Baja de WLASL los videos de las señas de src/vocabulario.json (data/wlasl_v2)."""
import json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from descargar_wlasl import RAIZ, _samples
from huggingface_hub import hf_hub_download

vocab = json.loads((RAIZ / "src" / "vocabulario.json").read_text(encoding="utf-8"))
mapa = {w: s["id"] for s in vocab["senas"] for w in s["wlasl"]}
destino = RAIZ / "data" / "wlasl_v2"
filas = [(m["filepath"], mapa[m["gloss"]["label"]]) for m in _samples() if m.get("gloss", {}).get("label") in mapa]

def bajar(f):
    for k in range(6):
        try:
            hf_hub_download("Voxel51/WLASL", f[0], repo_type="dataset", local_dir=destino)
            return f
        except Exception as e:
            err = e; time.sleep(60 * (k + 1))
    print("fallo", f, str(err)[:120], flush=True)

with ThreadPoolExecutor(6) as ex:
    ok = [r for r in ex.map(bajar, filas) if r]
(destino / "lista.json").write_text(json.dumps(ok))
print("FIN", len(ok), "de", len(filas))
