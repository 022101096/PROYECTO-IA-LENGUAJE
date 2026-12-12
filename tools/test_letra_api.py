import base64
import json
import time
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:7861"
RAIZ = Path(__file__).resolve().parent.parent
imagen = base64.b64encode((RAIZ / "data/processed/test/A/A2601.jpg").read_bytes()).decode()
cuerpo = {"imagen": "data:image/jpeg;base64," + imagen}

for intento in range(3):
    inicio = time.perf_counter()
    req = urllib.request.Request(
        BASE + "/api/letra",
        data=json.dumps(cuerpo).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        datos = json.loads(r.read())
    print(f"intento {intento + 1}: {round(time.perf_counter() - inicio, 2)} s -> {datos['top']}")
