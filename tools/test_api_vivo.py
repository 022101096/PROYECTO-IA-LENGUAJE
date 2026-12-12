import json
import urllib.request

import numpy as np

BASE = "http://127.0.0.1:7861"


def post(path, obj):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(obj).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read())


def seq(offset=0.0, n=34):
    out = []
    for t in range(n):
        f = np.zeros(126, dtype=np.float32)
        for j in range(21):
            f[j * 3] = 0.35 + 0.20 * np.sin(t / 8 + j / 6) + offset
            f[j * 3 + 1] = 0.45 + 0.15 * np.cos(t / 9 + j / 5)
            f[j * 3 + 2] = 0.0
        out.append(f.tolist())
    return out


s1 = seq(0.0)
s2 = seq(0.25)
for _ in range(3):
    print("ensenar", post("/api/ensenar", {"palabra": "prueba", "seq": s1})["ejemplos"])
print("igual:", post("/api/palabra", {"seq": s1}))
print("distinto:", post("/api/palabra", {"seq": s2}))
print("plantillas:", urllib.request.urlopen(BASE + "/api/plantillas").read().decode())
