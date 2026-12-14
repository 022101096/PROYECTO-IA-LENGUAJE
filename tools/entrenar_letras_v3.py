"""Letras A-Z con varias personas y ambas manos (reemplaza a entrenar_letras_manos.py).

Fuentes: letras_landmarks_full2.json (1 persona), ASL-HG (10 personas) y ASLNow.
Se mide con personas que NO están en el entrenamiento (ASL-HG P9 y P10) y con un
tercio de ASLNow. Con --final se entrena además con todo antes de guardar.
"""
import argparse, json, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from torch import nn

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from src.letras_manos import _red, normalizar_mano  # noqa: E402

CLASES = [chr(65 + i) for i in range(26)]
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def rasgos(p):
    """Versión por lotes (N,21,3) de src.letras_manos.normalizar_mano."""
    p = p - p[:, :1]
    esc = p[:, 9, :2].norm(dim=1).clamp(min=1e-4)
    p = (p / esc[:, None, None]).clamp(-4, 4)
    d = lambda a, b: (p[:, a] - p[:, b]).norm(dim=1)
    f = [d(4, t) for t in (8, 12, 16, 20)]
    f += [d(a, b) for a, b in ((4, 8), (8, 12), (12, 16), (16, 20))]
    f += [d(0, t) for t in (8, 12, 16, 20)]
    def ang(a, b, c):
        u, v = p[:, a] - p[:, b], p[:, c] - p[:, b]
        return (u * v).sum(1) / (u.norm(dim=1) * v.norm(dim=1)).clamp(min=1e-6)
    for a, b, c, e in ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)):
        f += [ang(a, b, c), ang(b, c, e)]
    n = torch.cross(p[:, 5] - p[:, 0], p[:, 17] - p[:, 0], dim=1)
    n = n / n.norm(dim=1, keepdim=True).clamp(min=1e-6)
    return torch.cat([p.reshape(len(p), -1), torch.stack(f, 1), n], 1)


def aumentar(p):
    """Espejo (zurdos), giro 3D de la muñeca, proporción de cámara y ruido."""
    n = len(p); r = lambda a, b: torch.rand(n, device=p.device) * (b - a) + a
    p = p - p[:, :1]
    p = p / p[:, 9, :2].norm(dim=1).clamp(min=1e-4)[:, None, None]
    p = p * torch.stack([torch.where(torch.rand(n, device=p.device) < .5, -1., 1.), torch.ones(n, device=p.device),
                         torch.ones(n, device=p.device)], 1)[:, None]
    for (i, j), g in (((0, 1), 18), ((0, 2), 25), ((1, 2), 18)):
        t = torch.deg2rad(r(-g, g)); c, s = t.cos()[:, None], t.sin()[:, None]
        a, b = p[..., i].clone(), p[..., j].clone()
        p = p.clone(); p[..., i] = c * a - s * b; p[..., j] = s * a + c * b
    p = p * torch.stack([r(.88, 1.14), r(.94, 1.06), r(.6, 1.4)], 1)[:, None]
    return p + torch.randn_like(p) * torch.tensor([.02, .02, .03], device=p.device) * r(0, 1)[:, None, None]


def tta(redes, p):
    sal = 0
    for esp in (1., -1.):
        q = p * torch.tensor([esp, 1., 1.], device=p.device)
        for g in (-8, 0, 8):
            t = np.deg2rad(g); m = q.clone()
            m[..., 0] = np.cos(t) * q[..., 0] - np.sin(t) * q[..., 1]
            m[..., 1] = np.sin(t) * q[..., 0] + np.cos(t) * q[..., 1]
            for red in redes: sal = sal + red(rasgos(m)).softmax(1)
    return sal / (6 * len(redes))


def entrenar(p, y, peso, pasos, semilla):
    torch.manual_seed(semilla)
    red = _red(26).to(DEV)
    opt = torch.optim.AdamW(red.parameters(), 3e-3, weight_decay=1e-2)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=pasos)
    crit = nn.CrossEntropyLoss(label_smoothing=.08)
    for _ in range(pasos):
        i = torch.multinomial(peso, 512, replacement=True)
        perdida = crit(red(rasgos(aumentar(p[i]))), y[i])
        opt.zero_grad(); perdida.backward(); opt.step(); plan.step()
    return red.eval()


def principal():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pasos", type=int, default=6000); ap.add_argument("--semillas", type=int, default=3)
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    D = [dict(d, persona="propio") for d in json.loads((RAIZ / "reports/letras_landmarks_full2.json").read_text())]
    D += json.loads((RAIZ / "data/letras_extra.json").read_text())
    D = [d for d in D if d["clase"] in CLASES and d.get("landmarks")]
    p = torch.tensor(np.array([d["landmarks"] for d in D], np.float32), device=DEV)
    y = torch.tensor([CLASES.index(d["clase"]) for d in D], device=DEV)
    ref = normalizar_mano(p[5].cpu().numpy()); assert np.allclose(ref, rasgos(p[5:6])[0].cpu().numpy(), atol=1e-3)
    azar = np.random.default_rng(3).random(len(D))
    fuente = np.array([d["persona"] for d in D])
    prueba = {"P9": fuente == "HG_P9", "P10": fuente == "HG_P10", "ASLNow": (fuente == "now") & (azar < .34),
              "propio": np.array([d["persona"] == "propio" and d["split"] == "test" for d in D])}
    fuera = np.any(list(prueba.values()), axis=0)
    # Cada (persona, letra) pesa parecido; ASLNow reúne a muchas personas y pesa más.
    def pesos(masc):
        c = Counter((f, int(l)) for f, l, m in zip(fuente, y.cpu(), masc) if m)
        return torch.tensor([(6. if f == "now" else 1.) / c[(f, int(l))] if m else 0. for f, l, m in zip(fuente, y.cpu(), masc)], device=DEV)
    w = pesos(~fuera); t0 = time.time()
    redes = [entrenar(p, y, w, a.pasos, s) for s in range(a.semillas)]
    rep = {"medido_con": "personas fuera del entrenamiento (P9, P10); ASLNow es reparto al azar"}
    with torch.no_grad():
        for n, m in prueba.items():
            q = tta(redes, p[torch.tensor(m, device=DEV)]); yy = y[torch.tensor(m, device=DEV)]; pr = q.argmax(1)
            rep[n] = {"n": len(yy), "top1": round((pr == yy).float().mean().item(), 4),
                      "top3": round((q.topk(3).indices == yy[:, None]).any(1).float().mean().item(), 4)}
            mal = Counter(CLASES[i] + "→" + CLASES[j] for i, j in zip(yy.tolist(), pr.tolist()) if i != j).most_common(8)
            print(n, rep[n], mal, flush=True); rep[n]["errores"] = mal
    if a.final:
        redes = [entrenar(p, y, pesos(np.ones(len(D), bool)), a.pasos, s) for s in range(a.semillas)]
        est = [{k: v.cpu() for k, v in r.state_dict().items()} for r in redes]
        nuevo = (rep["P9"]["top1"] + rep["P10"]["top1"]) / 2
        torch.save({"clases": CLASES, "estado": est[0], "estados": est, "dim_entrada": 88, "exactitud": nuevo,
                    "espejo_tta": True, "fuente": "propio + ASL-HG + ASLNow"}, RAIZ / "models/letras_manos.pt")
        (RAIZ / "reports/letras_v3.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(round(time.time() - t0), "s")


if __name__ == "__main__":
    principal()
