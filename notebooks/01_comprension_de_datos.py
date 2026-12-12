# %% [markdown]
# # Fase 2 de CRISP-DM: Comprensión de los datos
#
# **Proyecto:** Sistema inteligente basado en arquitectura Transformer para el reconocimiento del alfabeto en lengua de señas
#
# **Dataset:** ASL Alphabet (Kaggle, `grassknoted/asl-alphabet`)
#
# Este notebook cubre las cuatro tareas de la fase 2 de CRISP-DM (Chapman et al., 2000):
#
# 1. **Recolección inicial de los datos:** origen, estructura y volumen.
# 2. **Descripción de los datos:** formato, resolución, modo de color y tamaño de los archivos.
# 3. **Exploración de los datos:** ejemplos por clase, imagen promedio, brillo, fondo, similitud entre clases y redundancia entre imágenes.
# 4. **Verificación de la calidad:** archivos dañados, duplicados exactos, balance de clases y cobertura del conjunto de prueba.
#
# Todas las figuras y tablas se guardan en `reports/` y el resumen numérico en `reports/resumen_eda.json`.

# %%
import os, re, json, time, hashlib, random
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

SEED = 42
random.seed(SEED); np.random.seed(SEED)

# Ruta del dataset descomprimido (se puede cambiar con la variable de entorno ASL_DATA)
DATA_ROOT = Path(os.environ.get("ASL_DATA", "../data/raw"))
TRAIN_DIR = DATA_ROOT / "asl_alphabet_train" / "asl_alphabet_train"
TEST_DIR = DATA_ROOT / "asl_alphabet_test" / "asl_alphabet_test"
REPORTS = Path(os.environ.get("ASL_REPORTS", "../reports"))
FIG = REPORTS / "figures"; TAB = REPORTS / "tablas"
FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)

MUESTRA_POR_CLASE = 300   # imágenes por clase para los análisis de píxeles
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 150, "font.size": 10})
resumen = {}
print("Carpeta de entrenamiento:", TRAIN_DIR.resolve(), "| existe:", TRAIN_DIR.exists())
print("Carpeta de prueba:", TEST_DIR.resolve(), "| existe:", TEST_DIR.exists())

# %% [markdown]
# ## 2.1 Recolección inicial de los datos
# Se recorre la estructura de carpetas: cada subcarpeta de entrenamiento es una clase.

# %%
def clave_natural(p):
    m = re.search(r"(\d+)", p.stem)
    return int(m.group(1)) if m else -1

clases = sorted([d.name for d in TRAIN_DIR.iterdir() if d.is_dir()])
archivos = {c: sorted([p for p in (TRAIN_DIR / c).iterdir() if p.is_file()], key=clave_natural) for c in clases}
conteo = pd.DataFrame({"clase": clases, "imagenes": [len(archivos[c]) for c in clases]})
total_train = int(conteo.imagenes.sum())
bytes_train = sum(p.stat().st_size for c in clases for p in archivos[c])
test_files = sorted([p for p in TEST_DIR.iterdir() if p.is_file()]) if TEST_DIR.exists() else []

resumen["num_clases"] = len(clases)
resumen["clases"] = clases
resumen["total_train"] = total_train
resumen["tamano_train_MB"] = round(bytes_train / 1e6, 1)
resumen["total_test"] = len(test_files)
resumen["min_por_clase"] = int(conteo.imagenes.min()); resumen["max_por_clase"] = int(conteo.imagenes.max())
conteo.to_csv(TAB / "conteo_por_clase.csv", index=False)

print(f"Clases: {len(clases)}")
print(f"Imágenes de entrenamiento: {total_train:,} ({bytes_train/1e6:.1f} MB)")
print(f"Imágenes de prueba: {len(test_files)}")
print(f"Mínimo / máximo por clase: {conteo.imagenes.min()} / {conteo.imagenes.max()}")
print(conteo.to_string(index=False))

# %%
fig, ax = plt.subplots(figsize=(12, 3.6))
ax.bar(conteo.clase, conteo.imagenes, color="#2A9D8F")
ax.set_title("Imágenes de entrenamiento por clase")
ax.set_ylabel("Número de imágenes"); ax.set_xlabel("Clase")
ax.spines[["top", "right"]].set_visible(False)
plt.xticks(rotation=60)
plt.tight_layout(); plt.savefig(FIG / "01_conteo_por_clase.png"); plt.show()

# %% [markdown]
# ## 2.2 Descripción de los datos
# Se leen los metadatos de **todas** las imágenes (formato, resolución, modo de color) y el tamaño de cada archivo.

# %%
t0 = time.time()
props = Counter(); tam_archivo = []; patron_ok = 0; patron_mal = []
for c in clases:
    for p in archivos[c]:
        with Image.open(p) as im:
            props[(im.format, im.size, im.mode)] += 1
        tam_archivo.append(p.stat().st_size / 1024)
        if re.fullmatch(re.escape(c) + r"\d+", p.stem): patron_ok += 1
        else: patron_mal.append(str(p.name))
tam_archivo = np.array(tam_archivo)
print(f"Metadatos leídos en {time.time()-t0:.1f} s")
for (fmt, size, mode), n in props.items():
    print(f"  formato={fmt}  resolución={size[0]}x{size[1]}  modo={mode}  ->  {n:,} imágenes")
print(f"Tamaño de archivo (KB): media={tam_archivo.mean():.1f}  mediana={np.median(tam_archivo):.1f}  min={tam_archivo.min():.1f}  max={tam_archivo.max():.1f}")
print(f"Nombres que siguen el patrón <clase><número>: {patron_ok:,} de {total_train:,}")
resumen["formatos"] = [{"formato": f, "ancho": s[0], "alto": s[1], "modo": m, "n": n} for (f, s, m), n in props.items()]
resumen["kb_media"] = round(float(tam_archivo.mean()), 1); resumen["kb_mediana"] = round(float(np.median(tam_archivo)), 1)
resumen["kb_min"] = round(float(tam_archivo.min()), 1); resumen["kb_max"] = round(float(tam_archivo.max()), 1)
resumen["nombres_patron_ok"] = patron_ok

# %%
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.hist(tam_archivo, bins=60, color="#1F3A5F")
ax.set_title("Distribución del tamaño de archivo"); ax.set_xlabel("KB"); ax.set_ylabel("Imágenes")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(FIG / "02_tamano_archivo.png"); plt.show()

# %% [markdown]
# ## 2.3 Exploración de los datos
# ### Ejemplos por clase
# Una imagen al azar de cada una de las 29 clases.

# %%
fig, axes = plt.subplots(3, 10, figsize=(15, 5))
for ax in axes.flat: ax.axis("off")
for ax, c in zip(axes.flat, clases):
    p = random.choice(archivos[c])
    ax.imshow(Image.open(p).convert("RGB")); ax.set_title(c, fontsize=11)
plt.suptitle("Una imagen aleatoria por clase", fontsize=13)
plt.tight_layout(); plt.savefig(FIG / "03_ejemplos_por_clase.png"); plt.show()

# %% [markdown]
# ### Variación dentro de una clase
# Doce imágenes de la clase **A** tomadas a lo largo de toda la secuencia (de la primera a la última).

# %%
c = "A"
idx = np.linspace(0, len(archivos[c]) - 1, 12).astype(int)
fig, axes = plt.subplots(2, 6, figsize=(13, 4.6))
for ax, i in zip(axes.flat, idx):
    p = archivos[c][i]
    ax.imshow(Image.open(p).convert("RGB")); ax.set_title(p.name, fontsize=9); ax.axis("off")
plt.suptitle("Variación dentro de la clase A (iluminación, posición y escala)", fontsize=12)
plt.tight_layout(); plt.savefig(FIG / "04_variacion_clase_A.png"); plt.show()

# %% [markdown]
# ### Muestra para el análisis de píxeles
# Para los análisis siguientes se toma una muestra aleatoria estratificada de 300 imágenes por clase (8 700 en total).

# %%
t0 = time.time()
muestra = {c: sorted(random.sample(archivos[c], min(MUESTRA_POR_CLASE, len(archivos[c]))), key=clave_natural) for c in clases}
X64 = {}; stats = []
for c in clases:
    arrs = []
    for p in muestra[c]:
        im = Image.open(p).convert("RGB")
        a = np.asarray(im, dtype=np.float32)
        g = a.mean(axis=2)
        borde = np.concatenate([g[:10].ravel(), g[-10:].ravel(), g[:, :10].ravel(), g[:, -10:].ravel()])
        stats.append({"clase": c, "brillo": g.mean(), "contraste": g.std(),
                      "R": a[..., 0].mean(), "G": a[..., 1].mean(), "B": a[..., 2].mean(),
                      "brillo_borde": borde.mean(), "brillo_centro": g[60:140, 60:140].mean()})
        arrs.append(np.asarray(im.resize((64, 64)), dtype=np.float32) / 255.0)
    X64[c] = np.stack(arrs)
stats = pd.DataFrame(stats)
print(f"Muestra cargada: {len(stats):,} imágenes en {time.time()-t0:.1f} s")
por_clase = stats.groupby("clase")[["brillo", "contraste", "R", "G", "B", "brillo_borde"]].mean().round(1)
por_clase.to_csv(TAB / "estadisticas_por_clase.csv")
print(por_clase.to_string())
resumen["brillo_media"] = round(float(stats.brillo.mean()), 1); resumen["brillo_std"] = round(float(stats.brillo.std()), 1)
resumen["brillo_min"] = round(float(stats.brillo.min()), 1); resumen["brillo_max"] = round(float(stats.brillo.max()), 1)
resumen["contraste_media"] = round(float(stats.contraste.mean()), 1)
resumen["rgb_media"] = [round(float(stats[k].mean()), 1) for k in "RGB"]
resumen["clase_mas_oscura"] = por_clase.brillo.idxmin(); resumen["clase_mas_clara"] = por_clase.brillo.idxmax()

# %% [markdown]
# ### Imagen promedio por clase
# El promedio de las 300 imágenes de cada clase muestra qué parte de la imagen es constante (fondo) y dónde aparece la mano.

# %%
fig, axes = plt.subplots(3, 10, figsize=(15, 5))
for ax in axes.flat: ax.axis("off")
for ax, c in zip(axes.flat, clases):
    ax.imshow(X64[c].mean(axis=0)); ax.set_title(c, fontsize=11)
plt.suptitle("Imagen promedio por clase (muestra de 300 imágenes, 64x64 px)", fontsize=13)
plt.tight_layout(); plt.savefig(FIG / "05_imagen_promedio.png"); plt.show()

# %% [markdown]
# ### Brillo por clase
# Distribución del brillo medio (escala de grises 0–255) de cada imagen de la muestra.

# %%
fig, ax = plt.subplots(figsize=(13, 4))
data = [stats.loc[stats.clase == c, "brillo"].values for c in clases]
ax.boxplot(data, showfliers=False, patch_artist=True,
           boxprops=dict(facecolor="#BFE3DE", color="#1F3A5F"), medianprops=dict(color="#E76F51"))
ax.set_xticks(range(1, len(clases) + 1)); ax.set_xticklabels(clases)
ax.set_title("Brillo medio de las imágenes por clase"); ax.set_ylabel("Brillo (0–255)")
ax.spines[["top", "right"]].set_visible(False); plt.xticks(rotation=60)
plt.tight_layout(); plt.savefig(FIG / "06_brillo_por_clase.png"); plt.show()

# %%
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.hist(stats.brillo, bins=60, color="#E76F51")
ax.set_title("Distribución global del brillo (muestra de 8 700 imágenes)"); ax.set_xlabel("Brillo (0–255)"); ax.set_ylabel("Imágenes")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(FIG / "07_brillo_global.png"); plt.show()
q = np.percentile(stats.brillo, [5, 50, 95])
print(f"Percentiles 5 / 50 / 95 del brillo: {q[0]:.1f} / {q[1]:.1f} / {q[2]:.1f}")
resumen["brillo_p5_p50_p95"] = [round(float(v), 1) for v in q]

# %% [markdown]
# ### Similitud entre clases
# Se calcula la similitud coseno entre las imágenes promedio de cada clase (en escala de grises, 64x64, centradas).
# Valores altos indican clases que se parecen a nivel de píxeles y que el modelo podría confundir.

# %%
cent = np.stack([X64[c].mean(axis=(0, 3)).ravel() for c in clases])
cent = cent - cent.mean(axis=1, keepdims=True)
cent = cent / np.linalg.norm(cent, axis=1, keepdims=True)
S = cent @ cent.T
fig, ax = plt.subplots(figsize=(9, 8))
im = ax.imshow(S, cmap="viridis")
ax.set_xticks(range(len(clases))); ax.set_xticklabels(clases, rotation=90, fontsize=8)
ax.set_yticks(range(len(clases))); ax.set_yticklabels(clases, fontsize=8)
plt.colorbar(im, fraction=0.046); ax.set_title("Similitud coseno entre imágenes promedio de cada clase")
plt.tight_layout(); plt.savefig(FIG / "08_similitud_clases.png"); plt.show()
pares = [(clases[i], clases[j], S[i, j]) for i in range(len(clases)) for j in range(i + 1, len(clases))]
pares.sort(key=lambda t: -t[2])
top = pd.DataFrame(pares[:10], columns=["clase_1", "clase_2", "similitud"]).round(3)
top.to_csv(TAB / "pares_mas_similares.csv", index=False)
print("Diez pares de clases más parecidos:"); print(top.to_string(index=False))
resumen["pares_mas_similares"] = [[a, b, round(float(s), 3)] for a, b, s in pares[:10]]

# %% [markdown]
# ### Clasificador de referencia por píxeles (centroide más cercano)
# Como referencia mínima se clasifica cada imagen de la muestra según la imagen promedio más parecida (validación 50/50).
# No es el modelo del proyecto: solo muestra cuán separables son las clases sin aprendizaje profundo y qué letras se confunden.

# %%
rng = np.random.default_rng(SEED)
Xa, Xb, ya, yb = [], [], [], []
for k, c in enumerate(clases):
    v = X64[c].mean(axis=3).reshape(len(X64[c]), -1)
    perm = rng.permutation(len(v)); h = len(v) // 2
    Xa.append(v[perm[:h]]); ya += [k] * h; Xb.append(v[perm[h:]]); yb += [k] * (len(v) - h)
Xa, Xb, ya, yb = np.vstack(Xa), np.vstack(Xb), np.array(ya), np.array(yb)
C = np.stack([Xa[ya == k].mean(0) for k in range(len(clases))])
d = (Xb ** 2).sum(1)[:, None] - 2 * Xb @ C.T + (C ** 2).sum(1)[None, :]
pred = d.argmin(1)
acc = float((pred == yb).mean())
M = np.zeros((len(clases), len(clases)), int)
for t, p_ in zip(yb, pred): M[t, p_] += 1
conf = [(clases[i], clases[j], int(M[i, j])) for i in range(len(clases)) for j in range(len(clases)) if i != j and M[i, j] > 0]
conf.sort(key=lambda t: -t[2])
print(f"Exactitud del clasificador de referencia por píxeles: {acc*100:.1f} %")
print("Confusiones más frecuentes (real -> predicho, cantidad):")
for a, b, n in conf[:10]: print(f"  {a} -> {b}: {n}")
resumen["baseline_centroide_acc"] = round(acc * 100, 1)
resumen["baseline_confusiones"] = conf[:10]
fig, ax = plt.subplots(figsize=(9, 8))
ax.imshow(M, cmap="Blues")
ax.set_xticks(range(len(clases))); ax.set_xticklabels(clases, rotation=90, fontsize=8)
ax.set_yticks(range(len(clases))); ax.set_yticklabels(clases, fontsize=8)
ax.set_xlabel("Clase predicha"); ax.set_ylabel("Clase real")
ax.set_title(f"Matriz de confusión del clasificador de referencia (exactitud {acc*100:.1f} %)")
plt.tight_layout(); plt.savefig(FIG / "09_confusion_baseline.png"); plt.show()

# %% [markdown]
# ### Redundancia entre imágenes consecutivas
# Los archivos de cada clase están numerados. Si provienen de una secuencia de video, las imágenes con números
# consecutivos serán casi idénticas. Se compara la diferencia media absoluta entre imágenes **consecutivas** y entre
# imágenes **al azar** de la misma clase (64x64, escala de grises).

# %%
def carga_gris(p):
    return np.asarray(Image.open(p).convert("L").resize((64, 64)), dtype=np.float32)

dif_cons, dif_azar = [], []
for c in clases:
    lst = archivos[c]
    for _ in range(40):
        i = rng.integers(0, len(lst) - 1)
        dif_cons.append(np.abs(carga_gris(lst[i]) - carga_gris(lst[i + 1])).mean())
        j, k = rng.choice(len(lst), 2, replace=False)
        dif_azar.append(np.abs(carga_gris(lst[j]) - carga_gris(lst[k])).mean())
dif_cons, dif_azar = np.array(dif_cons), np.array(dif_azar)
print(f"Diferencia media entre imágenes consecutivas: {dif_cons.mean():.2f} (mediana {np.median(dif_cons):.2f})")
print(f"Diferencia media entre imágenes al azar:      {dif_azar.mean():.2f} (mediana {np.median(dif_azar):.2f})")
print(f"Razón azar / consecutivas: {dif_azar.mean()/dif_cons.mean():.1f} veces")
resumen["dif_consecutivas"] = round(float(dif_cons.mean()), 2); resumen["dif_azar"] = round(float(dif_azar.mean()), 2)
resumen["dif_razon"] = round(float(dif_azar.mean() / dif_cons.mean()), 1)
fig, ax = plt.subplots(figsize=(8, 3.6))
bins = np.linspace(0, max(dif_azar.max(), dif_cons.max()), 50)
ax.hist(dif_cons, bins=bins, alpha=0.75, label="Consecutivas (n, n+1)", color="#2A9D8F")
ax.hist(dif_azar, bins=bins, alpha=0.75, label="Al azar, misma clase", color="#E76F51")
ax.set_xlabel("Diferencia media absoluta de píxeles (0–255)"); ax.set_ylabel("Pares de imágenes")
ax.set_title("Diferencia entre pares de imágenes de la misma clase"); ax.legend()
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(FIG / "10_redundancia_consecutivas.png"); plt.show()

# %%
lst = archivos["B"]; i0 = len(lst) // 2
fig, axes = plt.subplots(1, 6, figsize=(13, 2.6))
for ax, p in zip(axes, lst[i0:i0 + 6]):
    ax.imshow(Image.open(p).convert("RGB")); ax.set_title(p.name, fontsize=9); ax.axis("off")
plt.suptitle("Seis imágenes consecutivas de la clase B", fontsize=12)
plt.tight_layout(); plt.savefig(FIG / "11_consecutivas_B.png"); plt.show()

# %% [markdown]
# ## 2.4 Verificación de la calidad de los datos
# Se comprueba en **todas** las imágenes: que se puedan abrir sin errores, duplicados exactos (hash MD5),
# balance de clases y cobertura del conjunto de prueba.

# %%
t0 = time.time()
danados = []; hashes = defaultdict(list)
for c in clases:
    for p in archivos[c]:
        try:
            with Image.open(p) as im: im.verify()
        except Exception as e:
            danados.append((str(p), repr(e)))
        hashes[hashlib.md5(p.read_bytes()).hexdigest()].append(f"{c}/{p.name}")
grupos_dup = [v for v in hashes.values() if len(v) > 1]
n_dup = sum(len(v) - 1 for v in grupos_dup)
dup_entre_clases = [v for v in grupos_dup if len({x.split('/')[0] for x in v}) > 1]
print(f"Revisión completa en {time.time()-t0:.1f} s")
print(f"Archivos dañados o ilegibles: {len(danados)}")
print(f"Grupos de duplicados exactos: {len(grupos_dup)} ({n_dup} archivos sobrantes)")
print(f"Duplicados exactos en clases distintas (etiqueta contradictoria): {len(dup_entre_clases)}")
for v in grupos_dup[:5]: print("  ejemplo:", v[:4])
resumen["danados"] = len(danados); resumen["grupos_duplicados"] = len(grupos_dup)
resumen["duplicados_sobrantes"] = n_dup; resumen["duplicados_entre_clases"] = len(dup_entre_clases)

# %% [markdown]
# ### Marco de color en el borde de las imágenes
# Al revisar los ejemplos se observa una línea azul alrededor de las imágenes. Se mide el color medio del
# borde de 1 píxel frente al interior en una muestra aleatoria de 1 000 imágenes.

# %%
todas = [p for c in clases for p in archivos[c]]
borde_rgb, interior_rgb = [], []
for p in random.sample(todas, 1000):
    a = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)
    borde_rgb.append(np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]]).mean(0))
    interior_rgb.append(a[3:-3, 3:-3].reshape(-1, 3).mean(0))
borde_rgb, interior_rgb = np.array(borde_rgb), np.array(interior_rgb)
frac_azul = float((borde_rgb[:, 2] > borde_rgb[:, 0] + 30).mean())
print("Color medio del borde (R, G, B):   ", borde_rgb.mean(0).round(1))
print("Color medio del interior (R, G, B):", interior_rgb.mean(0).round(1))
print(f"Imágenes con borde azul: {frac_azul*100:.1f} %")
resumen["borde_rgb"] = [round(float(v), 1) for v in borde_rgb.mean(0)]
resumen["frac_borde_azul"] = round(frac_azul * 100, 1)

# %%
desbalance = conteo.imagenes.max() / conteo.imagenes.min()
clases_test = sorted({re.sub(r"_test$", "", p.stem) for p in test_files})
faltan_test = sorted(set(clases) - set(clases_test))
print(f"Razón de desbalance (máx/mín): {desbalance:.2f}")
print(f"Clases presentes en el conjunto de prueba: {len(clases_test)} de {len(clases)}")
print(f"Clases sin imagen de prueba: {faltan_test}")
resumen["desbalance"] = round(float(desbalance), 2)
resumen["clases_en_test"] = len(clases_test); resumen["faltan_en_test"] = faltan_test
if test_files:
    fig, axes = plt.subplots(3, 10, figsize=(15, 5))
    for ax in axes.flat: ax.axis("off")
    for ax, p in zip(axes.flat, test_files):
        ax.imshow(Image.open(p).convert("RGB")); ax.set_title(p.stem.replace("_test", ""), fontsize=10)
    plt.suptitle("Conjunto de prueba original (una imagen por clase)", fontsize=13)
    plt.tight_layout(); plt.savefig(FIG / "12_conjunto_prueba.png"); plt.show()

# %%
with open(REPORTS / "resumen_eda.json", "w", encoding="utf-8") as f:
    json.dump(resumen, f, ensure_ascii=False, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("Resumen guardado en", (REPORTS / "resumen_eda.json").resolve())
print(json.dumps({k: v for k, v in resumen.items() if k != "clases"}, ensure_ascii=False, indent=1, default=str))


# %% [markdown]
# ## Conclusiones de la fase 2 e implicaciones para la fase 3
#
# 1. **Volumen y estructura:** 87 000 imágenes de entrenamiento en 29 clases, exactamente 3 000 por clase (balance perfecto), y 28 imágenes de prueba.
# 2. **Formato homogéneo:** todas son JPEG de 200x200 píxeles en RGB. No hay archivos dañados ni duplicados exactos.
# 3. **Una sola escena:** todas las imágenes comparten el mismo fondo (pared, techo y esquina de una habitación), y todas tienen un marco azul de 1 píxel. El modelo podría aprender el fondo o el marco en lugar de la mano. **Fase 3:** recortar el marco y la región de la mano con MediaPipe y aplicar aumento de datos.
# 4. **Iluminación muy variable:** el brillo medio va de imágenes casi en silueta a imágenes muy claras. **Fase 3:** normalizar y aumentar brillo y contraste.
# 5. **Imágenes casi repetidas:** las imágenes con números consecutivos son casi idénticas (provienen de secuencias de video). Una división aleatoria pondría casi la misma imagen en entrenamiento y en prueba e inflaría la exactitud. **Fase 3:** dividir por bloques contiguos de cada clase.
# 6. **Clases parecidas:** U, V, W, R y X son las más parecidas a nivel de píxeles. Un clasificador simple por píxeles solo acierta alrededor del 16 % (el azar es 3,4 %), lo que justifica el uso de aprendizaje profundo con un Vision Transformer.
# 7. **Conjunto de prueba insuficiente:** solo tiene 28 imágenes, le falta la clase `del` y es de la misma escena. **Fase 5:** evaluar además con imágenes propias tomadas con la cámara web.
