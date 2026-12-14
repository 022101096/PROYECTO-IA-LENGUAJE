# CONTEXTO DEL PROYECTO — ASL en vivo

> **2026-12-13: versión 3.** La arquitectura, las métricas y los comandos vigentes están en
> `AGENTS.md`. Lo que sigue describe la versión anterior y se conserva como historial.

> Registro completo del estado, decisiones y cambios. Actualizado: 2026-12-11.
> Este archivo es la fuente de verdad para retomar el trabajo en cualquier sesión.

---

## 1. Objetivo

Mejorar la app de ASL en vivo para que reconozca **letras de forma fiable**, y que
funcionen **palabras completas y oraciones**, manteniendo el reconocimiento **en vivo**
desde cámara de celular o laptop (respuesta < 2 s), accesible por enlace público.

Petición del usuario:
> "entrénalo más para que sea más fiable y reconozca las letras de mejor manera, así
> como está haciendo ahora en vivo, y también para palabras completas y oraciones,
> mejóralo completamente; me avisas cuando acabes".

---

## 2. Estado actual (producción)

- Servidor FastAPI en **modo producción** (rutas `/dev/*` deshabilitadas) en el puerto **7861**.
- Túnel público (Quick Tunnel de Cloudflare):
  **https://specialists-cadillac-ment-sydney.trycloudflare.com**
- `cloudflared` activo (PID 22320 al momento de documentar). El túnel es temporal:
  si se reinicia el equipo o el proceso, la URL puede cambiar.
- Plantillas de usuario: **0** (se limpiaron los restos de pruebas; persisten en `models/senas_usuario.json`).
- Modelo de letras por landmarks: `models/letras_manos.pt` (ensemble de 3 semillas, 28 clases), carga perezosa.
- Modelo de palabras con videos: `models/asl_palabras_videos.pt` (50 palabras válidas + 18 clases negativas, 3 pliegues), con recorte de manos y rechazo calibrado.
- Modelo preentrenado de 77 signos: solo **respaldo experimental** cuando el modelo de videos no está disponible.
- Dispositivo de inferencia: `cuda` (NVIDIA RTX 5060 Ti).

---

## 3. Cómo se reconoce ahora

### 3.1 Letras (ruta principal: landmarks)

El navegador extrae los **21 puntos de la mano** con MediaPipe WebAssembly. Esos puntos
se envían a `/api/letra_manos` y un MLP los clasifica. Ventajas: independiente de fondo,
luz, distancia y tipo de cámara; latencia de milisegundos.

**Preprocesamiento (`src/letras_manos.py`):**
1. Elegir la mano más grande (mayor área del bounding box).
2. Centrar en la muñeca (punto 0).
3. Escalar por la distancia muñeca → nudillo medio (punto 9), recortar a ±4.
4. Base: 21×3 = **63 valores**.
5. Características geométricas extra (**+25 = 88 totales**):
   - Distancias punta del pulgar → puntas de los otros 4 dedos.
   - Distancias entre puntas consecutivas.
   - Muñeca → puntas de los 4 dedos.
   - Ángulos de flexión (coseno) de los 5 dedos (2 por dedo).
   - Normal de la palma (cruz de 0, 5, 17).

**Corrección de aspecto (crítica):** MediaPipe normaliza x por el ancho y y por el alto.
El dataset de entrenamiento es cuadrado (200×200), así que en vivo se corrige:
`x' = x * (videoWidth / videoHeight)` y `z' = z * (videoWidth / videoHeight)`.
Sin esto, la mano se deforma a 16:9 y el modelo falla.

**Modo espejo (zurdos):** checkbox `chkEspejo`. Si está activo, el servidor refleja
`x → -x` antes de clasificar (el dataset es 93 % mano derecha). Recupera ~96 % para zurdos.

**TTA (test-time augmentation):** en inferencia se promedian 5 variantes
(identidad, rotación ±7°, escala ×1.06/×0.94) en un solo *forward pass* (~4 ms).

**Arquitectura:** `88 → 256 → 256 → 128 → 28` con BatchNorm + GELU + Dropout.

**Clases (28):** A–Z + `del` + `space`. **No** incluye `nothing` (sin mano = no letra).

**Segmentación en vivo (`vivo.js`):**
- Se necesitan **3 votos** consistentes (a ~240 ms por inferencia ≈ 0,7 s).
- Al aceptar una letra se marca `esperandoSuelta`: **la misma letra no se duplica** hasta
  separar la mano. Letras distintas pueden encadenarse sin soltar.
- `space` y `del` exigen confianza ≥ 0,85 para evitar cierres/borrados accidentales.
- Al separar la mano > 700 ms se cierra la palabra (autocompletado + diccionario).

**Respaldo:** si el modelo de landmarks no está disponible, se usa el ViT (`/api/letra`)
sobre la imagen completa (menos preciso).

### 3.2 Palabras (señas propias + modelo de videos WLASL)

Prioridad al reconocer una seña:
1. **Plantillas propias** (`src/palabras.py`): lo más fiable. Se graban 3-5 repeticiones;
   normalizadas a **24 cuadros**, DTW con **prefiltro top 14** por media/desviación y
   umbral recalibrado por palabra.
2. **Modelo de videos** (`src/palabras_video.py`): CNN1D + BiGRU + atención entrenado con
   landmarks de **WLASL** (mismo MediaPipe que en vivo). Entrada 32×252 (posición,
   velocidad y aceleración), ensemble de 3 pliegues y TTA de **3 ventanas solapadas del
   88 %**. Recorta la racha con manos visibles antes de predecir.
3. **Modelo preentrenado de 77 signos**: solo si el modelo de videos no está cargado.
   Si el modelo de videos está presente, su rechazo calibrado es autoritativo.

- Se agrega una palabra a la oración tras **2 lecturas seguidas** de la misma seña.
- **Alternativas de corrección:** el motor devuelve `alternativas` (otras palabras que
  caen dentro de su umbral). El frontend las muestra como chips: un toque corrige la
  última palabra de la oración.
- Las 18 clases negativas (palabras WLASL fuera del vocabulario de la app) nunca se
  devuelven al usuario: solo sirven para rechazar señas desconocidas.

### 3.3 Oraciones

- Las palabras reconocidas se agregan automáticamente a la oración.
- Deletreo: al separar la mano se autocorrige/completa con diccionario español.
- Botones: Borrar palabra/letra, Limpiar oración, Copiar, Leer en voz alta.
- Chips de alternativas para corregir la última palabra.

---

## 4. Métricas (modelos finales)

### 4.1 Letras (landmarks)

Evaluación en **1.730 muestras de test** (dataset `reports/letras_landmarks_full2.json`),
ensemble de **3 semillas**:

| Métrica | Valor |
|---|---|
| Top-1 | **96,4 %** |
| Top-3 | **98,2 %** |
| Muestras train | 2.612 |
| Clases | 28 |
| Semillas | 42, 43, 44 |

Recall por clase (destacado), `reports/letras_manos_final.json`:
- Perfectas (100 %): A, B, E, I, J, K, O, R, S, V, del.
- Muy altas: C 95,5 %, F 98,6 %, G 98,1 %, H 95,7 %, L 98,6 %, P 97,6 %, T 98,5 %, U 98,3 %, W 98,3 %, X 96,8 %, Y 98,6 %, Z 98,6 %.
- Débiles: **N 71,4 %** (confunde con M/P), **space 75,8 %**, **D 86,4 %** (confunde con O), **Q 87,3 %** (confunde con del), **M 89,1 %**.

### 4.2 Palabras (modelo de videos WLASL)

Evaluación *out-of-fold* a nivel de video, solo palabras del vocabulario de la app
(n = 344), `reports/palabras_videos_calibrado.json`:

| Métrica | Valor |
|---|---|
| Top-1 | **75,3 %** |
| Top-5 | **93,6 %** |
| Clases entrenadas | 68 (50 válidas + 18 ajenas) |
| Videos OOF | 477 |
| Umbral | **0,49** |
| Margen | 0,0 |
| Cobertura | 63,7 % |
| Precisión al aceptar | 88,6 % |
| Falsos positivos en señas ajenas | **2,3 %** |

Recall débil: `eat` 50 %, `drink` 61,5 %, `hello` 66,7 % (solo 3 videos),
`learn` 28,6 %, `school` 25 %, `speak` 25 %. Fuertes: `family`, `friend`, `have`,
`no`, `sad`, `sign`, `teacher`, `think`, `tired`, `understand`, `water` ≈ 100 %.

Archivos: `reports/palabras_videos.json` (entrenamiento) y
`reports/palabras_videos_calibrado.json` (umbral/rechazo).

---

## 5. Datos y entrenamiento

- Dataset crudo: `D:\2026\PROYECTOS IA\archive\asl_alphabet_train\asl_alphabet_train`
  (29 carpetas, 3.000 imágenes de 200×200 por clase).
- Extracción de landmarks con MediaPipe **en Chrome** (mismo extractor que en vivo):
  `tools/extraer_letras_landmarks.py` → `reports/letras_landmarks_full2.json`
  (4.816 muestras tras filtrar manos no detectadas).
- Distribución de manos en el dataset: **2.555 derechas / 183 izquierdas**.
- Entrenamiento de letras: `tools/entrenar_letras_manos.py`
  - Split por bloques contiguos (train 70 % / test 15 % del final).
  - Aumento: rotación ±12°, escala, anisotropía, ruido gaussiano.
  - Pesos por clase, label smoothing, AdamW, CosineAnnealing, 3 semillas (42-44), ~220 épocas.
- Palabras: landmarks de **WLASL** extraídos con el mismo MediaPipe
  (`reports/wlasl_landmarks_v2.json`, 546 registros, 477 utilizables, 68 clases).
  Entrenamiento `tools/entrenar_palabras_videos.py`: CNN1D + BiGRU + atención ligera,
  32×252, 3 pliegues, mixup 0,2, augmentation fuerte (recorte, velocidad, rotación,
  espejo, ruido, pérdidas de mano). Calibración con `tools/calibrar_palabras_videos.py`.

Comandos:

```powershell
# Extraer landmarks (requiere servidor con ASL_DEV=1 en 7861)
& .\.venv\Scripts\python.exe tools\extraer_letras_landmarks.py `
  --clases "A,B,C,D,E,F,G,H,I,J,K,L,M,N,O,P,Q,R,S,T,U,V,W,X,Y,Z,del,space" `
  --train 140 --test 70 --salida reports\letras_landmarks_full2.json

# Entrenar letras (ensemble de 3 semillas)
& .\.venv\Scripts\python.exe tools\entrenar_letras_manos.py `
  --datos reports\letras_landmarks_full2.json --epocas 220 --semillas 3

# Entrenar palabras con videos WLASL
& .\.venv\Scripts\python.exe tools\entrenar_palabras_videos.py --epocas 120 --mixup 0.2

# Calibrar umbral/margen y rechazo de señas ajenas
& .\.venv\Scripts\python.exe tools\calibrar_palabras_videos.py --fp-max 0.03 --precision-min 0.88
```

---

## 6. Cambios por archivo

| Archivo | Cambio |
|---|---|
| `src/letras_manos.py` | **Nuevo.** Normalización + 25 características geométricas + MLP + TTA + `mano_principal`, `elegir_mano`, `predecir_manos`. |
| `tools/entrenar_letras_manos.py` | **Nuevo.** Entrenamiento con aumento, split por bloques, pesos por clase, recall por clase. Guarda `dim_entrada`. |
| `tools/extraer_letras_landmarks.py` | **Nuevo.** Extrae landmarks del dataset con MediaPipe en Chrome (Playwright). |
| `tools/smoke_letras_vivo.py` | **Nuevo.** Test end-to-end del deletreo en navegador inyectando manos reales. |
| `app/app_vivo.py` | Endpoint `POST /api/letra_manos` (+ `Manos`, flag `espejo`); `/api/estado` reporta `letras_manos`; rutas dev `/dev/raw_img`, `/dev/raw_landmarks`. |
| `app/static/vivo.js` | Letras por landmarks (principal) con respaldo ViT; corrección de aspecto; `chkEspejo`; `esperandoSuelta` (anti-duplicado); chips de alternativas; marca de tiempo monotónica compartida para MediaPipe; gancho `?devtest=1`. |
| `app/static/vivo.html` | Textos actualizados, checkbox **Espejo**, footer con 96,4 %. |
| `src/palabras.py` | Plantillas DTW + prioridad plantillas > videos > 77 signos; `alternativas`; persistencia atómica con `.bak`. |
| `src/palabras_video.py` | **Nuevo.** Ensemble CNN1D+BiGRU+atención, `recortar_manos`, TTA de 3 ventanas, filtrado a palabras válidas y rechazo calibrado. |
| `tools/entrenar_palabras_videos.py` | **Nuevo.** Entrenamiento con landmarks WLASL, mixup, augmentation fuerte, OOF y métricas solo válidas. |
| `tools/calibrar_palabras_videos.py` | **Nuevo.** Reconstruye OOF, elige umbral/margen y mide falsos positivos en señas ajenas. |
| `tools/smoke_video_panel.py` | **Nuevo.** Prueba el panel «Probar con un video» con clips WLASL (aceptar/rechazar). |
| `models/letras_manos.pt` | Modelo final de letras (ensemble de 3 semillas, 28 clases, 88 features). |
| `models/asl_palabras_videos.pt` | Modelo de palabras (68 clases: 50 válidas + 18 ajenas, 3 pliegues). |
| `reports/letras_landmarks_*.json` | Landmarks extraídos (piloto, full, full2). |
| `reports/letras_manos_final.json` | Resumen de métricas finales de letras. |
| `reports/palabras_videos*.json` | Entrenamiento y calibración del modelo de palabras. |
| `reports/wlasl_landmarks_v2.json` | Landmarks MediaPipe de los videos WLASL. |

---

## 7. API

| Ruta | Descripción |
|---|---|
| `GET /api/estado` | Estado; incluye `letras_manos`, `modelo_videos`, `clases_videos` (válidas), `clases_video_totales`, `exactitud_videos`, `umbral_videos`, `margen_videos`, `falsos_videos`. |
| `POST /api/letra_manos` | `{ manos: [[[x,y,z]*21], ...], espejo?: bool }` → top-5 letras. |
| `POST /api/letra` | Respaldo ViT sobre imagen base64. |
| `POST /api/palabra` | Reconocer seña (plantillas DTW + videos + modelo). Devuelve `palabra`, `confianza`, `origen`, `alternativas`, `video`, `top_modelo`. |
| `POST /api/ensenar` | Guardar ejemplo de seña. |
| `GET /api/plantillas` | Palabras enseñadas. |
| `POST /api/olvidar` | Borrar una palabra. |
| `POST /api/completar` | Autocompletar palabra deletreada. |
| `POST /api/sugerir` | Sugerencias de autocompletado. |

---

## 8. Cómo ejecutar

```powershell
cd "D:\2026\PROYECTOS IA\ASL_ViT\ASL_ViT"

# Producción (sin rutas dev)
$conn = Get-NetTCPConnection -LocalPort 7861 -State Listen -ErrorAction SilentlyContinue
if ($conn) { $conn | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force } }
Start-Sleep 2
Start-Process -FilePath ".\.venv\Scripts\python.exe" -ArgumentList '-u','app\app_vivo.py' `
  -WorkingDirectory "D:\2026\PROYECTOS IA\ASL_ViT\ASL_ViT" -WindowStyle Hidden

# Desarrollo (habilita /dev/*)
$env:ASL_DEV = "1"   # antes de arrancar
```

Túnel público:

```powershell
& "C:\Program Files (x86)\cloudflared\cloudflared.exe" tunnel --url http://127.0.0.1:7861
```

---

## 9. Pruebas

```powershell
& .\.venv\Scripts\python.exe tools\smoke_vivo.py                 # UI, cámara simulada, 0 errores
& .\.venv\Scripts\python.exe tools\smoke_letras_vivo.py          # deletreo real inyectado (A→A→AB)
& .\.venv\Scripts\python.exe tools\validar_dtw.py                # palabras: 6/6 + rechaza desconocida
& .\.venv\Scripts\python.exe tools\smoke_video_panel.py --video data\wlasl_videos\hello\27172.mp4 --esperado hola
& .\.venv\Scripts\python.exe tools\smoke_video_panel.py --video data\wlasl_videos\dog\17083.mp4 --rechazar
& .\.venv\Scripts\python.exe tools\test_publico_latencia.py "https://...trycloudflare.com"
```

Resultados obtenidos:
- `smoke_vivo.py`: 0 errores de consola; «50 señas (video) · 75 % OOF».
- `smoke_letras_vivo.py`: A aceptada → A no se duplica → AB → palabra agregada. 0 errores.
- `validar_dtw.py`: 6/6 aciertos, rechaza movimiento desconocido.
- `smoke_video_panel.py`: `hello` → «hola 78 %»; `dog` → «Sin una seña suficientemente segura».
- Persistencia: palabra enseñada sobrevive al reinicio del servidor; `/api/olvidar` la elimina.
- Latencia pública: enseñanza ~330–350 ms; reconocimiento ~350–770 ms.

---

## 10. Limitaciones honestas

- **M/N** son formas casi idénticas (M 89 %, N 71 %); top-3 las cubre casi siempre.
- **J/Z** son letras dinámicas; un cuadro estático no captura bien el movimiento.
- El modelo es 93 % mano derecha; para zurdos hay que activar **Espejo**.
- El modelo de palabras es una demo: top-1 75 % en videos WLASL. Las señas con pocos
  ejemplos (`hello`, `eat`, `drink`, `learn`, `school`, `speak`) fallan más; las señas
  propias con DTW siguen siendo la vía fiable.
- Cobertura calibrada ~64 %: el modelo prefiere rechazar antes que inventar. Al rechazar
  muestra «Sin una seña suficientemente segura».
- El reconocimiento de **oraciones ASL continuas** de fábrica no está disponible con los
  datos actuales. La vía fiable es **señas propias + deletreo inteligente**.
- El túnel de Cloudflare es temporal (puede cambiar de URL).
- Las plantillas de señas son **globales** (se guardan en el servidor y las comparten
  todos los visitantes); `models/senas_usuario.json` no se versiona.

---

## 11. Repositorio GitHub

- Repositorio: **https://github.com/022101096/PROYECTO-IA-LENGUAJE**
- Rama por defecto: `main`. Commit inicial limpio: `d89601e`; **commit final: `b2ae8ab`**.
- Se subieron **92 archivos** (código, docs, contexto y modelos pequeños).
- Incluidos: `models/letras_manos.pt` (1,5 MB), `models/asl_palabras_videos.pt` (8,5 MB) y `models/asl_palabras/best_model.pth` (37 MB).
- **Excluidos por `.gitignore`:** `data/` (2,27 GB), `models/asl_vit_cabeza*.pt` y
  `models/asl_vit.onnx` (327 MB c/u), `models/asl_i3d/`, `models/hand_landmarker.task`,
  `.venv/`, capturas y figuras.

### Herramientas instaladas (2026-12-11)

| Herramienta | Versión | Ruta |
|---|---|---|
| Git | 2.56.1 | `C:\Program Files\Git\cmd\git.exe` |
| GitHub CLI (gh) | 2.106.1 | `C:\Users\GOZUQR26\AppData\Local\Microsoft\WinGet\Packages\GitHub.cli_Microsoft.Winget.Source_8wekyb3d8bbwe\bin\gh.exe` |

Se instalaron con `winget install --id Git.Git -e --silent` y
`winget install --id GitHub.cli -e --silent` (el PATH no se refresca en la sesión
abierta: usar las rutas completas o abrir una terminal nueva).

### Autenticación

- `gh auth login --hostname github.com --git-protocol https --web --skip-ssh-key`
  (device flow; cuenta **022101096**). Token guardado por el credential manager.
- Si `gh auth setup-git` falla con *"unable to find git executable in PATH"*, no es
  bloqueante: git usa el credential helper de gh directamente en el `push`.
- Para reautenticar en otra máquina: `gh auth login` (o `gh auth login --with-token` con un PAT `repo`).

### Comandos usados para la subida

```powershell
# Identidad local (solo este repo)
git config --local user.name "022101096"
git config --local user.email "022101096@users.noreply.github.com"

# Rama limpia con un único commit (evita arrastrar historia/archivos antiguos)
git checkout --orphan entrega
git reset
git add -A
git commit -m "ASL en vivo: letras por landmarks (96,4% top-1), palabras DTW y oraciones"

# Remoto destino y push (force porque el repo tenía un README inicial)
git remote add nuevo https://github.com/022101096/PROYECTO-IA-LENGUAJE.git
git push -u nuevo entrega:main --force
```

Nota: los mensajes de `git`/`gh` por stderr hacen que PowerShell muestre "Exit code: 1"
aunque el comando haya funcionado; verificar con `git ls-remote nuevo main` (debe
coincidir con `git rev-parse HEAD`).

### Clonar en una máquina nueva

```powershell
git clone https://github.com/022101096/PROYECTO-IA-LENGUAJE.git
cd PROYECTO-IA-LENGUAJE
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
# Descargar aparte: hand_landmarker.task y los checkpoints ViT grandes (no están en el repo)
```

Nota: `models/hand_landmarker.task` (7,5 MB) se excluyó del repo; descargarlo de
`https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`
y guardarlo en `models/`.

---

## 12. Próximos pasos sugeridos

1. Extraer más muestras específicas de **N** (detección baja) para subir su recall.
2. Añadir detección de movimiento para **J/Z** (secuencia de landmarks en el tiempo).
3. Entrenar un modelo de palabras propio con el vocabulario del usuario (más datos).
4. Usar un túnel con nombre fijo para una URL estable.
5. Empaquetar el proyecto para despliegue (Docker / Hugging Face Space).
