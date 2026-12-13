# AGENTS.md — Contexto persistente del proyecto ASL en vivo

> Léelo antes de trabajar en este repositorio. El registro detallado está en
> `CONTEXTO.md`. Este archivo resume lo esencial para retomar rápido.

## Qué es

App web de reconocimiento de **lengua de signos ASL en vivo** (letras, palabras y
oraciones) desde la cámara del navegador (celular/laptop). FastAPI + MediaPipe WASM.

## Repositorio

- GitHub: **https://github.com/022101096/PROYECTO-IA-LENGUAJE** (rama `main`, commit `b2ae8ab`).
- Se sube con `git push nuevo entrega:main --force` o trabajando en `main`.
- No están en el repo (por tamaño): `data/`, checkpoints ViT de 327 MB,
  `models/asl_i3d/` ni `models/hand_landmarker.task`.
- Herramientas (instaladas con winget): Git 2.56.1 en
  `C:\Program Files\Git\cmd\git.exe`; gh 2.106.1 en
  `...\WinGet\Packages\GitHub.cli_...\bin\gh.exe`. Cuenta autenticada: `022101096`.
- Para reautenticar: `gh auth login -h github.com -p https -w --skip-ssh-key`.
- Los avisos "Exit code: 1" de PowerShell con git/gh suelen ser stderr, no fallos;
  comprobar con `git ls-remote nuevo main`.

## Dónde está / cómo corre

- Proyecto: `D:\2026\PROYECTOS IA\ASL_ViT\ASL_ViT`
- Servidor: FastAPI en el puerto **7861** (`app/app_vivo.py` → `uvicorn`).
- Producción: arrancar **sin** `ASL_DEV`. Desarrollo: `$env:ASL_DEV="1"` habilita `/dev/*`.
- Túnel público (temporal): `https://specialists-cadillac-ment-sydney.trycloudflare.com`
  (cloudflared Quick Tunnel → `http://127.0.0.1:7861`).
- Python del proyecto: `.\.venv\Scripts\python.exe`.

## Arquitectura de reconocimiento

- **Letras (principal):** landmarks de 21 puntos de MediaPipe → `/api/letra_manos` →
  MLP en `src/letras_manos.py`. Entrada de 88 features (63 coords + 25 geométricas),
  TTA de 5 variantes. Modelo: `models/letras_manos.pt` (28 clases: A–Z, del, space).
  - **Corrección de aspecto obligatoria:** el frontend multiplica `x,z` por
    `videoWidth/videoHeight` (el dataset es cuadrado).
  - **Espejo** (`chkEspejo`) para mano izquierda: servidor hace `x → -x`.
  - Respaldo: ViT `/api/letra` si no hay modelo de landmarks.
- **Palabras:** prioridad **plantillas propias DTW** (`src/palabras.py`, 24 cuadros) >
  **modelo de videos WLASL** (`src/palabras_video.py`, CNN1D+BiGRU+atención, 68 clases:
  50 válidas + 18 negativas) > **modelo de 77 signos** solo si falta el de videos.
  - Recorte de la racha con manos visibles y TTA de 3 ventanas solapadas del 88 %.
  - Las 18 clases ajenas nunca se devuelven; sirven para rechazar señas desconocidas.
  - Umbral calibrado 0,49; margen 0,0; ~2,3 % de falsos positivos en señas ajenas.
  - Devuelve `alternativas`; persistencia atómica de plantillas con `.bak`.
- **Oraciones:** palabras reconocidas se agregan tras 2 lecturas seguidas; deletreo se
  autocorrige con diccionario; chips para corregir la última palabra; oración persistida
  en `localStorage` del navegador.

## Métricas (no romperlas)

- Letras: Top-1 **96,4 %**, Top-3 **98,2 %** (1.730 muestras test, ensemble de 3 semillas).
  Débiles: N 71,4 %, space 75,8 %, D 86,4 %, Q 87,3 %, M 89,1 %. El resto ~95–100 %.
  Dataset: `reports/letras_landmarks_full2.json`.
- Palabras: OOF top-1 **75,3 %**, top-5 **93,6 %** en las 50 palabras válidas (477 videos).
  Cobertura calibrada 63,7 %, precisión 88,6 %, falsos positivos 2,3 %.
- No reentrenar sin volver a medir y recalibrar.

## Reglas de trabajo

- No cambiar la **corrección de aspecto** ni el orden de features sin reentrenar.
- Si se cambia `normalizar_mano`/features, hay que **reentrenar** y verificar top-1/3.
- Mantener la ruta de landmarks como principal y el ViT como respaldo.
- Mantener el **recorte de manos + corrección de aspecto** en el modelo de palabras:
  WLASL y el vivo deben usar el mismo pipeline.
- No dejar que el modelo de 77 signos decida cuando el modelo de videos está cargado:
  su rechazo calibrado es autoritativo (evita falsos positivos en señas desconocidas).
- Producción debe correr **sin** `ASL_DEV`.
- Las plantillas de señas (`models/senas_usuario.json`) son **globales**; limpiarlas
  tras pruebas (dejar en 0). El archivo está en `.gitignore`.
- Tras cambios, ejecutar:
  `tools/smoke_vivo.py`, `tools/smoke_letras_vivo.py`, `tools/validar_dtw.py` y
  `tools/smoke_video_panel.py` (aceptar `hello`, rechazar `dog`).

## Comandos clave

```powershell
# Entrenar letras (ensemble de 3 semillas)
& .\.venv\Scripts\python.exe tools\entrenar_letras_manos.py `
  --datos reports\letras_landmarks_full2.json --epocas 220 --semillas 3

# Extraer landmarks del dataset (requiere ASL_DEV=1)
& .\.venv\Scripts\python.exe tools\extraer_letras_landmarks.py `
  --clases "A,B,C,D,E,F,G,H,I,J,K,L,M,N,O,P,Q,R,S,T,U,V,W,X,Y,Z,del,space" `
  --train 140 --test 70 --salida reports\letras_landmarks_full2.json

# Entrenar y calibrar palabras con videos WLASL
& .\.venv\Scripts\python.exe tools\entrenar_palabras_videos.py --epocas 120 --mixup 0.2
& .\.venv\Scripts\python.exe tools\calibrar_palabras_videos.py --fp-max 0.03 --precision-min 0.88

# Reiniciar servidor
$conn = Get-NetTCPConnection -LocalPort 7861 -State Listen -ErrorAction SilentlyContinue
if ($conn) { $conn | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force } }
Start-Process -FilePath ".\.venv\Scripts\python.exe" -ArgumentList '-u','app\app_vivo.py' `
  -WorkingDirectory "D:\2026\PROYECTOS IA\ASL_ViT\ASL_ViT" -WindowStyle Hidden
```

## Limitaciones conocidas

- M/N se confunden (formas casi idénticas); J/Z son dinámicas.
- Dataset 93 % mano derecha (usar Espejo para zurdos).
- Modelo de palabras: top-1 75 %; señas con pocos videos (`hello`, `eat`, `drink`,
  `learn`, `school`, `speak`) fallan más. Cobertura ~64 %: prefiere rechazar a inventar.
- No hay reconocimiento de oraciones ASL continuas de fábrica.
- El túnel de Cloudflare es temporal.
