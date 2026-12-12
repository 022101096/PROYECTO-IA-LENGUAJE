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
- **Palabras:** señas propias con **DTW** (`src/palabras.py`), plantillas de 24 cuadros.
  El modelo preentrenado de 77 signos es **experimental**. Devuelve `alternativas`.
- **Oraciones:** palabras reconocidas se agregan tras 2 lecturas seguidas; deletreo se
  autocorrige con diccionario; chips para corregir la última palabra.

## Métricas del modelo de letras (no romperlas)

- Top-1 **96,36 %**, Top-3 **98,44 %** (1.730 muestras test).
- Débiles: N 71 %, Q 84 %, D 86 %, space 77 %, M 91 %. El resto ~95–100 %.
- No reentrenar sin volver a medir; el dataset de landmarks está en
  `reports/letras_landmarks_full2.json`.

## Reglas de trabajo

- No cambiar la **corrección de aspecto** ni el orden de features sin reentrenar.
- Si se cambia `normalizar_mano`/features, hay que **reentrenar** y verificar top-1/3.
- Mantener la ruta de landmarks como principal y el ViT como respaldo.
- Producción debe correr **sin** `ASL_DEV`.
- Las plantillas de señas (`models/senas_usuario.json`) son **globales**; limpiarlas
  tras pruebas (dejar en 0).
- Tras cambios, ejecutar:
  `tools/smoke_vivo.py`, `tools/smoke_letras_vivo.py`, `tools/validar_dtw.py`.

## Comandos clave

```powershell
# Entrenar letras
& .\.venv\Scripts\python.exe tools\entrenar_letras_manos.py `
  --datos reports\letras_landmarks_full2.json --salida models\letras_manos.pt --epocas 300

# Extraer landmarks del dataset (requiere ASL_DEV=1)
& .\.venv\Scripts\python.exe tools\extraer_letras_landmarks.py `
  --clases "A,B,C,D,E,F,G,H,I,J,K,L,M,N,O,P,Q,R,S,T,U,V,W,X,Y,Z,del,space" `
  --train 140 --test 70 --salida reports\letras_landmarks_full2.json

# Reiniciar servidor
$conn = Get-NetTCPConnection -LocalPort 7861 -State Listen -ErrorAction SilentlyContinue
if ($conn) { $conn | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force } }
Start-Process -FilePath ".\.venv\Scripts\python.exe" -ArgumentList '-u','app\app_vivo.py' `
  -WorkingDirectory "D:\2026\PROYECTOS IA\ASL_ViT\ASL_ViT" -WindowStyle Hidden
```

## Limitaciones conocidas

- M/N se confunden (formas casi idénticas); J/Z son dinámicas.
- Dataset 93 % mano derecha (usar Espejo para zurdos).
- No hay reconocimiento de oraciones ASL continuas de fábrica.
- El túnel de Cloudflare es temporal.
