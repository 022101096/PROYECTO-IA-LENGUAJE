# Guía para entrenar y ejecutar el proyecto

Esta guía es para quien va a correr el entrenamiento completo en su PC (fases 3 a 6 de CRISP-DM).
Todo el código ya está listo: solo hay que instalar, colocar el dataset y ejecutar los notebooks en orden.

> Tiempo total estimado en una PC con RTX 5060 Ti: entre 1 y 2 horas, casi todo esperando.
> Los tiempos de esta guía son aproximados y dependen del procesador, del disco y de la GPU.

---

## 0. Requisitos

| Requisito | Detalle |
|---|---|
| Sistema | Windows 10 u 11 de 64 bits |
| GPU | NVIDIA con driver actualizado (para la RTX 5060 Ti, un driver reciente de la serie 570 o superior) |
| Python | **3.11 de 64 bits** (recomendado). Evitar 3.13 o superior: MediaPipe puede no tener versión para ellas |
| Git | Para clonar el repositorio y subir los resultados |
| Disco | Unos 10 GB libres |
| Cámara web | Para la aplicación y las fotos propias |

Importante: trabaja en una carpeta **fuera de OneDrive** (por ejemplo `C:\proyectos`). Si no, OneDrive intentará sincronizar 87 000 imágenes.

---

## 1. Clonar el proyecto

```powershell
mkdir C:\proyectos
cd C:\proyectos
git clone https://github.com/Rodrigo081004/Proyecto_Transformer_Se-as.git
cd Proyecto_Transformer_Se-as
```

## 2. Crear el entorno de Python

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
```

Si PowerShell no deja activar el entorno, ejecuta una vez: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

## 3. Instalar PyTorch con soporte para la GPU

La RTX 5060 Ti necesita una versión de PyTorch compilada con **CUDA 12.8 o superior**:

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

## 4. Instalar el resto de dependencias

```powershell
pip install -r requirements.txt
```

## 5. Colocar el dataset

1. Descarga `archive.zip` de https://www.kaggle.com/datasets/grassknoted/asl-alphabet (o pídele el archivo a Rodrigo).
2. Descomprímelo dentro de `data\raw`:

```powershell
Expand-Archive archive.zip -DestinationPath data\raw
```

(Descomprimir 87 000 imágenes puede tardar varios minutos.) Debe quedar así: `data\raw\asl_alphabet_train\asl_alphabet_train\A\A1.jpg` (y lo mismo para las 29 clases).

## 6. Verificar que todo esté listo

```powershell
python tools\verificar_entorno.py
```

Debe terminar con **TODO LISTO para entrenar**. Si algo sale en FALTA, mira la sección de problemas al final.

---

## 7. Ejecutar el proyecto, fase por fase

Cada notebook se ejecuta con `tools\ejecutar_notebook.py`, que guarda el `.ipynb` con todos sus resultados
(esas son las evidencias para el informe). El progreso se ve en la consola.
También se pueden abrir y ejecutar en VS Code o Jupyter.

| Paso | Comando | Qué hace | Tiempo aprox. |
|---|---|---|---|
| Fase 3 | `python tools\ejecutar_notebook.py notebooks\02_preparacion_de_datos.py` | Divide por bloques, quita el marco, recorta la mano con MediaPipe | 10–30 min |
| Fase 4 | `python tools\ejecutar_notebook.py notebooks\03_modelado.py` | Entrena el ViT (5 épocas) y la ResNet50 de comparación | 20–60 min |
| (Opcional) | `python tools\capturar_fotos.py` | Toma fotos propias para evaluar con la cámara real | 10 min |
| Fase 5 | `python tools\ejecutar_notebook.py notebooks\04_evaluacion.py` | Métricas, matriz de confusión, mapas de atención, comparación | 5–10 min |
| Fase 6 | `python tools\ejecutar_notebook.py notebooks\05_despliegue.py` | Exporta a ONNX y prueba los motores | 2–5 min |
| Demo | `python app\app_camara.py` | Aplicación en tiempo real con la cámara | — |

### Fotos propias (muy recomendado antes de la fase 5)
`python tools\capturar_fotos.py` abre la cámara. Haz una seña y presiona la tecla de esa letra para guardar la foto
(`1` = del, `2` = nothing, `3` = space, `ESC` = salir). Lo ideal son 5 a 10 fotos por letra, de 2 o 3 personas distintas
y con fondos distintos. Se guardan en `data\propias\` y la fase 5 las evalúa automáticamente.

### La aplicación
- `python app\app_camara.py` → ventana con la cámara, la letra reconocida, su confianza y el texto que se va formando.
  Mantén cada seña quieta alrededor de un segundo hasta que la barra naranja se llene.
  Teclas: `V` leer en voz alta, `C` limpiar, `BACKSPACE` borrar, `ESC` salir.
- `python app\app_camara.py --motor onnx` → lo mismo usando el modelo exportado.
- `python app\app_web.py` → interfaz web en http://127.0.0.1:7860 (foto desde la cámara o archivo).

### Alternativa sin notebooks (solo consola)
```powershell
python -m src.preparar_datos
python -m src.entrenar --backbone vit
python -m src.entrenar --backbone resnet50 --modo cache
python -m src.evaluar --backbone resnet50
python -m src.evaluar --backbone vit
python -m src.exportar
```

---

## 8. Qué devolver al equipo

Sube a GitHub los resultados (son livianos):

```powershell
git add notebooks\*.ipynb reports models\*.pt models\etiquetas.json
git commit -m "Fases 3 a 6: preparación, entrenamiento, evaluación y despliegue"
git push
```

- `notebooks\*.ipynb` → los notebooks ejecutados con sus resultados (evidencias).
- `reports\` → figuras, tablas y archivos JSON con todas las métricas.
- `models\asl_vit_cabeza.pt` y `models\asl_resnet50_cabeza.pt` → los pesos entrenados (son pequeños: solo la cabeza;
  el ViT preentrenado se descarga solo desde Hugging Face).
- `models\asl_vit.onnx` pesa unos 340 MB y **no entra en GitHub**: si el equipo lo necesita, compártelo por Drive.

Con eso, cualquier integrante puede ejecutar la aplicación sin volver a entrenar.

---

## 9. Problemas frecuentes

| Problema | Solución |
|---|---|
| `CUDA disponible: False` | PyTorch se instaló sin GPU. Desinstala (`pip uninstall torch torchvision`) y repite el paso 3 |
| `no kernel image is available` o error de arquitectura `sm_120` | La versión de PyTorch es antigua para la serie 50. Repite el paso 3 con `cu128` |
| `CUDA out of memory` | Usa un lote más chico: `python -m src.entrenar --backbone vit --batch 32` |
| Errores con los procesos del DataLoader en Windows | Ejecuta antes `$env:ASL_WORKERS=0` (más lento, pero estable) |
| `pip install mediapipe` falla | Revisa que sea Python 3.10, 3.11 o 3.12 de 64 bits. Como último recurso, en el notebook 02 cambia `USAR_MANO = False` |
| No descarga el modelo de MediaPipe o el ViT | Revisa la conexión a internet: se descargan la primera vez (unos 8 MB y 350 MB) |
| La cámara no abre | Cierra otras aplicaciones que la usen, o prueba `python app\app_camara.py --camara 1` |
| La voz no habla en español | Instala una voz en español en Windows (Configuración → Hora e idioma → Voz) |
| El dataset está en otra carpeta | `$env:ASL_DATA="D:\ruta\al\dataset"` antes de ejecutar |
