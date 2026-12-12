# Sistema inteligente basado en arquitectura Transformer para el reconocimiento del alfabeto en lengua de señas

Proyecto final de Inteligencia Artificial (Universidad Andina del Cusco), equipo **Tralaleros**.
El sistema reconoce en tiempo real, con una cámara web, las letras del alfabeto de la lengua de señas americana (ASL)
mediante un **Vision Transformer (ViT)** adaptado con **transfer learning**, siguiendo la metodología **CRISP-DM**.

**Para entrenar y ejecutar todo: ver [GUIA_ENTRENAMIENTO.md](GUIA_ENTRENAMIENTO.md).**

## Fases de CRISP-DM

| Fase | Notebook / código | Qué se hace |
|---|---|---|
| 1. Comprensión del negocio | Informe del Avance 1 | Objetivos, criterios de éxito, riesgos, plan |
| 2. Comprensión de los datos | `notebooks/01_comprension_de_datos` | Análisis exploratorio del dataset ASL Alphabet |
| 3. Preparación de los datos | `notebooks/02_preparacion_de_datos`, `src/preparar_datos.py`, `src/mano.py` | División por bloques, quitar marco, recorte de la mano con MediaPipe, aumento de datos |
| 4. Modelado | `notebooks/03_modelado`, `src/modelo.py`, `src/entrenar.py` | ViT congelado + cabeza nueva de 29 clases (transfer learning); ResNet50 de comparación |
| 5. Evaluación | `notebooks/04_evaluacion`, `src/evaluar.py`, `src/explicabilidad.py` | Métricas, matriz de confusión, fotos propias, mapas de atención, criterios de éxito |
| 6. Despliegue | `notebooks/05_despliegue`, `src/exportar.py`, `src/inferencia.py`, `app/` | Exportación a ONNX/OpenVINO y aplicaciones con cámara y web |

## Estructura

```
├── GUIA_ENTRENAMIENTO.md     # paso a paso para instalar, entrenar y ejecutar
├── requirements.txt
├── data/                     # dataset (no se sube): raw/, processed/, propias/
├── notebooks/                # un notebook por fase (fuente .py y .ipynb ejecutado)
├── src/                      # código del proyecto
│   ├── config.py             # rutas, clases e hiperparámetros
│   ├── mano.py               # detección y recorte de la mano (MediaPipe)
│   ├── preparar_datos.py     # fase 3
│   ├── datos.py              # Dataset de PyTorch y aumento de datos
│   ├── modelo.py             # ViT / ResNet50 congelado + cabeza
│   ├── entrenar.py           # fase 4
│   ├── evaluar.py            # fase 5
│   ├── explicabilidad.py     # mapas de atención (attention rollout)
│   ├── exportar.py           # ONNX y OpenVINO
│   └── inferencia.py         # predicción en tiempo real y estabilizador
├── app/                      # aplicaciones de despliegue (separadas de la ciencia de datos)
├── tools/                    # verificar entorno, ejecutar notebooks, capturar fotos propias
├── models/                   # pesos entrenados (la cabeza .pt se sube; el .onnx no)
└── reports/                  # figuras, tablas y métricas generadas
```

## Decisiones técnicas principales

- **Transfer learning:** el ViT `google/vit-base-patch16-224` se congela por completo; solo se entrena la cabeza
  (LayerNorm + Dropout + Linear, unos 24 000 parámetros, menos del 0,1 % del modelo).
- **División por bloques:** las imágenes consecutivas del dataset son casi idénticas (fase 2), así que la división
  aleatoria inflaría la exactitud. Se usa 70 / 15 / 15 por tramos contiguos de cada clase, con 50 imágenes descartadas entre tramos.
- **Mismo recorte en entrenamiento y en la aplicación:** quitar el marco azul y recortar la mano con MediaPipe.
- **Evaluación honesta:** además del conjunto de prueba, se evalúa con la prueba de Kaggle y con fotos propias de la cámara.
