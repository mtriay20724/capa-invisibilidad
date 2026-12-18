# Capa de invisibilidad con IA

Efecto de invisibilidad en tiempo real con la webcam: al hacer un gesto con la mano (puño → mano abierta), la persona se vuelve transparente como si fuera de cristal y se ve el fondo a través de ella.

▶️ [Ver vídeo de demostración](video_191709.mp4)

## Cómo funciona

El proyecto combina modelos de IA ya entrenados con un modelo propio entrenado desde cero:

1. **Captura del fondo**: se guarda una foto del fondo vacío.
2. **Segmentación de personas** (MediaPipe Selfie Segmentation): una red neuronal decide, píxel a píxel, qué parte de la imagen es una persona.
3. **Efecto cristal**: dentro de la silueta se pinta el fondo, deformado como si se viera a través de un vidrio (`cv2.remap`), con brillos en los bordes (Sobel y Canny) y una transición suave.
4. **Detección de la mano** (MediaPipe Hands): se obtienen 21 puntos de la mano en cada fotograma.
5. **Clasificador de gestos propio**: una red neuronal (`MLPClassifier` de scikit-learn) entrenada con mis propios datos reconoce *puño*, *mano abierta* u *otro*. El gesto tiene que mantenerse varios fotogramas seguidos para evitar activaciones falsas.

## Instalación

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Uso

```bash
python main.py
```

| Tecla | Acción |
|---|---|
| `b` | Guardar el fondo (sal del plano antes) |
| `i` | Activar / desactivar el efecto manualmente |
| `r` | Empezar / parar la grabación de vídeo |
| `q` | Salir |

**Gesto:** cierra el puño y luego abre la mano mirando a la cámara para activar o desactivar el efecto.

## Entrenar tu propio modelo de gestos

1. `python recoger_datos.py` → graba ejemplos con las teclas `0` (puño), `1` (mano abierta) y `2` (otro). `p` pausa y `q` guarda.
2. `python entrenar.py` → entrena la red neuronal, muestra la precisión y la matriz de confusión y guarda `modelo_gesto.pkl`.

## Tecnologías

Python · OpenCV · MediaPipe · NumPy · scikit-learn

## Autor

Marc Triay Orfila — 2º DAW, I.E.S. Francisco Ayala (Granada)
