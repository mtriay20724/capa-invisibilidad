# FASE 5 - Paso 1: grabar ejemplos de tus gestos
# Teclas: 0 = grabar PUÑO, 1 = grabar MANO ABIERTA, 2 = grabar OTRO gesto
#         p = pausar, q = salir y guardar
import csv
import cv2
import numpy as np
import mediapipe as mp

NOMBRES = ["puno", "abierta", "otro"]

manos = mp.solutions.hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
dibujo = mp.solutions.drawing_utils


def extraer_rasgos(puntos):
    # 21 puntos (x, y) -> 42 números, centrados en la muñeca y escalados
    coords = np.array([[p.x, p.y] for p in puntos])
    coords = coords - coords[0]               # la muñeca pasa a ser (0, 0)
    escala = np.max(np.abs(coords))
    if escala > 0:
        coords = coords / escala              # da igual si estás cerca o lejos
    return coords.flatten().tolist()


cap = cv2.VideoCapture(0)
cv2.namedWindow("Datos", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Datos", 960, 540)
cv2.moveWindow("Datos", 50, 50)

filas = []
grabando = None              # None = en pausa, o 0 / 1 / 2
contador = [0, 0, 0]

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resultado = manos.process(rgb)

    if resultado.multi_hand_landmarks:
        mano = resultado.multi_hand_landmarks[0]
        dibujo.draw_landmarks(frame, mano, mp.solutions.hands.HAND_CONNECTIONS)
        if grabando is not None:
            filas.append(extraer_rasgos(mano.landmark) + [grabando])
            contador[grabando] += 1

    estado = "PAUSA" if grabando is None else "GRABANDO: " + NOMBRES[grabando]
    cv2.putText(frame, estado, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 3)
    for i, nombre in enumerate(NOMBRES):
        cv2.putText(frame, f"{i} {nombre}: {contador[i]}", (20, 110 + 45 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 2)
    cv2.imshow("Datos", frame)

    tecla = cv2.waitKey(1) & 0xFF
    if tecla in (ord('0'), ord('1'), ord('2')):
        grabando = tecla - ord('0')
    elif tecla == ord('p'):
        grabando = None
    elif tecla == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# Añadimos al archivo (así puedes grabar en varias sesiones)
with open("datos_gestos.csv", "a", newline="") as f:
    csv.writer(f).writerows(filas)
print("Guardadas", len(filas), "filas en datos_gestos.csv:", contador)