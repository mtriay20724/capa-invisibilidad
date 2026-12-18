import cv2
import numpy as np
import mediapipe as mp
import joblib
import time
modelo = joblib.load("modelo_gesto.pkl")
manos = mp.solutions.hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

def dedos_levantados(puntos):
    puntas = [8, 12, 16, 20]     # índice, corazón, anular, meñique
    nudillos = [6, 10, 14, 18]
    contador = 0
    for p, n in zip(puntas, nudillos):
        if puntos[p].y < puntos[n].y:
            contador += 1
    return contador

seg = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)


def efecto_cristal(frame, fondo, mascara):
    h, w = frame.shape[:2]
    m = cv2.GaussianBlur(mascara, (15, 15), 0)

    # 1) Lente: la silueta curva el fondo como un vidrio
    lente = cv2.GaussianBlur(mascara, (0, 0), 12)
    lx = cv2.Sobel(lente, cv2.CV_32F, 1, 0, ksize=3)
    ly = cv2.Sobel(lente, cv2.CV_32F, 0, 1, ksize=3)

    # 2) Textura: los detalles de tu ropa y cara deforman un poco mas
    gris = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (9, 9), 0)
    tx = cv2.Sobel(gris, cv2.CV_32F, 1, 0, ksize=5)
    ty = cv2.Sobel(gris, cv2.CV_32F, 0, 1, ksize=5)

    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_x = xs + (lx * 150 + tx * 0.01) * m
    map_y = ys + (ly * 150 + ty * 0.01) * m
    cristal = cv2.remap(fondo, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    # 3) Brillos: bordes de tu cuerpo y contorno de la silueta
    bordes = cv2.Canny(gris, 40, 120).astype(np.float32) / 255.0
    contorno = np.sqrt(lx**2 + ly**2) * 3
    brillo = np.clip(bordes * 0.5 + contorno, 0, 1) * m * 200
    cristal = np.clip(cristal.astype(np.float32) + brillo[..., None], 0, 255)
    cristal = cristal * (1 - 0.08 * m[..., None])
    m3 = m[..., None]
    salida = frame.astype(np.float32) * (1 - m3) + cristal * m3
    return salida.astype(np.uint8)

def extraer_rasgos(puntos):
    # 21 puntos (x, y) -> 42 números, centrados en la muñeca y escalados
    coords = np.array([[p.x, p.y] for p in puntos])
    coords = coords - coords[0]               # la muñeca pasa a ser (0, 0)
    escala = np.max(np.abs(coords))
    if escala > 0:
        coords = coords / escala              # da igual si estás cerca o lejos
    return coords.flatten().tolist()

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
cv2.namedWindow("Camara", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Camara", 800, 450)
cv2.moveWindow("Camara", 50, 50)

fondo = None
invisible = False
puno_visto = False
ultimo_gesto = -1
repeticiones = 0
nivel = 0.0
grabadora = None
while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mascara = seg.process(rgb).segmentation_mask
    
    resultado = manos.process(rgb)
    gesto = -1
    if resultado.multi_hand_landmarks:
        puntos = resultado.multi_hand_landmarks[0].landmark
        gesto = modelo.predict([extraer_rasgos(puntos)])[0]
        
        if gesto == ultimo_gesto:
            repeticiones += 1
        else:
            ultimo_gesto = gesto
            repeticiones = 1

        if repeticiones < 3:
            gesto = -1      # aún no estamos seguros
        if gesto == 0:
            puno_visto = True
        elif gesto == 1 and puno_visto and fondo is not None:
            invisible = not invisible
            puno_visto = False

    
    objetivo = 1.0 if invisible else 0.0
    nivel += (objetivo - nivel) * 0.25

    if fondo is not None and nivel > 0.01:
        cristal = efecto_cristal(frame, fondo, mascara)
        salida = cv2.addWeighted(frame, 1 - nivel, cristal, nivel, 0)
    else:
        salida = frame.copy()

    if grabadora is not None:
        grabadora.write(salida)

    cv2.putText(salida, f"Gesto: {gesto}", (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
    if grabadora is not None:
        cv2.circle(salida, (salida.shape[1] - 30, 30), 12, (0, 0, 255), -1)
    cv2.imshow("Camara", salida)

    tecla = cv2.waitKey(1) & 0xFF
    if tecla == ord('b'):
        fondo = frame.copy()
    elif tecla == ord('i'):
        invisible = not invisible
    elif tecla == ord('r'):
        if grabadora is None:
            alto, ancho = salida.shape[:2]
            nombre = time.strftime("video_%H%M%S.mp4")
            codec = cv2.VideoWriter_fourcc(*"mp4v")
            grabadora = cv2.VideoWriter(nombre, codec, 15, (ancho, alto))
            print("Grabando:", nombre)
        else:
            grabadora.release()
            grabadora = None
            print("Vídeo guardado")
    elif tecla == ord('q'):
        break

if grabadora is not None:
    grabadora.release()
cap.release()
cv2.destroyAllWindows()