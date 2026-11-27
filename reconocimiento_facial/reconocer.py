"""
FASE 2 - Reconocimiento facial con puntos clave (landmarks)

Para cada rostro:
  - caja delimitadora (bounding box)
  - nombre de la persona (o "Desconocido") y distancia
  - puntos clave: ojos, cejas, nariz, boca y contorno de la cara

Uso:
    python reconocer.py --imagen foto.jpg
    python reconocer.py --carpeta imagenes_prueba
    python reconocer.py --camara
"""
import argparse
import os
import pickle
import sys

import cv2
import numpy as np
import face_recognition

CARPETA_BASE = os.path.dirname(os.path.abspath(__file__))
RUTA_MODELO = os.path.join(CARPETA_BASE, "modelo", "modelo.pkl")
EXTENSIONES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# colores BGR por parte del rostro
COLORES = {
    "chin": (200, 200, 200),
    "left_eyebrow": (255, 128, 0), "right_eyebrow": (255, 128, 0),
    "nose_bridge": (0, 255, 255), "nose_tip": (0, 0, 255),
    "left_eye": (0, 255, 0), "right_eye": (0, 255, 0),
    "top_lip": (255, 0, 255), "bottom_lip": (255, 0, 255),
}


def cargar_modelo(ruta=RUTA_MODELO):
    if not os.path.exists(ruta):
        sys.exit("No existe el modelo. Ejecuta primero: python entrenar_modelo.py")
    with open(ruta, "rb") as f:
        return pickle.load(f)


def identificar(modelo, encoding):
    """Devuelve (nombre, distancia). 'Desconocido' si esta lejos de todos los entrenados."""
    nombre = modelo["clf"].predict([encoding])[0]
    mismos = modelo["X"][modelo["y"] == nombre]
    distancia = float(np.min(np.linalg.norm(mismos - encoding, axis=1)))
    if distancia > modelo["umbral"]:
        return "Desconocido", distancia
    return str(nombre), distancia


def dibujar_landmarks(img_bgr, puntos):
    for parte, pts in puntos.items():
        color = COLORES.get(parte, (255, 255, 255))
        radio = 4 if parte == "nose_tip" else 2
        for (x, y) in pts:
            cv2.circle(img_bgr, (x, y), radio, color, -1)


def reconocer_imagen(img_bgr, modelo, con_landmarks=True):
    """Procesa una imagen BGR. Devuelve (imagen_anotada, lista_de_resultados)."""
    salida = img_bgr.copy()
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    ubicaciones = face_recognition.face_locations(rgb, model="hog")
    if not ubicaciones:
        ubicaciones = face_recognition.face_locations(rgb, number_of_times_to_upsample=2)
    if not ubicaciones:
        return salida, []

    encodings = face_recognition.face_encodings(rgb, ubicaciones)
    landmarks = face_recognition.face_landmarks(rgb, ubicaciones) if con_landmarks else []

    resultados = []
    for i, ((top, right, bottom, left), enc) in enumerate(zip(ubicaciones, encodings)):
        nombre, dist = identificar(modelo, enc)
        color = (0, 200, 0) if nombre != "Desconocido" else (0, 0, 255)
        cv2.rectangle(salida, (left, top), (right, bottom), color, 2)

        etiqueta = f"{nombre} ({dist:.2f})"
        (tw, th), _ = cv2.getTextSize(etiqueta, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(salida, (left, bottom), (left + tw + 8, bottom + th + 12), color, -1)
        cv2.putText(salida, etiqueta, (left + 4, bottom + th + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        if con_landmarks and i < len(landmarks):
            dibujar_landmarks(salida, landmarks[i])

        resultados.append({"nombre": nombre, "distancia": dist,
                           "caja": (left, top, right, bottom)})
    return salida, resultados


def procesar_imagen(ruta, modelo, carpeta_salida):
    img = cv2.imread(ruta)
    if img is None:
        print(f"No se pudo leer: {ruta}")
        return []
    anotada, res = reconocer_imagen(img, modelo)
    os.makedirs(carpeta_salida, exist_ok=True)
    destino = os.path.join(carpeta_salida, "resultado_" + os.path.basename(ruta))
    cv2.imwrite(destino, anotada)
    print(f"{os.path.basename(ruta)}: " + (", ".join(r["nombre"] for r in res) or "sin rostros"))
    return res


def modo_camara(modelo):
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        sys.exit("No se pudo abrir la camara.")
    print("Presiona 'q' para salir.")
    while True:
        ok, frame = cam.read()
        if not ok:
            break
        chico = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)  # mas rapido
        anotada, _ = reconocer_imagen(chico, modelo)
        cv2.imshow("Reconocimiento facial", anotada)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cam.release()
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description="Reconocimiento facial con puntos clave")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--imagen")
    g.add_argument("--carpeta")
    g.add_argument("--camara", action="store_true")
    ap.add_argument("--salida", default=os.path.join(CARPETA_BASE, "resultados"))
    args = ap.parse_args()

    modelo = cargar_modelo()
    if args.camara:
        modo_camara(modelo)
    elif args.imagen:
        procesar_imagen(args.imagen, modelo, args.salida)
    else:
        for f in sorted(os.listdir(args.carpeta)):
            if f.lower().endswith(EXTENSIONES):
                procesar_imagen(os.path.join(args.carpeta, f), modelo, args.salida)
    print(f"\nImagenes anotadas en: {args.salida}")


if __name__ == "__main__":
    main()
