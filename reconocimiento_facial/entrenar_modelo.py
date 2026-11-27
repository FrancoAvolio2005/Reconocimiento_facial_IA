"""
FASE 1 - Entrenamiento del modelo (Machine Learning supervisado)

Lee el dataset organizado asi:
    dataset/
        Persona_A/  foto1.jpg foto2.jpg ...
        Persona_B/  foto1.jpg ...

1. Detecta el rostro en cada imagen y lo convierte en un vector de 128 numeros
   (encoding de dlib / face_recognition).
2. Entrena un clasificador supervisado (KNN o SVM de scikit-learn) donde
   X = encodings y y = nombre de la persona (etiqueta).
3. Evalua con un conjunto de prueba y guarda el modelo en modelo/modelo.pkl

Uso:
    python entrenar_modelo.py
    python entrenar_modelo.py --clasificador svm
"""
import argparse
import os
import pickle
import sys

import numpy as np
import face_recognition
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

EXTENSIONES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
CARPETA_BASE = os.path.dirname(os.path.abspath(__file__))


def codificar_imagen(ruta):
    """Devuelve el encoding (128,) del rostro mas grande de la imagen, o None."""
    img = face_recognition.load_image_file(ruta)
    alto, ancho = img.shape[:2]

    ubicaciones = face_recognition.face_locations(img, model="hog")
    if not ubicaciones:
        # imagenes pequenas o rostros chicos: se amplia la imagen al detectar
        ubicaciones = face_recognition.face_locations(
            img, number_of_times_to_upsample=2, model="hog"
        )
    if not ubicaciones and max(alto, ancho) <= 250:
        # imagen ya recortada a la cara (ej. datasets tipo LFW recortado)
        ubicaciones = [(0, ancho, alto, 0)]
    if not ubicaciones:
        return None

    # si hay varios rostros se usa el de mayor area
    mayor = max(ubicaciones, key=lambda u: (u[2] - u[0]) * (u[1] - u[3]))
    codigos = face_recognition.face_encodings(img, known_face_locations=[mayor])
    return codigos[0] if codigos else None


def cargar_dataset(carpeta):
    X, y, omitidas = [], [], []
    personas = sorted(
        d for d in os.listdir(carpeta) if os.path.isdir(os.path.join(carpeta, d))
    )
    if not personas:
        sys.exit(f"No hay subcarpetas de personas en: {carpeta}")

    for persona in personas:
        ruta_persona = os.path.join(carpeta, persona)
        archivos = [f for f in os.listdir(ruta_persona) if f.lower().endswith(EXTENSIONES)]
        ok = 0
        for nombre in archivos:
            ruta = os.path.join(ruta_persona, nombre)
            try:
                cod = codificar_imagen(ruta)
            except Exception as e:  # imagen corrupta, etc.
                cod = None
                print(f"  ! Error en {ruta}: {e}")
            if cod is None:
                omitidas.append(ruta)
            else:
                X.append(cod)
                y.append(persona)
                ok += 1
        print(f"[{persona}] {ok}/{len(archivos)} imagenes usadas")
    return np.array(X), np.array(y), omitidas


def crear_clasificador(tipo, n_muestras):
    if tipo == "svm":
        return SVC(kernel="linear", probability=True)
    return KNeighborsClassifier(
        n_neighbors=max(1, min(3, n_muestras)), weights="distance", metric="euclidean"
    )


def main():
    ap = argparse.ArgumentParser(description="Entrena el modelo de reconocimiento facial")
    ap.add_argument("--dataset", default=os.path.join(CARPETA_BASE, "dataset"))
    ap.add_argument("--salida", default=os.path.join(CARPETA_BASE, "modelo", "modelo.pkl"))
    ap.add_argument("--clasificador", choices=["knn", "svm"], default="knn")
    ap.add_argument("--umbral", type=float, default=0.6,
                    help="distancia maxima para aceptar a una persona (menor = mas estricto)")
    args = ap.parse_args()

    print("Procesando dataset...")
    X, y, omitidas = cargar_dataset(args.dataset)
    if len(X) == 0:
        sys.exit("No se pudo extraer ningun rostro del dataset.")
    print(f"\nTotal: {len(X)} rostros, {len(set(y))} personas, {len(omitidas)} imagenes sin rostro")

    # --- evaluacion (train/test) ---
    conteo = {p: int(np.sum(y == p)) for p in set(y)}
    reporte = ""
    if len(set(y)) >= 2 and min(conteo.values()) >= 2 and len(X) >= 10:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.25, stratify=y, random_state=42
        )
        clf_eval = crear_clasificador(args.clasificador, len(X_tr))
        clf_eval.fit(X_tr, y_tr)
        pred = clf_eval.predict(X_te)
        acc = accuracy_score(y_te, pred)
        reporte = (f"Clasificador: {args.clasificador}\n"
                   f"Exactitud (accuracy) en prueba: {acc:.2%}\n\n"
                   + classification_report(y_te, pred, zero_division=0))
        print("\n" + reporte)
    else:
        print("\nPocas imagenes por persona: se omite la evaluacion train/test.")

    # --- entrenamiento final con todos los datos ---
    clf = crear_clasificador(args.clasificador, len(X))
    clf.fit(X, y)

    os.makedirs(os.path.dirname(args.salida), exist_ok=True)
    with open(args.salida, "wb") as f:
        pickle.dump({"clf": clf, "X": X, "y": y, "umbral": args.umbral,
                     "tipo": args.clasificador}, f)
    print(f"\nModelo guardado en: {args.salida}")

    if reporte:
        os.makedirs(os.path.join(CARPETA_BASE, "resultados"), exist_ok=True)
        with open(os.path.join(CARPETA_BASE, "resultados", "reporte_entrenamiento.txt"),
                  "w", encoding="utf-8") as f:
            f.write(reporte)


if __name__ == "__main__":
    main()
