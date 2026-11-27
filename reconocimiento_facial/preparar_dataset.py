"""
OPCIONAL - Genera un dataset de ejemplo en dataset/ a partir de LFW
(Labeled Faces in the Wild), descargado con scikit-learn (requiere internet la 1ra vez).

Uso:
    python preparar_dataset.py --min-fotos 30 --max-fotos 40

Tambien puedes usar tus propias fotos: crea una carpeta por persona dentro de dataset/
(o descarga un dataset desde la pagina de DeepFace indicada en el enunciado).
"""
import argparse
import os

import cv2
from sklearn.datasets import fetch_lfw_people

ap = argparse.ArgumentParser()
ap.add_argument("--min-fotos", type=int, default=30, help="minimo de fotos por persona en LFW")
ap.add_argument("--max-fotos", type=int, default=40, help="maximo de fotos a guardar por persona")
args = ap.parse_args()

base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")
lfw = fetch_lfw_people(min_faces_per_person=args.min_fotos, color=True, resize=1.5)

contador = {}
for img, idx in zip(lfw.images, lfw.target):
    nombre = lfw.target_names[idx].replace(" ", "_")
    if contador.get(nombre, 0) >= args.max_fotos:
        continue
    carpeta = os.path.join(base, nombre)
    os.makedirs(carpeta, exist_ok=True)
    contador[nombre] = contador.get(nombre, 0) + 1
    arr = img.astype("uint8") if img.max() > 1.5 else (img * 255).astype("uint8")
    cv2.imwrite(os.path.join(carpeta, f"{contador[nombre]:03d}.jpg"),
                cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))

print(f"Listo: {len(contador)} personas guardadas en {base}")
