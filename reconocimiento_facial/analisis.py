"""
analisis.py - Nucleo de analisis facial (sin interfaz grafica)

  * GENERO (hombre / mujer): clasificador SUPERVISADO (Regresion Logistica) entrenado con
    los encodings de 128 valores de dlib de tus fotos etiquetadas.
  * COLOR DE OJOS y TONO DE PIEL: se estiman midiendo los pixeles alrededor de los
    puntos clave (landmarks) del rostro. Son estimaciones aproximadas (dependen de la luz).
  * IDENTIDAD: usa modelo/modelo.pkl si ya ejecutaste entrenar_modelo.py (opcional).

Fotos para el genero: dataset_genero/hombre/*.jpg   y   dataset_genero/mujer/*.jpg
(tambien funciona con archivos sueltos llamados hombre 1.jpg, mujer 14.jpg, ...)
"""
import os
import pickle
import re
import unicodedata

import cv2
import numpy as np
import face_recognition
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

BASE = os.path.dirname(os.path.abspath(__file__))
DATASET_GENERO = os.path.join(BASE, "dataset_genero")
RUTA_GENERO = os.path.join(BASE, "modelo", "genero.pkl")
RUTA_IDENTIDAD = os.path.join(BASE, "modelo", "modelo.pkl")
EXTENSIONES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

NOMBRES_OJOS = ["Negro", "Marrón oscuro", "Marrón claro", "Miel / Avellana",
                "Verde", "Azul", "Gris"]
NOMBRES_PIEL = ["Muy claro / Pálido", "Claro", "Medio / Trigueño", "Moreno", "Oscuro"]

_HOMBRE = {"hombre", "hombres", "varon", "varones", "masculino", "male", "man", "men"}
_MUJER = {"mujer", "mujeres", "femenino", "female", "woman", "women", "dama", "damas"}

VERDE = (102, 255, 0)  # BGR
COLORES_PTS = {
    "chin": (200, 200, 200),
    "left_eyebrow": (255, 160, 40), "right_eyebrow": (255, 160, 40),
    "nose_bridge": (0, 255, 255), "nose_tip": (60, 60, 255),
    "left_eye": (102, 255, 0), "right_eye": (102, 255, 0),
    "top_lip": (255, 80, 255), "bottom_lip": (255, 80, 255),
}


# ----------------------------------------------------------------- utilidades
def leer_imagen(ruta):
    """Lee una imagen BGR (soporta rutas con tildes/espacios en Windows). None si falla."""
    try:
        datos = np.fromfile(ruta, dtype=np.uint8)
        return cv2.imdecode(datos, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _reducir(bgr, max_lado=1000):
    h, w = bgr.shape[:2]
    if max(h, w) > max_lado:
        k = max_lado / max(h, w)
        bgr = cv2.resize(bgr, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
    return bgr


def etiqueta_genero(ruta):
    """'hombre' / 'mujer' segun la carpeta o el nombre del archivo; None si no se sabe."""
    for texto in (os.path.basename(os.path.dirname(ruta)), os.path.basename(ruta)):
        tokens = [t for t in re.split(r"[^a-záéíóúñ]+", texto.lower()) if t]
        if tokens:
            if tokens[0] in _HOMBRE:
                return "hombre"
            if tokens[0] in _MUJER:
                return "mujer"
    return None


def detectar(rgb):
    ubic = face_recognition.face_locations(rgb, model="hog")
    if not ubic:
        ubic = face_recognition.face_locations(rgb, number_of_times_to_upsample=2)
    if not ubic:
        h, w = rgb.shape[:2]
        if max(h, w) <= 250:  # imagen ya recortada a la cara
            ubic = [(0, w, h, 0)]
    return ubic


def _area(u):
    return (u[2] - u[0]) * (u[1] - u[3])


def _hex(b, g, r):
    return f"#{int(r):02X}{int(g):02X}{int(b):02X}"


def _ascii(texto):
    return unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode().upper()


# --------------------------------------------------------- genero (supervisado)
def _nuevo_clasificador():
    return LogisticRegression(C=10.0, max_iter=2000, class_weight="balanced")


def entrenar_genero(carpeta=DATASET_GENERO, salida=RUTA_GENERO, log=print):
    X, y, omitidas = [], [], 0
    if not os.path.isdir(carpeta):
        raise ValueError(f"No existe la carpeta {carpeta}. Crea dataset_genero/hombre y "
                         "dataset_genero/mujer con tus fotos.")
    archivos = []
    for raiz, _, fs in os.walk(carpeta):
        for f in sorted(fs):
            if f.lower().endswith(EXTENSIONES):
                archivos.append(os.path.join(raiz, f))

    for i, ruta in enumerate(archivos, 1):
        et = etiqueta_genero(ruta)
        if et is None:
            omitidas += 1
            continue
        img = leer_imagen(ruta)
        if img is None:
            omitidas += 1
            continue
        rgb = cv2.cvtColor(_reducir(img), cv2.COLOR_BGR2RGB)
        ubic = detectar(rgb)
        if not ubic:
            omitidas += 1
            continue
        enc = face_recognition.face_encodings(rgb, [max(ubic, key=_area)])
        if not enc:
            omitidas += 1
            continue
        X.append(enc[0])
        y.append(et)
        if i % 5 == 0:
            log(f"Procesadas {i}/{len(archivos)} imagenes...")

    y = np.array(y)
    n_h, n_m = int(np.sum(y == "hombre")), int(np.sum(y == "mujer"))
    if n_h < 2 or n_m < 2:
        raise ValueError(f"Se necesitan al menos 2 fotos de cada genero con rostro "
                         f"detectable (hombres: {n_h}, mujeres: {n_m}).")
    X = np.array(X)

    precision = None
    menor = min(n_h, n_m)
    if menor >= 3:
        cv = StratifiedKFold(n_splits=min(5, menor), shuffle=True, random_state=42)
        precision = float(cross_val_score(_nuevo_clasificador(), X, y, cv=cv).mean())

    clf = _nuevo_clasificador().fit(X, y)
    os.makedirs(os.path.dirname(salida), exist_ok=True)
    with open(salida, "wb") as f:
        pickle.dump({"clf": clf, "n": len(y)}, f)
    return {"hombres": n_h, "mujeres": n_m, "omitidas": omitidas,
            "precision_cv": precision, "ruta": salida}


def _cargar(ruta):
    if not os.path.exists(ruta):
        return None
    try:
        with open(ruta, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None


def cargar_genero():
    return _cargar(RUTA_GENERO)


def cargar_identidad():
    return _cargar(RUTA_IDENTIDAD)


def predecir_genero(modelo, enc):
    prob = modelo["clf"].predict_proba([enc])[0]
    i = int(np.argmax(prob))
    return str(modelo["clf"].classes_[i]), float(prob[i])


def identificar(modelo, enc):
    nombre = modelo["clf"].predict([enc])[0]
    mismos = modelo["X"][modelo["y"] == nombre]
    dist = float(np.min(np.linalg.norm(mismos - enc, axis=1)))
    return ("Desconocido" if dist > modelo["umbral"] else str(nombre)), dist


# -------------------------------------------------------------- color de ojos
def _disco(img, centro, radio):
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    cv2.circle(mask, (int(round(centro[0])), int(round(centro[1]))), int(radio), 255, -1)
    return img[mask > 0]


def _nombrar_ojo(h, s, v):
    if v < 50:
        return "Negro"
    if s < 35:
        return "Gris"
    if 90 <= h <= 135:
        return "Azul"
    if 35 <= h < 90:
        return "Verde"
    if 18 <= h < 35 and s >= 70 and v >= 120:
        return "Miel / Avellana"
    return "Marrón oscuro" if v < 100 else "Marrón claro"


def color_ojos(bgr, lm):
    """(nombre, '#RRGGBB') o None."""
    pix = []
    for clave in ("left_eye", "right_eye"):
        pts = lm.get(clave)
        if not pts or len(pts) < 6:
            continue
        p = np.array(pts, float)
        ancho = np.linalg.norm(p[0] - p[3])
        pix.append(_disco(bgr, p.mean(axis=0), max(2, ancho * 0.17)))
    if not pix:
        return None
    pix = np.vstack(pix)
    if len(pix) == 0:
        return None
    hsv = cv2.cvtColor(pix.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    buenos = (hsv[:, 2] > 25) & (hsv[:, 2] < 235)  # quita pupila y reflejos
    if buenos.sum() >= 5:
        pix, hsv = pix[buenos], hsv[buenos]
    h, s, v = np.median(hsv, axis=0)
    b, g, r = np.median(pix, axis=0)
    return _nombrar_ojo(h, s, v), _hex(b, g, r)


# --------------------------------------------------------------- tono de piel
def _nombrar_piel(L):
    if L >= 75:
        return "Muy claro / Pálido"
    if L >= 65:
        return "Claro"
    if L >= 55:
        return "Medio / Trigueño"
    if L >= 42:
        return "Moreno"
    return "Oscuro"


def tono_piel(bgr, lm, caja):
    """(nombre, '#RRGGBB') medido en ambas mejillas, o None."""
    top, right, bottom, left = caja
    ancho = max(1, right - left)
    radio = max(3, ancho * 0.045)
    centros = []
    try:
        ojo_i = np.mean(lm["left_eye"], axis=0)
        ojo_d = np.mean(lm["right_eye"], axis=0)
        nariz = np.mean(lm["nose_tip"], axis=0)
        ch = lm["chin"]
        centros = [0.4 * ojo_i + 0.4 * np.array(ch[3], float) + 0.2 * nariz,
                   0.4 * ojo_d + 0.4 * np.array(ch[13], float) + 0.2 * nariz]
    except Exception:
        pass
    if not centros:
        alto = bottom - top
        centros = [(left + 0.3 * ancho, top + 0.6 * alto),
                   (left + 0.7 * ancho, top + 0.6 * alto)]
    pix = np.vstack([_disco(bgr, c, radio) for c in centros])
    if len(pix) == 0:
        return None
    b, g, r = np.median(pix, axis=0)
    lab = cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2LAB)[0, 0]
    return _nombrar_piel(float(lab[0]) * 100 / 255), _hex(b, g, r)


# ------------------------------------------------------------------------ HUD
def dibujar_hud(img, caja, lm, texto=""):
    top, right, bottom, left = caja
    largo = int(min(right - left, bottom - top) * 0.22)
    for x, y, dx, dy in ((left, top, 1, 1), (right, top, -1, 1),
                         (left, bottom, 1, -1), (right, bottom, -1, -1)):
        cv2.line(img, (x, y), (x + dx * largo, y), VERDE, 2)
        cv2.line(img, (x, y), (x, y + dy * largo), VERDE, 2)
    cv2.rectangle(img, (left, top), (right, bottom), (60, 120, 40), 1)
    for parte, pts in lm.items():
        radio = 3 if parte == "nose_tip" else 2
        for x, y in pts:
            cv2.circle(img, (int(x), int(y)), radio, COLORES_PTS.get(parte, VERDE), -1)
    if texto:
        cv2.putText(img, _ascii(texto), (left, max(18, top - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, VERDE, 2)


# ------------------------------------------------------------ camara en vivo
def analizar_vivo(bgr, m_genero=None, con_genero=False):
    """Version rapida para la camara. Devuelve [(caja, landmarks, texto)] del mas grande al mas chico."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    ubics = sorted(face_recognition.face_locations(rgb, model="hog"), key=_area, reverse=True)
    if not ubics:
        return []
    lms = face_recognition.face_landmarks(rgb, ubics)
    textos = [""] * len(ubics)
    if con_genero and m_genero is not None:
        for i, enc in enumerate(face_recognition.face_encodings(rgb, ubics)):
            g, c = predecir_genero(m_genero, enc)
            textos[i] = f"{g} {c:.0%}"
    return list(zip(ubics, lms, textos))


def escalar(caja, lm, k):
    """Multiplica coordenadas de una caja y sus landmarks por k (para volver al tamano original)."""
    top, right, bottom, left = caja
    caja2 = (int(top * k), int(right * k), int(bottom * k), int(left * k))
    lm2 = {p: [(int(x * k), int(y * k)) for x, y in pts] for p, pts in lm.items()}
    return caja2, lm2


# ----------------------------------------------------- edad (DeepFace, opcional)
ESTADO_DEEPFACE = {"ok": None, "error": ""}


def edad_deepface(bgr, caja):
    """Edad estimada (int) con DeepFace, o None si no esta disponible. Opcional."""
    if ESTADO_DEEPFACE["ok"] is False:
        return None
    try:
        from deepface import DeepFace
        top, right, bottom, left = caja
        h, w = bgr.shape[:2]
        mx, my = int((right - left) * 0.25), int((bottom - top) * 0.25)
        rostro = bgr[max(0, top - my):min(h, bottom + my),
                     max(0, left - mx):min(w, right + mx)]
        res = DeepFace.analyze(rostro, actions=["age"], enforce_detection=False,
                               detector_backend="skip", silent=True)
        res = res[0] if isinstance(res, list) else res
        ESTADO_DEEPFACE["ok"] = True
        return int(res["age"])
    except Exception as e:
        ESTADO_DEEPFACE["ok"] = False
        ESTADO_DEEPFACE["error"] = str(e)[:400]
        return None


# ------------------------------------------------------------- analisis total
def analizar(bgr, m_genero=None, m_id=None, con_edad=False):
    """Devuelve (imagen_anotada, lista_de_rostros) ordenada del rostro mas grande al mas chico."""
    bgr = _reducir(bgr)
    salida = bgr.copy()
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    ubics = sorted(detectar(rgb), key=_area, reverse=True)
    if not ubics:
        return salida, []

    encs = face_recognition.face_encodings(rgb, ubics)
    lms = face_recognition.face_landmarks(rgb, ubics)

    rostros = []
    for i, (caja, enc, lm) in enumerate(zip(ubics, encs, lms)):
        genero = conf = nombre = dist = None
        if m_genero is not None:
            genero, conf = predecir_genero(m_genero, enc)
        if m_id is not None:
            nombre, dist = identificar(m_id, enc)

        partes = []
        if genero:
            partes.append(f"{genero} {conf:.0%}")
        if nombre:
            partes.append(nombre)
        dibujar_hud(salida, caja, lm, " | ".join(partes))

        rostros.append({
            "caja": caja, "genero": genero, "confianza": conf,
            "nombre": nombre, "distancia": dist,
            "ojos": color_ojos(bgr, lm), "piel": tono_piel(bgr, lm, caja),
            "edad": edad_deepface(bgr, caja) if (con_edad and i == 0) else None,
        })
    return salida, rostros