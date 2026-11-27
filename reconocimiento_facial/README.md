# Proyecto: Machine Learning supervisado y Reconocimiento Facial

Reconoce rostros de personas con **OpenCV + dlib (face_recognition)** y un clasificador
supervisado de **scikit-learn**. Dibuja la caja del rostro y puntos clave (ojos, cejas,
nariz, boca, contorno).

## Estructura

```
reconocimiento_facial/
├── dataset/              <- una carpeta por persona con sus fotos
├── modelo/               <- aqui se guarda modelo.pkl
├── resultados/           <- imagenes anotadas y reporte
├── preparar_dataset.py   (opcional) descarga un dataset de ejemplo (LFW)
├── entrenar_modelo.py    FASE 1: entrenamiento supervisado
├── reconocer.py          FASE 2: reconocimiento + landmarks (imagen/carpeta/camara)
├── app_hud.py            APLICACION DE EVALUACION con panel HUD (genero, ojos, piel)  <-- principal
├── analisis.py           nucleo: genero (ML), color de ojos, tono de piel
├── dataset_genero/       hombre/ y mujer/ con fotos para entrenar el clasificador de genero
├── app_prueba.py         version simple de la aplicacion
└── requirements.txt
```

## 1. Instalacion

```bash
python -m venv venv
venv\Scripts\activate          # Windows   (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
pip install face_recognition --no-deps
```

**dlib en Windows:** necesita CMake y Visual Studio Build Tools. Si falla la
instalacion prueba `pip install dlib-bin` (version precompilada) y luego
`pip install face_recognition --no-deps` y `pip install face_recognition_models`.

## 2. Dataset

Elige una de estas opciones:

- **Tus fotos / las que descargues de DeepFace:** crea `dataset/NombrePersona/` con 10-30
  fotos de cada persona (rostro visible, buena luz, variedad de gestos/angulos).
- **Dataset de ejemplo:** `python preparar_dataset.py`

## 3. Entrenar el modelo (supervisado)

```bash
python entrenar_modelo.py                 # KNN (por defecto)
python entrenar_modelo.py --clasificador svm
```

Muestra la exactitud (accuracy) con un 25 % de datos de prueba y guarda `modelo/modelo.pkl`.

## 4. Probar

**Aplicacion de evaluacion (recomendada):**

```bash
python app_prueba.py
```

- *Elegir imagen*: reconoce a la persona y dibuja caja + puntos clave.
- *Probar carpeta*: evalua muchas imagenes; si estan en subcarpetas con el nombre de la persona, calcula la precision.
- *Camara*: reconocimiento en vivo (`q` para salir).

**Linea de comandos:**

```bash
python reconocer.py --imagen foto.jpg
python reconocer.py --carpeta imagenes_prueba
python reconocer.py --camara
```

## Como funciona

1. **Deteccion:** dlib HOG localiza cada rostro (caja delimitadora).
2. **Puntos clave:** modelo de 68 landmarks -> ojos, cejas, nariz, labios, mandibula.
3. **Encoding:** una red neuronal convolucional de dlib convierte cada rostro en un vector de 128 valores.
4. **Clasificacion supervisada:** KNN/SVM aprende a asociar cada vector con el nombre (etiqueta).
5. **Desconocidos:** si la distancia al rostro mas cercano de la persona predicha supera el
   umbral (0.6 por defecto, ajustable con `--umbral`), se marca como *Desconocido*.

## Panel HUD (app_hud.py)

1. Coloca fotos en `dataset_genero/hombre/` y `dataset_genero/mujer/` (10-20 de cada una).
2. `python app_hud.py` -> boton **ENTRENAR CLASIFICADOR ML** (entrena el clasificador de genero).
3. Carga imagenes con **CARGAR OBJETIVO**, **LOTES** o **SENSOR OPTICO** (camara).
4. El panel muestra genero con % de confianza, color de ojos, tono de piel e identidad
   (esta ultima solo si entrenaste `entrenar_modelo.py`).
5. **Verificacion humana:** aprueba o corrige y se guarda en `resultados/evaluaciones.csv`
   con la precision acumulada.

Color de ojos y de piel son estimaciones por analisis de pixeles; dependen de la iluminacion.
