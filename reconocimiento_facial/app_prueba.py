"""
APLICACION DE PRUEBA (evaluacion)

Interfaz grafica (Tkinter) para probar el codigo con los rostros que seleccionaste:
  - "Elegir imagen": reconoce la persona y dibuja caja + puntos clave.
  - "Probar carpeta": evalua todas las imagenes de una carpeta. Si la carpeta tiene
    subcarpetas con el nombre de cada persona, calcula tambien el porcentaje de aciertos.
  - "Camara": reconocimiento en vivo.

Uso:  python app_prueba.py   (requiere haber ejecutado entrenar_modelo.py)
"""
import os
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext

import cv2
from PIL import Image, ImageTk

import reconocer

EXT = reconocer.EXTENSIONES


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Reconocimiento facial - Prueba del modelo")
        self.geometry("900x680")
        try:
            self.modelo = reconocer.cargar_modelo()
        except SystemExit as e:
            messagebox.showerror("Modelo no encontrado", str(e))
            self.destroy()
            return

        barra = tk.Frame(self)
        barra.pack(fill="x", padx=8, pady=8)
        for texto, cmd in [("Elegir imagen", self.elegir_imagen),
                           ("Probar carpeta", self.probar_carpeta),
                           ("Camara", self.abrir_camara)]:
            tk.Button(barra, text=texto, command=cmd, width=16).pack(side="left", padx=4)
        self.con_puntos = tk.BooleanVar(value=True)
        tk.Checkbutton(barra, text="Mostrar puntos clave", variable=self.con_puntos).pack(side="left", padx=10)

        self.lienzo = tk.Label(self, bg="#222", width=80, height=24)
        self.lienzo.pack(padx=8, pady=4, fill="both", expand=True)
        self.log = scrolledtext.ScrolledText(self, height=9)
        self.log.pack(fill="x", padx=8, pady=8)
        self.escribir(f"Modelo cargado ({self.modelo['tipo']}, {len(set(self.modelo['y']))} personas).")

    def escribir(self, txt):
        self.log.insert("end", txt + "\n")
        self.log.see("end")
        self.update_idletasks()

    def mostrar(self, img_bgr):
        h, w = img_bgr.shape[:2]
        escala = min(860 / w, 420 / h, 1.0)
        img = cv2.resize(img_bgr, (int(w * escala), int(h * escala)))
        foto = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        self.lienzo.configure(image=foto, width=img.shape[1], height=img.shape[0])
        self.lienzo.image = foto

    def elegir_imagen(self):
        ruta = filedialog.askopenfilename(
            filetypes=[("Imagenes", "*.jpg *.jpeg *.png *.bmp *.webp")])
        if not ruta:
            return
        img = cv2.imread(ruta)
        if img is None:
            return messagebox.showerror("Error", "No se pudo leer la imagen.")
        anotada, res = reconocer.reconocer_imagen(img, self.modelo, self.con_puntos.get())
        self.mostrar(anotada)
        if not res:
            self.escribir(f"{os.path.basename(ruta)}: no se detecto ningun rostro.")
        for r in res:
            self.escribir(f"{os.path.basename(ruta)} -> {r['nombre']} (distancia {r['distancia']:.2f})")

    def probar_carpeta(self):
        carpeta = filedialog.askdirectory(title="Carpeta con imagenes de prueba")
        if not carpeta:
            return
        salida = os.path.join(reconocer.CARPETA_BASE, "resultados")
        os.makedirs(salida, exist_ok=True)

        archivos = []  # (ruta, persona_real o None)
        for raiz, _, fs in os.walk(carpeta):
            real = os.path.basename(raiz) if raiz != carpeta else None
            for f in sorted(fs):
                if f.lower().endswith(EXT):
                    archivos.append((os.path.join(raiz, f), real))

        aciertos = total_etiquetadas = 0
        for ruta, real in archivos:
            img = cv2.imread(ruta)
            if img is None:
                continue
            anotada, res = reconocer.reconocer_imagen(img, self.modelo, self.con_puntos.get())
            cv2.imwrite(os.path.join(salida, "resultado_" + os.path.basename(ruta)), anotada)
            self.mostrar(anotada)
            pred = res[0]["nombre"] if res else "sin rostro"
            linea = f"{os.path.basename(ruta)} -> {pred}"
            if real:
                total_etiquetadas += 1
                ok = pred == real
                aciertos += ok
                linea += f"   (real: {real}) {'OK' if ok else 'X'}"
            self.escribir(linea)

        if total_etiquetadas:
            self.escribir(f"\nPrecision: {aciertos}/{total_etiquetadas} = {aciertos / total_etiquetadas:.1%}")
        self.escribir(f"Imagenes anotadas guardadas en: {salida}")

    def abrir_camara(self):
        self.withdraw()
        try:
            reconocer.modo_camara(self.modelo)
        finally:
            self.deiconify()


if __name__ == "__main__":
    App().mainloop()
