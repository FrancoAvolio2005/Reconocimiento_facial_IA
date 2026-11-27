"""
APLICACION DE EVALUACION - Panel de reconocimiento facial (HUD)

  * Caja + puntos clave del rostro sobre la imagen.
  * Genero (hombre/mujer) con % de confianza  -> modelo supervisado (ML)
  * Color de ojos y tono de piel estimados
  * Nombre de la persona (si entrenaste modelo.pkl con entrenar_modelo.py)
  * Verificacion humana: apruebas o corriges y se guarda en resultados/evaluaciones.csv
  * Boton ENTRENAR CLASIFICADOR ML: entrena con dataset_genero/hombre y dataset_genero/mujer

Uso:  python app_hud.py
"""
import csv
import os
import queue
import random
import re
import threading
import time
from datetime import datetime
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

import analisis

BASE = analisis.BASE
CSV_RUTA = os.path.join(BASE, "resultados", "evaluaciones.csv")
CSV_CAMPOS = ["fecha", "archivo", "genero_pred", "confianza", "genero_real",
              "ojos_pred", "ojos_real", "piel_pred", "piel_real", "nombre_pred",
              "acierto_genero"]

BG, PANEL = "#0a0f1a", "#0d1524"
VERDE, AZUL, ROSA, AMBAR, ROJO = "#00ff66", "#38bdf8", "#ff5fa2", "#ffb020", "#ff4d4d"
TEXTO, TENUE = "#b8f5cc", "#5f7a6a"
F = ("Consolas", 9)
FB = ("Consolas", 9, "bold")
FG = ("Consolas", 12, "bold")
VIS_W, VIS_H = 640, 450


def natural(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s.lower())]


def boton(padre, texto, cmd, color=VERDE):
    return tk.Button(padre, text=texto, command=cmd, fg=color, bg="#0f1d2e",
                     activebackground=color, activeforeground="#000", relief="flat",
                     font=FB, padx=8, pady=3, cursor="hand2",
                     highlightthickness=1, highlightbackground=color, bd=0)


def panel(padre, titulo, color=VERDE):
    marco = tk.Frame(padre, bg=PANEL, highlightbackground=color, highlightthickness=1)
    tk.Label(marco, text=f"[ {titulo} ]", fg=color, bg=PANEL, font=FB).pack(
        anchor="w", padx=8, pady=(6, 2))
    return marco


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Sistema de Reconocimiento Facial // HUD")
        self.geometry("1200x740")
        self.minsize(1100, 700)
        self.configure(bg=BG)

        self.m_genero = analisis.cargar_genero()
        self.m_id = analisis.cargar_identidad()
        self.lista, self.idx, self.ruta, self.resultado = [], 0, None, None
        self.cola = queue.Queue()
        self._foto = None

        self.var_estado = tk.StringVar()
        self.var_obj = tk.StringVar(value=">> OBJETIVO: (ninguno)")
        self.var_contador = tk.StringVar(value="")
        self.var_archivo = tk.StringVar()
        self.var_g, self.var_o, self.var_p = tk.StringVar(), tk.StringVar(), tk.StringVar()

        self._estilo()
        self._ui()
        self._estado_inicial()
        self.actualizar_stats()
        self._reloj()
        self._sondear()

    # ------------------------------------------------------------------ UI
    def _estilo(self):
        st = ttk.Style(self)
        st.theme_use("clam")
        st.configure("TCombobox", fieldbackground="#0b1626", background="#0f1d2e",
                     foreground=TEXTO, arrowcolor=VERDE, bordercolor=VERDE,
                     selectbackground="#0b1626", selectforeground=TEXTO)
        st.map("TCombobox", fieldbackground=[("readonly", "#0b1626")],
               foreground=[("readonly", TEXTO)])
        self.option_add("*TCombobox*Listbox.background", "#0b1626")
        self.option_add("*TCombobox*Listbox.foreground", TEXTO)
        self.option_add("*TCombobox*Listbox.selectBackground", VERDE)
        self.option_add("*TCombobox*Listbox.selectForeground", "#000")

    def _ui(self):
        barra = tk.Frame(self, bg=BG, highlightbackground=VERDE, highlightthickness=1)
        barra.pack(fill="x", padx=10, pady=(10, 6))
        tk.Label(barra, textvariable=self.var_estado, fg=VERDE, bg=BG, font=FB).pack(
            side="left", padx=8, pady=4)
        self.lbl_reloj = tk.Label(barra, fg=TENUE, bg=BG, font=F)
        self.lbl_reloj.pack(side="right", padx=8)

        cuerpo = tk.Frame(self, bg=BG)
        cuerpo.pack(fill="both", expand=True, padx=10, pady=4)
        cuerpo.columnconfigure(0, weight=3)
        cuerpo.columnconfigure(1, weight=2)
        cuerpo.rowconfigure(0, weight=1)

        # ---------- izquierda: imagen + controles
        izq = tk.Frame(cuerpo, bg=PANEL, highlightbackground=VERDE, highlightthickness=1)
        izq.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        cab = tk.Frame(izq, bg=PANEL)
        cab.pack(fill="x", padx=8, pady=(6, 2))
        tk.Label(cab, textvariable=self.var_obj, fg=VERDE, bg=PANEL, font=FB).pack(side="left")
        tk.Label(cab, textvariable=self.var_contador, fg=TENUE, bg=PANEL, font=F).pack(side="right")

        self.vis = tk.Frame(izq, bg="#05080f", width=VIS_W, height=VIS_H)
        self.vis.pack_propagate(False)
        self.vis.pack(padx=8, pady=4)
        self.lbl_img = tk.Label(self.vis, bg="#05080f", fg=TENUE, font=F,
                                text="Carga una imagen (CARGAR OBJETIVO) o un lote")
        self.lbl_img.pack(expand=True)

        fila1 = tk.Frame(izq, bg=PANEL)
        fila1.pack(fill="x", padx=8, pady=(4, 2))
        tk.Label(fila1, text="ARCHIVO:", fg=TENUE, bg=PANEL, font=F).pack(side="left")
        tk.Entry(fila1, textvariable=self.var_archivo, state="readonly", width=24,
                 readonlybackground="#0b1626", fg=TEXTO, font=F, relief="flat").pack(
            side="left", padx=6)
        boton(fila1, "◄ ANT", lambda: self.mover(-1)).pack(side="left", padx=2)
        boton(fila1, "SIG ►", lambda: self.mover(1)).pack(side="left", padx=2)
        boton(fila1, "AZAR", self.azar, AMBAR).pack(side="left", padx=2)

        fila2 = tk.Frame(izq, bg=PANEL)
        fila2.pack(fill="x", padx=8, pady=(2, 8))
        boton(fila2, "CARGAR OBJETIVO", self.cargar_objetivo).pack(side="left", padx=2)
        boton(fila2, "SENSOR ÓPTICO", self.sensor_optico, AZUL).pack(side="left", padx=2)
        tk.Label(fila2, text="LOTES:", fg=TENUE, bg=PANEL, font=F).pack(side="left", padx=(10, 2))
        boton(fila2, "HOMBRES", lambda: self.cargar_lote("hombre"), AZUL).pack(side="left", padx=2)
        boton(fila2, "MUJERES", lambda: self.cargar_lote("mujer"), ROSA).pack(side="left", padx=2)

        # ---------- derecha: paneles
        der = tk.Frame(cuerpo, bg=BG)
        der.grid(row=0, column=1, sticky="nsew")

        tel = panel(der, "TELEMETRÍA BIOMÉTRICA")
        tel.pack(fill="x", pady=(0, 6))
        g = tk.Frame(tel, bg=PANEL)
        g.pack(fill="x", padx=8, pady=(0, 8))
        g.columnconfigure(2, weight=1)
        self.v_genero = self._fila(g, 0, "GÉNERO:")
        self.v_nombre = self._fila(g, 1, "IDENTIDAD:")
        self.v_ojos, self.sw_ojos = self._fila(g, 2, "TONO OCULAR:", swatch=True)
        self.v_piel, self.sw_piel = self._fila(g, 3, "CROMÁTICA PIEL:", swatch=True)
        self.v_edad = self._fila(g, 4, "EDAD ESTIMADA:")
        self.v_rostros = self._fila(g, 5, "ROSTROS:")
        self.var_edad = tk.BooleanVar(value=True)
        tk.Checkbutton(tel, text="Estimar edad (DeepFace)", variable=self.var_edad,
                       fg=TENUE, bg=PANEL, selectcolor=PANEL, activebackground=PANEL,
                       activeforeground=VERDE, font=F).pack(anchor="w", padx=8, pady=(0, 6))

        ver = panel(der, "VERIFICACIÓN HUMANA // VALORACIÓN DEL OPERADOR", AMBAR)
        ver.pack(fill="x", pady=(0, 6))
        tk.Label(ver, text="Valida si la telemetría es exacta o corrígela y guarda.",
                 fg=TENUE, bg=PANEL, font=F, wraplength=380, justify="left").pack(
            anchor="w", padx=8)
        bb = tk.Frame(ver, bg=PANEL)
        bb.pack(fill="x", padx=8, pady=6)
        boton(bb, "✔ APROBAR PREDICCIÓN", lambda: self.guardar(aprobar=True)).pack(side="left", padx=2)
        boton(bb, "GUARDAR EVALUACIÓN", lambda: self.guardar(False), AMBAR).pack(side="left", padx=2)
        vv = tk.Frame(ver, bg=PANEL)
        vv.pack(fill="x", padx=8, pady=(0, 8))
        for i, (txt, var, vals) in enumerate((
                ("GÉNERO REAL:", self.var_g, ["Hombre", "Mujer"]),
                ("OJOS REAL:", self.var_o, analisis.NOMBRES_OJOS),
                ("PIEL REAL:", self.var_p, analisis.NOMBRES_PIEL))):
            tk.Label(vv, text=txt, fg=TENUE, bg=PANEL, font=F).grid(row=i, column=0, sticky="w", pady=2)
            ttk.Combobox(vv, textvariable=var, values=vals, state="readonly", width=22,
                         font=F).grid(row=i, column=1, padx=8, pady=2, sticky="w")

        log = panel(der, "BASE DE DATOS // REGISTROS")
        log.pack(fill="x")
        self.lbl_stats = tk.Label(log, fg=TEXTO, bg=PANEL, font=F, justify="left")
        self.lbl_stats.pack(anchor="w", padx=8)
        bl = tk.Frame(log, bg=PANEL)
        bl.pack(fill="x", padx=8, pady=8)
        boton(bl, "ABRIR CSV", self.abrir_csv).pack(side="left", padx=2)
        boton(bl, "ENTRENAR CLASIFICADOR ML", self.entrenar, ROSA).pack(side="left", padx=2)

    def _fila(self, g, fila, texto, swatch=False):
        tk.Label(g, text=texto, fg=TENUE, bg=PANEL, font=F).grid(row=fila, column=0, sticky="w", pady=2)
        sw = None
        if swatch:
            sw = tk.Frame(g, width=16, height=16, bg=PANEL, highlightbackground=TENUE,
                          highlightthickness=1)
            sw.grid(row=fila, column=1, padx=6)
        lbl = tk.Label(g, text="—", fg=TEXTO, bg=PANEL, font=FB, anchor="w")
        lbl.grid(row=fila, column=2, sticky="w", padx=(0 if swatch else 6, 0))
        return (lbl, sw) if swatch else lbl

    def _estado_inicial(self):
        if self.m_genero is None:
            self.var_estado.set("[ ESTADO: EN LÍNEA // CLASIFICADOR DE GÉNERO SIN ENTRENAR ]")
        else:
            self.var_estado.set("[ ESTADO: EN LÍNEA // PROTOCOLO DE RECONOCIMIENTO FACIAL v1.0 ]")

    def _reloj(self):
        self.lbl_reloj.config(text="HORA: " + time.strftime("%H:%M:%S"))
        self.after(1000, self._reloj)

    # --------------------------------------------------------------- carga
    def _set_lista(self, rutas, idx=0):
        self.lista, self.idx = rutas, idx
        self.analizar_actual()

    def cargar_objetivo(self):
        ruta = filedialog.askopenfilename(
            filetypes=[("Imágenes", "*.jpg *.jpeg *.png *.bmp *.webp")])
        if not ruta:
            return
        carpeta = os.path.dirname(ruta)
        hermanos = sorted((os.path.join(carpeta, f) for f in os.listdir(carpeta)
                           if f.lower().endswith(analisis.EXTENSIONES)),
                          key=lambda p: natural(os.path.basename(p)))
        ruta_n = os.path.normpath(ruta)
        idx = next((i for i, p in enumerate(hermanos) if os.path.normpath(p) == ruta_n), 0)
        self._set_lista(hermanos or [ruta], idx)

    def cargar_lote(self, etiqueta):
        carpeta = os.path.join(analisis.DATASET_GENERO, etiqueta)
        if not os.path.isdir(carpeta):
            return messagebox.showinfo(
                "Lote no encontrado",
                f"Crea la carpeta:\n{carpeta}\ny coloca allí tus fotos de {etiqueta}s.")
        rutas = sorted((os.path.join(carpeta, f) for f in os.listdir(carpeta)
                        if f.lower().endswith(analisis.EXTENSIONES)),
                       key=lambda p: natural(os.path.basename(p)))
        if not rutas:
            return messagebox.showinfo("Lote vacío", f"No hay imágenes en:\n{carpeta}")
        self._set_lista(rutas)

    def mover(self, d):
        if not self.lista:
            return messagebox.showinfo("Sin lista", "Carga primero un objetivo o un lote.")
        self.idx = (self.idx + d) % len(self.lista)
        self.analizar_actual()

    def azar(self):
        if not self.lista:
            return messagebox.showinfo("Sin lista", "Carga primero un objetivo o un lote.")
        self.idx = random.randrange(len(self.lista))
        self.analizar_actual()

    def sensor_optico(self):
        cam = cv2.VideoCapture(0, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(0)
        if not cam.isOpened():
            return messagebox.showerror("Sensor óptico", "No se pudo abrir la cámara.")
        ventana, frame = "Sensor optico", None
        escala, n, genero_txt = 0.5, 0, ""  # se procesa a media resolucion para ir fluido
        while True:
            ok, f = cam.read()
            if not ok:
                break
            vista = f.copy()
            try:
                chico = cv2.resize(f, (0, 0), fx=escala, fy=escala)
                vivos = analisis.analizar_vivo(chico, self.m_genero, con_genero=(n % 6 == 0))
                for i, (caja, lm, texto) in enumerate(vivos):
                    if i == 0 and texto:
                        genero_txt = texto
                    caja2, lm2 = analisis.escalar(caja, lm, 1 / escala)
                    analisis.dibujar_hud(vista, caja2, lm2, genero_txt if i == 0 else "")
                if not vivos:
                    genero_txt = ""
            except Exception:
                pass
            n += 1
            cv2.putText(vista, "ESPACIO: capturar   Q: cancelar", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (102, 255, 0), 2)
            cv2.imshow(ventana, vista)
            k = cv2.waitKey(1) & 0xFF
            if k == 32:
                frame = f
                break
            if k in (ord("q"), 27) or cv2.getWindowProperty(ventana, cv2.WND_PROP_VISIBLE) < 1:
                break
        cam.release()
        cv2.destroyAllWindows()
        if frame is not None:
            os.makedirs(os.path.join(BASE, "resultados"), exist_ok=True)
            ruta = os.path.join(BASE, "resultados",
                                f"captura_{datetime.now():%Y%m%d_%H%M%S}.jpg")
            cv2.imwrite(ruta, frame)
            self._set_lista([ruta])

    # ------------------------------------------------------------ analisis
    def analizar_actual(self):
        if not self.lista:
            return
        self.ruta = self.lista[self.idx]
        nombre = os.path.basename(self.ruta)
        self.var_archivo.set(nombre)
        self.var_obj.set(f">> OBJETIVO: {nombre.upper()}")
        self.var_contador.set(f"[ {self.idx + 1} / {len(self.lista)} ]")
        img = analisis.leer_imagen(self.ruta)
        if img is None:
            self.resultado = None
            self._pintar(None)
            return messagebox.showerror("Error", f"No se pudo leer:\n{self.ruta}")
        self.config(cursor="watch")
        self.update_idletasks()
        try:
            if self.var_edad.get() and analisis.ESTADO_DEEPFACE["ok"] is None:
                self.var_estado.set("[ CARGANDO DEEPFACE (la 1ra vez descarga modelos, puede tardar) ]")
                self.update_idletasks()
            anotada, rostros = analisis.analizar(img, self.m_genero, self.m_id,
                                                 con_edad=self.var_edad.get())
        except Exception as e:
            self.config(cursor="")
            return messagebox.showerror("Error de análisis", str(e))
        self.config(cursor="")
        self._mostrar_imagen(anotada)
        self.resultado = rostros[0] if rostros else None
        self._pintar(self.resultado, len(rostros))

        # el genero real se deduce de la carpeta/nombre del archivo, si se puede
        real = analisis.etiqueta_genero(self.ruta)
        self.var_g.set(real.capitalize() if real else "")
        self.var_o.set("")
        self.var_p.set("")

    def _mostrar_imagen(self, bgr):
        h, w = bgr.shape[:2]
        k = min(VIS_W / w, VIS_H / h)
        img = cv2.resize(bgr, (max(1, int(w * k)), max(1, int(h * k))))
        self._foto = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        self.lbl_img.config(image=self._foto, text="")

    def _pintar(self, r, n=0):
        v_ojos, sw_ojos = self.v_ojos, self.sw_ojos
        v_piel, sw_piel = self.v_piel, self.sw_piel
        if r is None:
            self.v_genero.config(text="SIN OBJETIVO DETECTADO", fg=ROJO)
            self.v_nombre.config(text="—", fg=TEXTO)
            v_ojos.config(text="—")
            v_piel.config(text="—")
            sw_ojos.config(bg=PANEL)
            sw_piel.config(bg=PANEL)
            self.v_rostros.config(text="0")
            self.v_edad.config(text="—")
            return
        if r["genero"]:
            color = AZUL if r["genero"] == "hombre" else ROSA
            self.v_genero.config(
                text=f"{r['genero'].upper()} [{r['confianza']:.1%} CONFIANZA]", fg=color)
        else:
            self.v_genero.config(text="MODELO SIN ENTRENAR (usa ENTRENAR CLASIFICADOR ML)", fg=AMBAR)
        if r["nombre"]:
            self.v_nombre.config(text=f"{r['nombre']} (dist. {r['distancia']:.2f})", fg=TEXTO)
        else:
            self.v_nombre.config(text="— (sin modelo de identidad)", fg=TENUE)
        for datos, lbl, sw in ((r["ojos"], v_ojos, sw_ojos), (r["piel"], v_piel, sw_piel)):
            if datos:
                lbl.config(text=f"{datos[0]} ({datos[1]})")
                sw.config(bg=datos[1])
            else:
                lbl.config(text="—")
                sw.config(bg=PANEL)
        self.v_rostros.config(text=str(n))
        if r.get("edad") is not None:
            self.v_edad.config(text=f"~{r['edad']} AÑOS", fg=TEXTO)
        elif not self.var_edad.get():
            self.v_edad.config(text="— (desactivada)", fg=TENUE)
        elif analisis.ESTADO_DEEPFACE["ok"] is False:
            self.v_edad.config(text="N/D (DeepFace no disponible)", fg=AMBAR)
            self.var_estado.set("[ DEEPFACE ERROR: " + analisis.ESTADO_DEEPFACE["error"][:90] + " ]")
        else:
            self.v_edad.config(text="—", fg=TEXTO)

    # ------------------------------------------------------- verificacion
    def guardar(self, aprobar=False):
        r = self.resultado
        if r is None:
            return messagebox.showinfo("Sin datos", "No hay un rostro analizado para guardar.")
        if aprobar:
            if r["genero"]:
                self.var_g.set(r["genero"].capitalize())
            if r["ojos"]:
                self.var_o.set(r["ojos"][0])
            if r["piel"]:
                self.var_p.set(r["piel"][0])
        g_real = self.var_g.get()
        if not g_real:
            return messagebox.showinfo("Falta dato", "Indica el GÉNERO REAL (o usa APROBAR).")
        g_pred = r["genero"].capitalize() if r["genero"] else "N/D"
        fila = {
            "fecha": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "archivo": os.path.basename(self.ruta or ""),
            "genero_pred": g_pred,
            "confianza": f"{r['confianza']:.3f}" if r["confianza"] is not None else "",
            "genero_real": g_real,
            "ojos_pred": r["ojos"][0] if r["ojos"] else "",
            "ojos_real": self.var_o.get(),
            "piel_pred": r["piel"][0] if r["piel"] else "",
            "piel_real": self.var_p.get(),
            "nombre_pred": r["nombre"] or "",
            "acierto_genero": "SI" if g_pred == g_real else "NO",
        }
        os.makedirs(os.path.dirname(CSV_RUTA), exist_ok=True)
        nuevo = not os.path.exists(CSV_RUTA)
        try:
            with open(CSV_RUTA, "a", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=CSV_CAMPOS)
                if nuevo:
                    w.writeheader()
                w.writerow(fila)
        except PermissionError:
            return messagebox.showerror("CSV abierto",
                                        "Cierra evaluaciones.csv (Excel) y vuelve a guardar.")
        self.actualizar_stats()
        self.var_estado.set(f"[ EVALUACIÓN GUARDADA: {fila['archivo']} ]")

    def actualizar_stats(self):
        total = aciertos = 0
        if os.path.exists(CSV_RUTA):
            try:
                with open(CSV_RUTA, newline="", encoding="utf-8-sig") as f:
                    for fila in csv.DictReader(f):
                        total += 1
                        aciertos += fila.get("acierto_genero") == "SI"
            except Exception:
                pass
        prec = f"{aciertos / total:.1%}" if total else "—"
        self.lbl_stats.config(
            text=f"EVALUACIONES: {total} | ACIERTOS (GÉNERO): {aciertos} | PRECISIÓN: {prec}")

    def abrir_csv(self):
        if not os.path.exists(CSV_RUTA):
            return messagebox.showinfo("CSV", "Aún no hay evaluaciones guardadas.")
        try:
            os.startfile(CSV_RUTA)  # solo Windows
        except Exception:
            messagebox.showinfo("CSV", f"Archivo en:\n{CSV_RUTA}")

    # ------------------------------------------------------- entrenamiento
    def entrenar(self):
        if not os.path.isdir(analisis.DATASET_GENERO):
            return messagebox.showinfo(
                "Dataset no encontrado",
                "Crea estas carpetas y coloca tus fotos:\n\n"
                f"{os.path.join(analisis.DATASET_GENERO, 'hombre')}\n"
                f"{os.path.join(analisis.DATASET_GENERO, 'mujer')}")
        self.var_estado.set("[ ENTRENANDO CLASIFICADOR ML... ]")

        def tarea():
            try:
                info = analisis.entrenar_genero(log=lambda m: self.cola.put(("log", m)))
                self.cola.put(("fin", info))
            except Exception as e:
                self.cola.put(("error", str(e)))

        threading.Thread(target=tarea, daemon=True).start()

    def _sondear(self):
        try:
            while True:
                tipo, dato = self.cola.get_nowait()
                if tipo == "log":
                    self.var_estado.set(f"[ ENTRENANDO: {dato} ]")
                elif tipo == "error":
                    self._estado_inicial()
                    messagebox.showerror("Entrenamiento", dato)
                elif tipo == "fin":
                    self.m_genero = analisis.cargar_genero()
                    self._estado_inicial()
                    p = dato["precision_cv"]
                    messagebox.showinfo(
                        "Entrenamiento completo",
                        f"Hombres: {dato['hombres']}   Mujeres: {dato['mujeres']}\n"
                        f"Imágenes omitidas: {dato['omitidas']}\n"
                        + (f"Precisión (validación cruzada): {p:.1%}" if p is not None
                           else "Pocas fotos para validación cruzada.")
                        + "\n\nModelo guardado.")
                    self.analizar_actual()
        except queue.Empty:
            pass
        self.after(150, self._sondear)


if __name__ == "__main__":
    App().mainloop()