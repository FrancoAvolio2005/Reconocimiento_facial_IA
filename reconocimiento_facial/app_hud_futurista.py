import csv
import os
import queue
import random
import re
import threading
import time
from datetime import datetime
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
import customtkinter as ctk
from PIL import Image, ImageTk

import analisis

BASE = analisis.BASE
CSV_RUTA = os.path.join(BASE, "resultados", "evaluaciones.csv")
CSV_CAMPOS = [
    "fecha", "archivo", "genero_pred", "confianza", "genero_real",
    "ojos_pred", "ojos_real", "piel_pred", "piel_real", "nombre_pred",
    "acierto_genero"
]

BG_DARK = "#050811"
CARD_BG = "#0b1221"
CARD_BORDER = "#162642"
NEON_CYAN = "#00f0ff"
NEON_GREEN = "#00ff9d"
NEON_PINK = "#ff3b9a"
NEON_AMBER = "#ffb800"
NEON_RED = "#ff385c"
TEXT_MAIN = "#e6f1ff"
TEXT_DIM = "#6e85a8"

FONT_MONO = "Consolas"
VIS_W, VIS_H = 680, 470


def natural(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s.lower())]


class CyberHUDApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        ctk.set_appearance_mode("dark")

        self.title("AEGIS // BIOMETRIC TELEMETRY & FACE HUD")
        self.geometry("1280x780")
        self.minsize(1140, 720)
        self.configure(fg_color=BG_DARK)

        self.m_genero = analisis.cargar_genero()
        self.m_id = analisis.cargar_identidad()
        self.lista, self.idx, self.ruta, self.resultado = [], 0, None, None
        self.cola = queue.Queue()
        self._foto = None

        # Estado de cámara en vivo dentro del HUD
        self.cam = None
        self.cam_activa = False
        self.cam_frame_n = 0
        self.cam_genero_txt = ""
        self.ultimo_frame_bgr = None

        self.var_estado = tk.StringVar()
        self.var_obj = tk.StringVar(value="TARGET // STAND BY")
        self.var_contador = tk.StringVar(value="00 / 00")
        self.var_archivo = tk.StringVar(value="NO_FILE_LOADED")
        self.var_g = tk.StringVar(value="")
        self.var_o = tk.StringVar(value="")
        self.var_p = tk.StringVar(value="")
        self.var_edad = tk.BooleanVar(value=False)

        # Variables reactivas para Biometric Telemetry
        self.var_t_genero = tk.StringVar(value="—")
        self.var_t_nombre = tk.StringVar(value="—")
        self.var_t_ojos = tk.StringVar(value="—")
        self.var_t_piel = tk.StringVar(value="—")
        self.var_t_edad = tk.StringVar(value="—")
        self.var_t_rostros = tk.StringVar(value="—")

        self._construir_ui()
        self._estado_inicial()
        self.actualizar_stats()
        self._reloj()
        self._sondear()
        self.protocol("WM_DELETE_WINDOW", self._cerrar)

    def _cerrar(self):
        self._detener_camara()
        self.destroy()

    # ------------------------------------------------------------------ UI
    def _tarjeta(self, padre, titulo, acento=NEON_CYAN):
        card = ctk.CTkFrame(
            padre,
            fg_color=CARD_BG,
            border_color=CARD_BORDER,
            border_width=1,
            corner_radius=12,
        )
        header = ctk.CTkFrame(card, fg_color="transparent", height=28)
        header.pack(fill="x", padx=12, pady=(8, 4))

        ctk.CTkFrame(header, width=4, height=14, fg_color=acento, corner_radius=2).pack(
            side="left", padx=(0, 8)
        )
        ctk.CTkLabel(
            header,
            text=titulo.upper(),
            font=(FONT_MONO, 11, "bold"),
            text_color=acento,
        ).pack(side="left")
        return card

    def _btn(self, padre, texto, cmd, color=NEON_CYAN, ancho=None):
        kwargs = dict(
            text=texto,
            command=cmd,
            fg_color="#0e1c33",
            hover_color=color,
            text_color=color,
            border_color=color,
            border_width=1,
            corner_radius=8,
            font=(FONT_MONO, 10, "bold"),
            height=30,
        )
        if ancho:
            kwargs["width"] = ancho
        btn = ctk.CTkButton(padre, **kwargs)
        btn.bind("<Enter>", lambda e, b=btn: b.configure(text_color="#050811"), add="+")
        btn.bind("<Leave>", lambda e, b=btn, c=color: b.configure(text_color=c), add="+")
        return btn

    def _construir_ui(self):
        top = ctk.CTkFrame(
            self, fg_color=CARD_BG, border_color=CARD_BORDER, border_width=1, corner_radius=10
        )
        top.pack(fill="x", padx=12, pady=(12, 8))

        self.dot_estado = ctk.CTkLabel(
            top, text="●", font=(FONT_MONO, 14), text_color=NEON_GREEN, width=20
        )
        self.dot_estado.pack(side="left", padx=(12, 2), pady=6)

        ctk.CTkLabel(
            top,
            textvariable=self.var_estado,
            font=(FONT_MONO, 11, "bold"),
            text_color=TEXT_MAIN,
        ).pack(side="left", padx=4, pady=6)

        self.lbl_reloj = ctk.CTkLabel(
            top, text="00:00:00", font=(FONT_MONO, 11, "bold"), text_color=NEON_CYAN
        )
        self.lbl_reloj.pack(side="right", padx=14, pady=6)

        grid = ctk.CTkFrame(self, fg_color="transparent")
        grid.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        grid.columnconfigure(0, weight=3)
        grid.columnconfigure(1, weight=2)
        grid.rowconfigure(0, weight=1)

        left = self._tarjeta(grid, "Optical Feed // Target Viewport", NEON_CYAN)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        meta_bar = ctk.CTkFrame(left, fg_color="transparent")
        meta_bar.pack(fill="x", padx=12, pady=(0, 4))
        ctk.CTkLabel(
            meta_bar,
            textvariable=self.var_obj,
            font=(FONT_MONO, 11, "bold"),
            text_color=NEON_GREEN,
        ).pack(side="left")
        ctk.CTkLabel(
            meta_bar,
            textvariable=self.var_contador,
            font=(FONT_MONO, 10),
            text_color=TEXT_DIM,
        ).pack(side="right")

        viewport_box = ctk.CTkFrame(
            left,
            fg_color="#03060c",
            border_color="#1d3557",
            border_width=1,
            corner_radius=10,
            width=VIS_W,
            height=VIS_H,
        )
        viewport_box.pack_propagate(False)
        viewport_box.pack(padx=12, pady=4, fill="both", expand=True)

        self.lbl_img = tk.Label(
            viewport_box,
            bg="#03060c",
            fg=TEXT_DIM,
            font=(FONT_MONO, 10),
            text="[ SIN SEÑAL DE IMAGEN — CARGA UN OBJETIVO O ACTIVA EL SENSOR ]",
        )
        self.lbl_img.pack(expand=True, fill="both")

        nav = ctk.CTkFrame(left, fg_color="transparent")
        nav.pack(fill="x", padx=12, pady=(8, 4))

        ctk.CTkLabel(nav, text="FILE:", font=(FONT_MONO, 10), text_color=TEXT_DIM).pack(
            side="left", padx=(0, 6)
        )
        ctk.CTkEntry(
            nav,
            textvariable=self.var_archivo,
            state="readonly",
            width=210,
            height=28,
            fg_color="#070d19",
            border_color=CARD_BORDER,
            text_color=TEXT_MAIN,
            font=(FONT_MONO, 10),
        ).pack(side="left", padx=(0, 8))

        self._btn(nav, "◄ PREV", lambda: self.mover(-1), NEON_CYAN, 74).pack(side="left", padx=2)
        self._btn(nav, "NEXT ►", lambda: self.mover(1), NEON_CYAN, 74).pack(side="left", padx=2)
        self._btn(nav, "RANDOM", self.azar, NEON_AMBER, 80).pack(side="left", padx=2)

        act = ctk.CTkFrame(left, fg_color="transparent")
        act.pack(fill="x", padx=12, pady=(4, 12))

        self._btn(act, "CARGAR OBJETIVO", self.cargar_objetivo, NEON_GREEN, 138).pack(
            side="left", padx=2
        )
        self.btn_cam = self._btn(act, "SENSOR ÓPTICO", self.toggle_camara, NEON_CYAN, 130)
        self.btn_cam.pack(side="left", padx=2)
        self.btn_cap = self._btn(act, "CAPTURAR", self.capturar_camara, NEON_GREEN, 95)
        self.btn_cap.pack(side="left", padx=2)

        self._btn(act, "HOMBRES", lambda: self.cargar_lote("hombre"), NEON_CYAN, 88).pack(
            side="left", padx=(8, 2)
        )
        self._btn(act, "MUJERES", lambda: self.cargar_lote("mujer"), NEON_PINK, 88).pack(
            side="left", padx=2
        )

        right = ctk.CTkFrame(grid, fg_color="transparent")
        right.grid(row=0, column=1, sticky="nsew")

        tel = self._tarjeta(right, "Biometric Telemetry", NEON_GREEN)
        tel.pack(fill="x", pady=(0, 8))

        tel_grid = ctk.CTkFrame(tel, fg_color="transparent")
        tel_grid.pack(fill="x", padx=12, pady=(2, 6))

        self.v_genero = self._fila_tel(tel_grid, 0, "GÉNERO:", self.var_t_genero)
        self.v_nombre = self._fila_tel(tel_grid, 1, "IDENTIDAD:", self.var_t_nombre)
        self.v_ojos, self.sw_ojos = self._fila_tel(
            tel_grid, 2, "TONO OCULAR:", self.var_t_ojos, swatch=True
        )
        self.v_piel, self.sw_piel = self._fila_tel(
            tel_grid, 3, "CROMÁTICA PIEL:", self.var_t_piel, swatch=True
        )
        self.v_edad = self._fila_tel(tel_grid, 4, "EDAD ESTIMADA:", self.var_t_edad)
        self.v_rostros = self._fila_tel(tel_grid, 5, "ROSTROS:", self.var_t_rostros)

        self.barra_conf = ctk.CTkProgressBar(
            tel, height=8, corner_radius=4, fg_color="#070d19", progress_color=NEON_CYAN
        )
        self.barra_conf.set(0)
        self.barra_conf.pack(fill="x", padx=12, pady=(2, 6))

        ctk.CTkCheckBox(
            tel,
            text="Estimar edad con DeepFace (más lento)",
            variable=self.var_edad,
            font=(FONT_MONO, 10),
            text_color=TEXT_DIM,
            fg_color=NEON_GREEN,
            hover_color=NEON_GREEN,
            border_color=TEXT_DIM,
        ).pack(anchor="w", padx=12, pady=(0, 10))

        ver = self._tarjeta(right, "Operator Verification // Ground Truth", NEON_AMBER)
        ver.pack(fill="x", pady=(0, 8))

        ver_btns = ctk.CTkFrame(ver, fg_color="transparent")
        ver_btns.pack(fill="x", padx=12, pady=(2, 6))
        self._btn(ver_btns, "✔ APROBAR", lambda: self.guardar(True), NEON_GREEN, 130).pack(
            side="left", padx=(0, 6)
        )
        self._btn(ver_btns, "GUARDAR REGISTRO", lambda: self.guardar(False), NEON_AMBER, 165).pack(
            side="left"
        )

        combos = ctk.CTkFrame(ver, fg_color="transparent")
        combos.pack(fill="x", padx=12, pady=(0, 10))
        combos.columnconfigure(1, weight=1)

        for idx, (etq, var, opciones) in enumerate([
            ("GÉNERO REAL:", self.var_g, ["Hombre", "Mujer"]),
            ("OJOS REAL:", self.var_o, analisis.NOMBRES_OJOS),
            ("PIEL REAL:", self.var_p, analisis.NOMBRES_PIEL),
        ]):
            ctk.CTkLabel(combos, text=etq, font=(FONT_MONO, 10), text_color=TEXT_DIM).grid(
                row=idx, column=0, sticky="w", pady=3
            )
            cb = ctk.CTkComboBox(
                combos,
                variable=var,
                values=opciones,
                state="readonly",
                height=28,
                fg_color="#070d19",
                border_color=CARD_BORDER,
                button_color="#132238",
                button_hover_color=NEON_AMBER,
                dropdown_fg_color=CARD_BG,
                text_color=TEXT_MAIN,
                font=(FONT_MONO, 10),
            )
            cb.grid(row=idx, column=1, sticky="ew", padx=(10, 0), pady=3)

        db = self._tarjeta(right, "Dataset & Model Core", NEON_PINK)
        db.pack(fill="x")

        self.lbl_stats = ctk.CTkLabel(
            db,
            text="EVALUACIONES: 0 | ACIERTOS: 0 | PRECISIÓN: —",
            font=(FONT_MONO, 10),
            text_color=TEXT_MAIN,
        )
        self.lbl_stats.pack(anchor="w", padx=12, pady=(2, 6))

        db_btns = ctk.CTkFrame(db, fg_color="transparent")
        db_btns.pack(fill="x", padx=12, pady=(0, 10))
        self._btn(db_btns, "ABRIR CSV", self.abrir_csv, NEON_CYAN, 110).pack(
            side="left", padx=(0, 6)
        )
        self._btn(db_btns, "ENTRENAR CLASIFICADOR ML", self.entrenar, NEON_PINK, 210).pack(
            side="left"
        )

    def _fila_tel(self, grid, fila, etiqueta, var_texto, swatch=False):
        grid.columnconfigure(0, minsize=125)
        grid.columnconfigure(1, minsize=24)
        grid.columnconfigure(2, weight=1, minsize=180)

        tk.Label(
            grid, text=etiqueta, font=(FONT_MONO, 10),
            fg=TEXT_DIM, bg=CARD_BG, anchor="w"
        ).grid(row=fila, column=0, sticky="w", pady=2)

        sw = None
        if swatch:
            sw = tk.Frame(
                grid, width=16, height=16, bg=CARD_BG,
                highlightbackground=TEXT_DIM, highlightthickness=1
            )
            sw.grid(row=fila, column=1, padx=(4, 4), pady=2, sticky="w")

        lbl = tk.Label(
            grid, textvariable=var_texto, font=(FONT_MONO, 10, "bold"),
            fg=TEXT_MAIN, bg=CARD_BG, anchor="w", justify="left", width=24
        )
        lbl.grid(
            row=fila, column=2, sticky="w",
            padx=(4 if swatch else 8, 4), pady=2
        )
        return (lbl, sw) if swatch else lbl

    def _set_lbl(self, lbl, var_texto, texto, color=TEXT_MAIN):
        var_texto.set(str(texto))
        lbl.config(fg=color)

    # ------------------------------------------------------------ estados
    def _estado_inicial(self):
        if self.m_genero is None:
            self.var_estado.set("SYS ONLINE // GENDER MODEL UNTRAINED")
            self.dot_estado.configure(text_color=NEON_AMBER)
        else:
            self.var_estado.set("SYS ONLINE // BIOMETRIC PROTOCOL READY")
            self.dot_estado.configure(text_color=NEON_GREEN)

    def _reloj(self):
        self.lbl_reloj.configure(text=time.strftime("%H:%M:%S"))
        self.after(1000, self._reloj)

    # ------------------------------------------------------------- carga
    def _set_lista(self, rutas, idx=0):
        self._detener_camara()
        self.lista, self.idx = rutas, idx
        self.analizar_actual()

    def cargar_objetivo(self):
        ruta = filedialog.askopenfilename(
            filetypes=[("Imágenes", "*.jpg *.jpeg *.png *.bmp *.webp")]
        )
        if not ruta:
            return
        carpeta = os.path.dirname(ruta)
        hermanos = sorted(
            (
                os.path.join(carpeta, f)
                for f in os.listdir(carpeta)
                if f.lower().endswith(analisis.EXTENSIONES)
            ),
            key=lambda p: natural(os.path.basename(p)),
        )
        ruta_n = os.path.normpath(ruta)
        idx = next((i for i, p in enumerate(hermanos) if os.path.normpath(p) == ruta_n), 0)
        self._set_lista(hermanos or [ruta], idx)

    def cargar_lote(self, etiqueta):
        carpeta = os.path.join(analisis.DATASET_GENERO, etiqueta)
        if not os.path.isdir(carpeta):
            return messagebox.showinfo(
                "Lote no encontrado",
                f"Crea la carpeta:\n{carpeta}\ny coloca allí tus fotos de {etiqueta}s.",
            )
        rutas = sorted(
            (
                os.path.join(carpeta, f)
                for f in os.listdir(carpeta)
                if f.lower().endswith(analisis.EXTENSIONES)
            ),
            key=lambda p: natural(os.path.basename(p)),
        )
        if not rutas:
            return messagebox.showinfo("Lote vacío", f"No hay imágenes en:\n{carpeta}")
        self._set_lista(rutas)

    def mover(self, d):
        if not self.lista:
            return messagebox.showinfo("Sin lista", "Carga primero un objetivo o un lote.")
        self._detener_camara()
        self.idx = (self.idx + d) % len(self.lista)
        self.analizar_actual()

    def azar(self):
        if not self.lista:
            return messagebox.showinfo("Sin lista", "Carga primero un objetivo o un lote.")
        self._detener_camara()
        self.idx = random.randrange(len(self.lista))
        self.analizar_actual()

    # ---------------------------------------------------------- cámara HUD
    def _abrir_camara_disponible(self):
        for idx in (0, 1, 2):
            cam = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(idx)
            if cam.isOpened():
                ok, frame = cam.read()
                if ok and frame is not None:
                    return cam
            cam.release()
        return None

    def toggle_camara(self):
        if self.cam_activa:
            self._detener_camara()
            self._estado_inicial()
            return

        cam = self._abrir_camara_disponible()
        if cam is None:
            return messagebox.showerror(
                "Sensor óptico",
                "No se detectó ninguna cámara disponible o está siendo usada por otra aplicación.",
            )

        self.cam = cam
        self.cam_activa = True
        self.cam_frame_n = 0
        self.cam_genero_txt = ""
        self.var_obj.set("TARGET // LIVE OPTICAL SENSOR")
        self.var_contador.set("STREAM")
        self.var_estado.set("OPTICAL SENSOR LIVE // PRESS CAPTURAR TO SNAP")
        self.dot_estado.configure(text_color=NEON_CYAN)
        self.btn_cam.configure(text="DETENER CAM")
        self._loop_camara()

    def _detener_camara(self):
        self.cam_activa = False
        if self.cam is not None:
            try:
                self.cam.release()
            except Exception:
                pass
            self.cam = None
        if hasattr(self, "btn_cam"):
            self.btn_cam.configure(text="SENSOR ÓPTICO")

    def _loop_camara(self):
        if not self.cam_activa or self.cam is None:
            return
        ok, frame = self.cam.read()
        if ok and frame is not None:
            self.ultimo_frame_bgr = frame.copy()
            vista = frame.copy()
            escala = 0.5
            try:
                chico = cv2.resize(frame, (0, 0), fx=escala, fy=escala)
                calc_full = (self.cam_frame_n % 12 == 0)
                vivos = analisis.analizar_vivo(
                    chico, self.m_genero, con_genero=(self.cam_frame_n % 6 == 0)
                )
                for i, (caja, lm, texto) in enumerate(vivos):
                    if i == 0 and texto:
                        self.cam_genero_txt = texto
                    caja2, lm2 = analisis.escalar(caja, lm, 1 / escala)
                    analisis.dibujar_hud(vista, caja2, lm2, self.cam_genero_txt if i == 0 else "")

                    if i == 0 and calc_full:
                        gen_pred = conf_pred = None
                        if self.m_genero is not None:
                            rgb_c = cv2.cvtColor(chico, cv2.COLOR_BGR2RGB)
                            encs = analisis.face_recognition.face_encodings(rgb_c, [caja])
                            if encs:
                                gen_pred, conf_pred = analisis.predecir_genero(
                                    self.m_genero, encs[0]
                                )
                        self.resultado = {
                            "caja": caja2,
                            "genero": gen_pred,
                            "confianza": conf_pred,
                            "nombre": None,
                            "distancia": None,
                            "ojos": analisis.color_ojos(frame, lm2),
                            "piel": analisis.tono_piel(frame, lm2, caja2),
                            "edad": None,
                        }
                        self._pintar(self.resultado, len(vivos))

                if not vivos:
                    self.cam_genero_txt = ""
                    if calc_full:
                        self.resultado = None
                        self._pintar(None, 0)
            except Exception:
                pass
            self.cam_frame_n += 1
            self._mostrar_imagen(vista)

        self.after(25, self._loop_camara)

    def capturar_camara(self):
        if not self.cam_activa or self.ultimo_frame_bgr is None:
            return messagebox.showinfo("Cámara", "Activa primero el SENSOR ÓPTICO.")
        frame = self.ultimo_frame_bgr.copy()
        self._detener_camara()
        os.makedirs(os.path.join(BASE, "resultados"), exist_ok=True)
        ruta = os.path.join(
            BASE, "resultados", f"captura_{datetime.now():%Y%m%d_%H%M%S}.jpg"
        )
        cv2.imwrite(ruta, frame)
        self._set_lista([ruta])

    # ---------------------------------------------------------- análisis
    def analizar_actual(self):
        if not self.lista:
            return
        self.ruta = self.lista[self.idx]
        nombre = os.path.basename(self.ruta)
        self.var_archivo.set(nombre)
        self.var_obj.set(f"TARGET // {nombre.upper()}")
        self.var_contador.set(f"{self.idx + 1:02d} / {len(self.lista):02d}")

        img = analisis.leer_imagen(self.ruta)
        if img is None:
            self.resultado = None
            self._pintar(None)
            return messagebox.showerror("Error", f"No se pudo leer:\n{self.ruta}")

        self.configure(cursor="watch")
        self.update_idletasks()
        try:
            if self.var_edad.get() and analisis.ESTADO_DEEPFACE["ok"] is None:
                self.var_estado.set("LOADING DEEPFACE WEIGHTS...")
                self.update_idletasks()
            anotada, rostros = analisis.analizar(
                img, self.m_genero, self.m_id, con_edad=self.var_edad.get()
            )
        except Exception as e:
            self.configure(cursor="")
            return messagebox.showerror("Error de análisis", str(e))

        self.configure(cursor="")
        self._mostrar_imagen(anotada)
        self.resultado = rostros[0] if rostros else None
        self._pintar(self.resultado, len(rostros))

        real = analisis.etiqueta_genero(self.ruta)
        self.var_g.set(real.capitalize() if real else "")
        self.var_o.set("")
        self.var_p.set("")
        self._estado_inicial()

    def _mostrar_imagen(self, bgr):
        h, w = bgr.shape[:2]
        anc = max(200, self.lbl_img.winfo_width() or VIS_W)
        alt = max(200, self.lbl_img.winfo_height() or VIS_H)
        k = min(anc / max(1, w), alt / max(1, h))
        img = cv2.resize(bgr, (max(1, int(w * k)), max(1, int(h * k))))
        self._foto = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        self.lbl_img.configure(image=self._foto, text="")

    def _pintar(self, r, n=0):
        v_ojos, sw_ojos = self.v_ojos
        v_piel, sw_piel = self.v_piel
        self.barra_conf.set(0)

        if r is None:
            self._set_lbl(self.v_genero, self.var_t_genero, "NO TARGET DETECTED", NEON_RED)
            self._set_lbl(self.v_nombre, self.var_t_nombre, "—", TEXT_DIM)
            self._set_lbl(v_ojos, self.var_t_ojos, "—", TEXT_DIM)
            self._set_lbl(v_piel, self.var_t_piel, "—", TEXT_DIM)
            sw_ojos.config(bg=CARD_BG)
            sw_piel.config(bg=CARD_BG)
            self._set_lbl(self.v_rostros, self.var_t_rostros, "0", TEXT_MAIN)
            self._set_lbl(self.v_edad, self.var_t_edad, "—", TEXT_DIM)
            return

        if r.get("genero"):
            es_h = r["genero"] == "hombre"
            color = NEON_CYAN if es_h else NEON_PINK
            conf = float(r.get("confianza") or 0.0)
            self._set_lbl(
                self.v_genero, self.var_t_genero,
                f"{r['genero'].upper()} ({conf:.1%})", color
            )
            self.barra_conf.configure(progress_color=color)
            self.barra_conf.set(max(0.0, min(1.0, conf)))
        else:
            self._set_lbl(self.v_genero, self.var_t_genero, "SIN ENTRENAR", NEON_AMBER)

        if r.get("nombre"):
            dist = r.get("distancia")
            txt_id = f"{r['nombre']} [d={dist:.2f}]" if dist is not None else str(r["nombre"])
            self._set_lbl(self.v_nombre, self.var_t_nombre, txt_id, TEXT_MAIN)
        else:
            self._set_lbl(self.v_nombre, self.var_t_nombre, "— (sin modelo ID)", TEXT_DIM)

        for datos, lbl, var_t, sw in (
            (r.get("ojos"), v_ojos, self.var_t_ojos, sw_ojos),
            (r.get("piel"), v_piel, self.var_t_piel, sw_piel),
        ):
            if datos:
                self._set_lbl(lbl, var_t, f"{datos[0]} · {datos[1]}", TEXT_MAIN)
                sw.config(bg=datos[1])
            else:
                self._set_lbl(lbl, var_t, "—", TEXT_DIM)
                sw.config(bg=CARD_BG)

        self._set_lbl(self.v_rostros, self.var_t_rostros, str(n), TEXT_MAIN)

        if r.get("edad") is not None:
            self._set_lbl(self.v_edad, self.var_t_edad, f"~{r['edad']} YRS", NEON_GREEN)
        elif not self.var_edad.get():
            self._set_lbl(self.v_edad, self.var_t_edad, "OFF", TEXT_DIM)
        elif analisis.ESTADO_DEEPFACE["ok"] is False:
            self._set_lbl(self.v_edad, self.var_t_edad, "N/A", NEON_AMBER)
        else:
            self._set_lbl(self.v_edad, self.var_t_edad, "—", TEXT_DIM)

    # ------------------------------------------------------ verificación
    def guardar(self, aprobar=False):
        r = self.resultado
        if r is None:
            return messagebox.showinfo("Sin datos", "No hay un rostro analizado para guardar.")
        if aprobar:
            if r.get("genero"):
                self.var_g.set(r["genero"].capitalize())
            if r.get("ojos"):
                self.var_o.set(r["ojos"][0])
            if r.get("piel"):
                self.var_p.set(r["piel"][0])

        g_real = self.var_g.get()
        if not g_real:
            return messagebox.showinfo("Falta dato", "Indica el GÉNERO REAL (o usa APROBAR).")

        g_pred = r["genero"].capitalize() if r.get("genero") else "N/D"
        fila = {
            "fecha": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "archivo": os.path.basename(self.ruta or ""),
            "genero_pred": g_pred,
            "confianza": f"{r['confianza']:.3f}" if r.get("confianza") is not None else "",
            "genero_real": g_real,
            "ojos_pred": r["ojos"][0] if r.get("ojos") else "",
            "ojos_real": self.var_o.get(),
            "piel_pred": r["piel"][0] if r.get("piel") else "",
            "piel_real": self.var_p.get(),
            "nombre_pred": r.get("nombre") or "",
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
            return messagebox.showerror(
                "CSV abierto", "Cierra evaluaciones.csv (Excel) y vuelve a guardar."
            )

        self.actualizar_stats()
        self.var_estado.set(f"RECORD SAVED // {fila['archivo']}")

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
        self.lbl_stats.configure(
            text=f"EVALUACIONES: {total}  |  ACIERTOS: {aciertos}  |  PRECISIÓN: {prec}"
        )

    def abrir_csv(self):
        if not os.path.exists(CSV_RUTA):
            return messagebox.showinfo("CSV", "Aún no hay evaluaciones guardadas.")
        try:
            os.startfile(CSV_RUTA)
        except Exception:
            messagebox.showinfo("CSV", f"Archivo en:\n{CSV_RUTA}")

    # ----------------------------------------------------- entrenamiento
    def entrenar(self):
        if not os.path.isdir(analisis.DATASET_GENERO):
            return messagebox.showinfo(
                "Dataset no encontrado",
                "Crea estas carpetas y coloca tus fotos:\n\n"
                f"{os.path.join(analisis.DATASET_GENERO, 'hombre')}\n"
                f"{os.path.join(analisis.DATASET_GENERO, 'mujer')}",
            )
        self.var_estado.set("TRAINING ML CLASSIFIER...")
        self.dot_estado.configure(text_color=NEON_PINK)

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
                    self.var_estado.set(f"TRAINING // {dato.upper()}")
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
                        + (
                            f"Precisión (validación cruzada): {p:.1%}"
                            if p is not None
                            else "Pocas fotos para validación cruzada."
                        )
                        + "\n\nModelo guardado.",
                    )
                    self.analizar_actual()
        except queue.Empty:
            pass
        self.after(150, self._sondear)


if __name__ == "__main__":
    CyberHUDApp().mainloop()