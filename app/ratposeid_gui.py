"""RatPoseID: interfaz (en español, inglés o portugués) para clasificar la conducta de ratas en videos filmados desde arriba
(desplazamiento, acicalamiento, inmovilidad, levantamiento y descanso) y medir la distancia recorrida.

Programa de escritorio (tkinter) que aplica el motor de engine/analyze.py a los videos escogidos.
Se empaqueta para Windows, macOS y Ubuntu con PyInstaller (.github/workflows/build.yml).
Uso de desarrollo: python ratposeid_gui.py [--files a.mp4 b.mp4] [--out carpeta]
"""
import os, sys, json, threading, queue, time, traceback, subprocess, argparse, webbrowser
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

APP_NAME = "RatPoseID"
VERSION = "0.1.0"
RELEASE_DATE = "2026-12-17"
AUTHOR = "Marcelo Araya-Salas"
WEBSITE, GITHUB, RESEARCH = "https://marce10.github.io/RatPoseID/", "https://github.com/maRce10/RatPoseID", "https://marce10.github.io/rat_behavior_classification/"
if getattr(sys, "frozen", False):                       # PyInstaller
    BASE = getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
else:
    BASE = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(BASE, "..", "engine"))   # development
sys.path.insert(0, BASE)
if getattr(sys, "frozen", False) and sys.platform == "darwin":
    # in the macOS app bundle OpenCV's loader looks for its binary in Resources/cv2 while PyInstaller puts it in Frameworks/cv2
    # ("recursion is detected during loading of cv2"): load the binary module directly
    import glob, importlib.util
    for _so in glob.glob(os.path.join(BASE, "cv2", "cv2*.so")) + glob.glob(os.path.join(BASE, "..", "Resources", "cv2", "cv2*.so")):
        _spec = importlib.util.spec_from_file_location("cv2", _so); _m = importlib.util.module_from_spec(_spec)
        sys.modules["cv2"] = _m; _spec.loader.exec_module(_m); break
import faulthandler
if sys.stderr is not None: faulthandler.enable()     # a crash inside a library prints where it happened
import i18n
from i18n import tr, LANGS
TABLE_FORMATS = {"Excel (.xlsx)": "xlsx", "CSV (.csv)": "csv"}
MODEL_DIR = os.environ.get("RATPOSEID_MODELS") or os.path.join(BASE, "models")
VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv", ".m4v", ".mpg", ".mpeg", ".wmv")   # = analyze.VIDEO_EXT


def settings_file():
    if sys.platform.startswith("win"): d = os.environ.get("APPDATA") or os.path.expanduser("~")
    elif sys.platform == "darwin": d = os.path.expanduser("~/Library/Application Support")
    else: d = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
    return os.path.join(d, APP_NAME, "settings.json")


def load_settings():
    try:
        with open(settings_file(), encoding="utf-8") as fh: return json.load(fh)
    except Exception:
        return {}


def save_settings(**kw):
    s = load_settings(); s.update(kw)
    try:
        os.makedirs(os.path.dirname(settings_file()), exist_ok=True)
        with open(settings_file(), "w", encoding="utf-8") as fh: json.dump(s, fh)
    except OSError:
        pass


def first_frame(path, at_s=1.0):
    """a frame of the video (RGB), at the size the program analyzes it is irrelevant: calibration uses the video's own pixels"""
    import cv2
    c = cv2.VideoCapture(path); c.set(cv2.CAP_PROP_POS_MSEC, at_s * 1000); ok, fr = c.read()
    if not ok: c.set(cv2.CAP_PROP_POS_FRAMES, 0); ok, fr = c.read()
    c.release()
    return cv2.cvtColor(fr, cv2.COLOR_BGR2RGB) if ok else None


def make_calibration(mode, pts, length=None, width=None, height=None, video=""):
    """calibration dict, as tools/calibrate.py of the research repository"""
    import numpy as np, cv2
    c = dict(mode=mode, points=[[float(x), float(y)] for x, y in pts], video=os.path.basename(video))
    if mode == "line":
        px = float(np.hypot(*np.subtract(pts[1], pts[0]))); c.update(length_cm=float(length), px_per_cm=px / float(length))
    else:
        H = cv2.getPerspectiveTransform(np.float32(pts), np.float32([[0, 0], [width, 0], [width, height], [0, height]]))
        c.update(width_cm=float(width), height_cm=float(height), homography=H.tolist())
    return c


class CalibrationDialog(tk.Toplevel):
    """marks a line of known length, or the four corners of the arena floor, on a frame of each video"""
    def __init__(self, master, videos, per_video, prev=None):
        super().__init__(master); self.transient(master); self.title(tr("Calibrar la distancia")); self.grab_set()
        self.videos = videos if per_video else videos[:1]; self.per_video = per_video; self.k = 0; self.result = {}
        self.mode = tk.StringVar(value=(prev or {}).get("mode", "box")); self.pts = []; self.last = None
        self.length = tk.StringVar(value=str((prev or {}).get("length_cm", 50))); self.width = tk.StringVar(value=str((prev or {}).get("width_cm", 50)))
        self.height = tk.StringVar(value=str((prev or {}).get("height_cm", 50)))
        top = ttk.Frame(self, padding=8); top.pack(fill="x")
        ttk.Radiobutton(top, text=tr("Caja: las 4 esquinas del piso de la arena"), value="box", variable=self.mode, command=self.redraw).pack(side="left")
        ttk.Radiobutton(top, text=tr("Línea de largo conocido"), value="line", variable=self.mode, command=self.redraw).pack(side="left", padx=12)
        self.sizes = ttk.Frame(self, padding=(8, 0)); self.sizes.pack(fill="x")
        self.help = ttk.Label(self, text="", wraplength=860, justify="left", padding=(8, 4)); self.help.pack(fill="x")
        self.cv = tk.Canvas(self, highlightthickness=0, cursor="crosshair"); self.cv.pack(padx=8)
        self.cv.bind("<Button-1>", self.click); self.cv.bind("<Button-3>", self.undo); self.cv.bind("<Button-2>", self.undo)
        bot = ttk.Frame(self, padding=8); bot.pack(fill="x")
        self.name_lbl = ttk.Label(bot, text=""); self.name_lbl.pack(side="left")
        ttk.Button(bot, text=tr("Cancelar"), command=self.destroy).pack(side="right")
        self.ok_btn = ttk.Button(bot, text=tr("Guardar"), command=self.save); self.ok_btn.pack(side="right", padx=6)
        if per_video:
            ttk.Button(bot, text=tr("Saltar este video"), command=self.skip).pack(side="right", padx=6)
            self.reuse_btn = ttk.Button(bot, text=tr("Usar los puntos del video anterior"), command=self.reuse); self.reuse_btn.pack(side="right", padx=6)
        ttk.Button(bot, text=tr("Borrar los puntos"), command=lambda: (self.pts.clear(), self.redraw())).pack(side="right", padx=6)
        self.bind("<Return>", lambda e: self.save()); self.bind("<Escape>", lambda e: self.destroy())
        self.load()

    def load(self):
        from PIL import Image, ImageTk
        v = self.videos[self.k]; img = first_frame(v)
        if img is None: messagebox.showerror(APP_NAME, tr("No se puede leer el video {v}.", v=os.path.basename(v)), parent=self); return self.skip()
        h, w = img.shape[:2]; sw, sh = self.winfo_screenwidth() - 80, self.winfo_screenheight() - 280
        self.f = min(1.0, sw / w, sh / h) if w > 0 else 1; self.img = ImageTk.PhotoImage(Image.fromarray(img).resize((int(w * self.f), int(h * self.f))))
        self.cv.config(width=int(w * self.f), height=int(h * self.f)); self.pts = []
        txt = os.path.basename(v) + (f"   ({self.k + 1} / {len(self.videos)})" if self.per_video else "")
        self.name_lbl.config(text=txt)
        if self.per_video: self.reuse_btn.config(state="normal" if self.last else "disabled")
        self.redraw()

    def redraw(self):
        for w in self.sizes.winfo_children(): w.destroy()
        if self.mode.get() == "box":
            ttk.Label(self.sizes, text=tr("Ancho (cm)")).pack(side="left"); ttk.Entry(self.sizes, textvariable=self.width, width=7).pack(side="left", padx=(4, 14))
            ttk.Label(self.sizes, text=tr("Alto (cm)")).pack(side="left"); ttk.Entry(self.sizes, textvariable=self.height, width=7).pack(side="left", padx=4)
            self.help.config(text=tr("Haga clic en las 4 esquinas del piso en este orden: arriba a la izquierda, arriba a la derecha, abajo a la derecha, abajo a la izquierda. Esto también corrige una cámara que no está justo encima de la arena. Clic derecho borra el último punto."))
        else:
            ttk.Label(self.sizes, text=tr("Largo (cm)")).pack(side="left"); ttk.Entry(self.sizes, textvariable=self.length, width=7).pack(side="left", padx=4)
            self.help.config(text=tr("Haga clic en los dos extremos de algo de largo conocido, a la altura del piso (por ejemplo, un lado del piso de la arena). Clic derecho borra el último punto."))
        need = 4 if self.mode.get() == "box" else 2; self.pts = self.pts[:need]
        self.cv.delete("all"); self.cv.create_image(0, 0, image=self.img, anchor="nw")
        s = [(x * self.f, y * self.f) for x, y in self.pts]
        if len(s) > 1: self.cv.create_line(*[c for p in s + (s[:1] if len(s) == 4 else []) for c in p], fill="#00e676", width=2)
        for i, (x, y) in enumerate(s):
            self.cv.create_oval(x - 5, y - 5, x + 5, y + 5, outline="#ffeb3b", width=2); self.cv.create_text(x + 10, y - 10, text=str(i + 1), fill="#ffeb3b", font=("Segoe UI", 11, "bold"))
        self.ok_btn.config(state="normal" if len(self.pts) == need else "disabled")

    def click(self, e):
        if len(self.pts) < (4 if self.mode.get() == "box" else 2): self.pts.append((e.x / self.f, e.y / self.f)); self.redraw()

    def undo(self, e=None):
        if self.pts: self.pts.pop(); self.redraw()

    def reuse(self):
        if self.last: self.mode.set(self.last[0]); self.pts = list(self.last[1]); self.redraw()

    def save(self):
        need = 4 if self.mode.get() == "box" else 2
        if len(self.pts) != need: return
        try:
            num = lambda v: float(v.get().replace(",", "."))
            if self.mode.get() == "box": a = dict(width=num(self.width), height=num(self.height)); ok = a["width"] > 0 and a["height"] > 0
            else: a = dict(length=num(self.length)); ok = a["length"] > 0
            if not ok: raise ValueError
        except ValueError:
            messagebox.showerror(APP_NAME, tr("Escriba las medidas en centímetros (números mayores que cero)."), parent=self); return
        v = self.videos[self.k]; self.result[v] = make_calibration(self.mode.get(), self.pts, video=v, **a); self.last = (self.mode.get(), list(self.pts))
        self.next()

    def skip(self):
        self.next()

    def next(self):
        self.k += 1
        if self.k >= len(self.videos): self.done = True; self.destroy()
        else: self.load()


class App(tk.Tk):
    def __init__(self, files=(), out="", lang=None):
        super().__init__()
        st = load_settings(); lang = lang or st.get("language")
        i18n.set_lang(lang if lang in LANGS else i18n.system_lang())
        self.geometry("920x840"); self.minsize(780, 680)
        try: self.icon = tk.PhotoImage(file=os.path.join(BASE, "icon.png")).subsample(8); self.iconphoto(True, self.icon)
        except tk.TclError: pass
        self.files, self.q, self.worker, self.cancel = [], queue.Queue(), None, threading.Event(); self.last_msg = ""; self.info = {}
        style = ttk.Style(self)
        if "vista" in style.theme_names(): style.theme_use("vista")
        elif "clam" in style.theme_names(): style.theme_use("clam")
        style.configure("Big.TButton", font=("Segoe UI", 12, "bold"), padding=8)
        style.configure("H.TLabelframe.Label", font=("Segoe UI", 11, "bold"))
        style.configure("Big.Horizontal.TProgressbar", background="#2e7d32", thickness=22)
        self.body = None
        self.lang_name = tk.StringVar(value=LANGS[i18n.get_lang()]); self.out = tk.StringVar(value=out)
        self.dist = tk.StringVar(value="px"); self.cal_all, self.cal_each = None, {}
        self.bin = tk.StringVar(value="1"); self.minutes = tk.StringVar(value="0"); self.fmt = tk.StringVar(value=next(iter(TABLE_FORMATS))); self.points = tk.BooleanVar(value=False); self.use_gpu = tk.BooleanVar(value=True)
        self.build(); self.add(files)
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    def set_language(self, *_):
        lang = {v: k for k, v in LANGS.items()}[self.lang_name.get()]
        if lang == i18n.get_lang() or (self.worker and self.worker.is_alive()): return
        i18n.set_lang(lang); save_settings(language=lang)
        log, can_open = self.log.get("1.0", "end").rstrip("\n"), str(self.open_btn["state"])
        self.build(); self.show_list(); self.open_btn.config(state=can_open)
        if log: self.write(log)

    def build(self):
        """create the widgets with the texts in the chosen language"""
        if self.body is not None: self.body.destroy()
        self.title(f"{APP_NAME} {VERSION}: " + tr("conducta de ratas en videos (desplazamiento, acicalamiento, inmovilidad, levantamiento, descanso) y distancia recorrida"))
        body = self.body = ttk.Frame(self); body.pack(fill="both", expand=True)
        pad = dict(padx=10, pady=5)
        top = ttk.Frame(body); top.pack(fill="x", padx=10, pady=(6, 0))
        self.lang_box = ttk.Combobox(top, textvariable=self.lang_name, values=list(LANGS.values()), state="readonly", width=12)
        self.lang_box.pack(side="right"); self.lang_box.bind("<<ComboboxSelected>>", self.set_language)
        ttk.Label(top, text="Idioma / Language / Língua").pack(side="right", padx=6)
        try: self.small_logo = tk.PhotoImage(file=os.path.join(BASE, "logo_small.png")); ttk.Label(top, image=self.small_logo).pack(side="left", padx=(2, 16))
        except tk.TclError: pass
        ttk.Button(top, text=tr("Acerca de RatPoseID"), command=self.about).pack(side="left")

        # 1. videos
        f1 = ttk.LabelFrame(body, text=tr("1. Videos (filmados desde arriba)"), style="H.TLabelframe"); f1.pack(fill="both", expand=True, **pad)
        bar = ttk.Frame(f1); bar.pack(fill="x", padx=6, pady=4)
        ttk.Button(bar, text=tr("Agregar archivos..."), command=self.add_files).pack(side="left")
        ttk.Button(bar, text=tr("Agregar carpeta..."), command=self.add_folder).pack(side="left", padx=6)
        ttk.Button(bar, text=tr("Quitar todos"), command=self.clear).pack(side="right")
        ttk.Button(bar, text=tr("Quitar seleccionados"), command=self.remove_sel).pack(side="right", padx=6)
        self.n_lbl = ttk.Label(bar, text=""); self.n_lbl.pack(side="left", padx=(16, 0))
        ff = ttk.Frame(f1); ff.pack(side="bottom", fill="x", padx=6, pady=(0, 6))
        ttk.Label(ff, text=tr("El modelo se entrenó con ratas blancas sobre un piso oscuro, filmadas desde arriba a 30 cuadros por segundo. Los videos con otra velocidad o tamaño se convierten al analizarlos; otras condiciones (ratas oscuras, piso claro, cámara inclinada) no se han probado."),
                  wraplength=840, justify="left", foreground="#555").pack(fill="x")
        lf = ttk.Frame(f1); lf.pack(fill="both", expand=True, padx=6, pady=(0, 4))
        self.lb = tk.Listbox(lf, selectmode="extended", height=6, activestyle="none")
        sb = ttk.Scrollbar(lf, command=self.lb.yview); self.lb.config(yscrollcommand=sb.set)
        self.lb.pack(side="left", fill="both", expand=True); sb.pack(side="right", fill="y")

        # 2. output
        f2 = ttk.LabelFrame(body, text=tr("2. Carpeta donde guardar los resultados"), style="H.TLabelframe"); f2.pack(fill="x", **pad)
        ttk.Entry(f2, textvariable=self.out).pack(side="left", fill="x", expand=True, padx=6, pady=6)
        ttk.Button(f2, text=tr("Escoger..."), command=self.pick_out).pack(side="right", padx=6)

        # 3. distance
        f3 = ttk.LabelFrame(body, text=tr("3. Distancia recorrida"), style="H.TLabelframe"); f3.pack(fill="x", **pad)
        g = ttk.Frame(f3); g.pack(fill="x", padx=6, pady=4)
        opts = [("En píxeles (sin calibrar)", "px", None),
                ("Arena del laboratorio que filmó los videos de entrenamiento (piso de 50 × 50 cm, misma cámara)", "lab", None),
                ("Calibrar una vez para todos los videos (misma cámara y arena)", "all", lambda: self.calibrate(False)),
                ("Calibrar cada video por aparte (la cámara cambió entre videos)", "each", lambda: self.calibrate(True))]
        for r, (txt, val, cmd) in enumerate(opts):
            ttk.Radiobutton(g, text=tr(txt), value=val, variable=self.dist, command=self.sync).grid(row=r, column=0, sticky="w")
            if cmd: ttk.Button(g, text=tr("Calibrar..."), command=cmd).grid(row=r, column=1, sticky="w", padx=8)
        self.cal_lbl = ttk.Label(f3, text="", foreground="#2e7d32", wraplength=840, justify="left"); self.cal_lbl.pack(anchor="w", padx=6, pady=(0, 4))

        # 4. options
        f4 = ttk.LabelFrame(body, text=tr("4. Opciones"), style="H.TLabelframe"); f4.pack(fill="x", **pad)
        r1 = ttk.Frame(f4); r1.pack(fill="x", padx=6, pady=(4, 2))
        ttk.Label(r1, text=tr("Resumen por intervalos de ")).pack(side="left"); ttk.Spinbox(r1, from_=0.5, to=120, increment=0.5, width=5, textvariable=self.bin).pack(side="left")
        ttk.Label(r1, text=tr(" minutos")).pack(side="left")
        ttk.Label(r1, text=tr("Formato de las tablas")).pack(side="left", padx=(30, 6))
        ttk.Combobox(r1, textvariable=self.fmt, values=list(TABLE_FORMATS), state="readonly", width=14).pack(side="left")
        r2 = ttk.Frame(f4); r2.pack(fill="x", padx=6, pady=(2, 6))
        ttk.Label(r2, text=tr("Analizar solo los primeros ")).pack(side="left"); ttk.Spinbox(r2, from_=0, to=600, width=5, textvariable=self.minutes).pack(side="left")
        ttk.Label(r2, text=tr(" minutos (0 = todo el video)")).pack(side="left")
        ttk.Checkbutton(r2, text=tr("Guardar los puntos del cuerpo (formato de DeepLabCut)"), variable=self.points).pack(side="left", padx=(30, 0))
        r3 = ttk.Frame(f4); r3.pack(fill="x", padx=6, pady=(0, 6))
        ttk.Checkbutton(r3, text=tr("Usar la tarjeta gráfica si hay una y es más rápida que el procesador"), variable=self.use_gpu).pack(side="left")

        # run / progress
        f5 = ttk.Frame(body); f5.pack(fill="x", **pad)
        self.go_btn = ttk.Button(f5, text=tr("Analizar"), style="Big.TButton", command=self.start); self.go_btn.pack(side="left")
        self.cancel_btn = ttk.Button(f5, text=tr("Cancelar"), command=self.do_cancel, state="disabled"); self.cancel_btn.pack(side="left", padx=8)
        self.open_btn = ttk.Button(f5, text=tr("Abrir la carpeta de resultados"), command=self.open_out, state="disabled"); self.open_btn.pack(side="right")
        pbf = ttk.Frame(body); pbf.pack(fill="x", padx=10)
        self.pb = ttk.Progressbar(pbf, mode="determinate", maximum=100, style="Big.Horizontal.TProgressbar"); self.pb.pack(side="left", fill="x", expand=True)
        self.pct = ttk.Label(pbf, text="", width=6, anchor="e", font=("Segoe UI", 11, "bold")); self.pct.pack(side="right", padx=(8, 0))
        self.status = ttk.Label(body, text=tr("Listo para analizar.")); self.status.pack(anchor="w", padx=10, pady=(2, 0))
        self.log = tk.Text(body, height=6 if self.winfo_screenheight() > 900 else 3, state="disabled", wrap="word", font=("Consolas", 9)); self.log.pack(fill="both", expand=False, padx=10, pady=(4, 10))
        # everything below the list is packed from the bottom up, so that in small screens only the list of videos shrinks
        rest = body.pack_slaves()[2:]; f1.pack_forget()
        for w in reversed(rest):
            o = w.pack_info(); o.pop("in"); w.pack_forget(); w.pack(**{**o, "side": "bottom"})
        f1.pack(fill="both", expand=True, **pad)
        self.sync(); self.fit()

    def fit(self):
        self.update_idletasks()
        w = min(max(920, self.winfo_reqwidth()), self.winfo_screenwidth() - 20); h = min(max(840, self.winfo_reqheight()), self.winfo_screenheight() - 90)
        self.geometry(f"{w}x{h}"); self.minsize(min(self.winfo_reqwidth(), w), min(680, h))

    def about(self):
        w = tk.Toplevel(self); w.title(tr("Acerca de RatPoseID")); w.resizable(False, False); w.transient(self)
        head = tk.Frame(w, bg="white"); head.pack(fill="x"); self.logos = []
        for k, name in enumerate(("logo.png", "suwo_lab.png")):
            try: self.logos.append(tk.PhotoImage(file=os.path.join(BASE, name)))
            except tk.TclError: continue
            tk.Label(head, image=self.logos[-1], bg="white").grid(row=0, column=k, padx=10, pady=8); head.columnconfigure(k, weight=1)
        f = ttk.Frame(w, padding=18); f.pack(fill="both", expand=True)
        ttk.Label(f, text=f"{APP_NAME}, " + tr("versión") + f" {VERSION} ({RELEASE_DATE})", font=("Segoe UI", 12, "bold")).pack(anchor="w")
        par = lambda txt, **k: ttk.Label(f, text=txt, wraplength=500, justify="left", **k); bold = ("Segoe UI", 10, "bold")
        par(tr("Clasifica la conducta de ratas en videos filmados desde arriba y mide la distancia recorrida. Sigue 14 puntos del cuerpo con un modelo de DeepLabCut y describe cada momento con esos puntos, la silueta y una red de imágenes (DINOv2).")).pack(anchor="w", pady=(12, 0))
        par(tr("Autores"), font=bold).pack(anchor="w", pady=(12, 0))
        par(AUTHOR + "\n" + tr("Centro de Investigación en Neurociencias, Universidad de Costa Rica") + "\n" +
            tr("Modelo de puntos del cuerpo y primera versión del clasificador: desarrollados en el laboratorio por Laura Montes.")).pack(anchor="w")
        par(tr("Enlaces"), font=bold).pack(anchor="w", pady=(12, 0))
        gg = ttk.Frame(f); gg.pack(anchor="w")
        for i, (name, url) in enumerate([(tr("Sitio web y manual"), WEBSITE), (tr("Código en GitHub"), GITHUB), (tr("Versiones e instaladores"), GITHUB + "/releases"),
                                         (tr("Informar de un problema"), GITHUB + "/issues"), (tr("Desarrollo del modelo"), RESEARCH)]):
            ttk.Label(gg, text=name + ":").grid(row=i, column=0, sticky="w", padx=(0, 10))
            l = tk.Label(gg, text=url, fg="#1565c0", cursor="hand2", font=("Segoe UI", 10, "underline"), bg=ttk.Style(self).lookup("TFrame", "background") or self["bg"])
            l.grid(row=i, column=1, sticky="w"); l.bind("<Button-1>", lambda e, u=url: webbrowser.open(u))
        par(tr("Cómo citar"), font=bold).pack(anchor="w", pady=(12, 0))
        cite = f"Araya-Salas, M. ({RELEASE_DATE[:4]}). RatPoseID ({tr('versión')} {VERSION}). {WEBSITE}"; par(cite).pack(anchor="w")
        b = ttk.Frame(f); b.pack(fill="x", pady=(16, 0))
        def copy(): self.clipboard_clear(); self.clipboard_append(cite); cp.config(text=tr("Copiada"))
        cp = ttk.Button(b, text=tr("Copiar la cita"), command=copy); cp.pack(side="left")
        ttk.Button(b, text=tr("Cerrar"), command=w.destroy).pack(side="right")
        w.bind("<Escape>", lambda e: w.destroy()); w.update_idletasks()
        w.geometry(f"+{max(0, self.winfo_rootx() + (self.winfo_width() - w.winfo_reqwidth()) // 2)}+{max(0, self.winfo_rooty() + 60)}")

    # ---- distance
    def calibrate(self, per_video):
        if not self.files: messagebox.showerror(APP_NAME, tr("Agregue primero los videos.")); return
        prev = self.cal_all if not per_video else next(iter(self.cal_each.values()), None)
        d = CalibrationDialog(self, self.files, per_video, prev); self.wait_window(d)
        if not getattr(d, "done", False) or not d.result: self.sync(); return
        if per_video: self.cal_each.update(d.result); self.dist.set("each")
        else: self.cal_all = next(iter(d.result.values())); self.dist.set("all")
        self.sync()

    def calibration(self):
        """None, one calibration for all videos, or {video: calibration}; False if something is missing"""
        import analyze
        m = self.dist.get()
        if m == "px": return None
        if m == "lab": return dict(analyze.LAB_ARENA, name="training lab arena 50 x 50 cm")
        if m == "all": return self.cal_all or False
        return {v: c for v, c in self.cal_each.items() if v in self.files} or False

    def sync(self):
        m = self.dist.get(); col = "#2e7d32"
        if m == "px": t = tr("La distancia se da en píxeles: sirve para comparar videos filmados con la misma cámara y a la misma altura.")
        elif m == "lab": t = tr("Solo para videos de la misma arena y cámara que los de entrenamiento (852 × 480 píxeles). Para otras arenas, calibre.")
        elif m == "all":
            if self.cal_all: t = tr("Calibrado con {v}: {d}.", v=self.cal_all["video"], d=self.describe(self.cal_all))
            else: t = tr("Falta calibrar: presione \"Calibrar...\"."); col = "#c62828"
        else:
            n = sum(v in self.cal_each for v in self.files)
            t = tr("{n} de {t} videos calibrados.", n=n, t=len(self.files)) + ("" if n == len(self.files) else " " + tr("Los videos sin calibrar se miden en píxeles."))
            if n < len(self.files): col = "#b26a00"
        self.cal_lbl.config(text=t, foreground=col)

    def describe(self, c):
        if c["mode"] == "line": return tr("línea de {l:g} cm ({p:.1f} píxeles por cm)", l=c["length_cm"], p=c["px_per_cm"])
        return tr("piso de {w:g} × {h:g} cm", w=c["width_cm"], h=c["height_cm"])

    # ---- file list
    def add(self, paths):
        new = [os.path.normpath(p) for p in paths if p.lower().endswith(VIDEO_EXT) and os.path.normpath(p) not in self.files]
        if not new: self.show_list(); return
        self.status.config(text=tr("Revisando los videos...")); self.update_idletasks()
        import analyze
        t = analyze.check_videos(new); bad = []
        for r in t.itertuples():
            self.info[r.video] = r
            if r.ok: self.files.append(r.video)
            else: bad.append(f"{os.path.basename(r.video)}: {r.note}")
        if bad: messagebox.showwarning(APP_NAME, tr("Estos videos no se pueden analizar y no se agregaron:") + "\n" + "\n".join(bad[:15]))
        self.show_list(); self.sync(); self.status.config(text=tr("Listo para analizar."))

    def add_files(self):
        self.add(filedialog.askopenfilenames(title=tr("Escoja los videos"), filetypes=[(tr("Videos"), " ".join("*" + e for e in VIDEO_EXT + tuple(x.upper() for x in VIDEO_EXT))), (tr("Todos"), "*.*")]))

    def add_folder(self):
        d = filedialog.askdirectory(title=tr("Escoja la carpeta con los videos"), mustexist=True)
        if not d: return
        ps, sub = [], []
        for r, ds, fs in os.walk(d):
            ds.sort(); (ps if r == d else sub).extend(os.path.join(r, f) for f in sorted(fs) if f.lower().endswith(VIDEO_EXT))
        if sub and messagebox.askyesno(APP_NAME, tr("Hay {n} videos en las subcarpetas de esa carpeta y {m} en la carpeta misma.\n\n¿Incluir también los de las subcarpetas?", n=len(sub), m=len(ps))): ps += sub
        if not ps: messagebox.showwarning(APP_NAME, tr("No hay videos en esa carpeta.")); return
        self.add(ps)

    def remove_sel(self):
        for i in reversed(self.lb.curselection()): del self.files[i]
        self.show_list(); self.sync()

    def clear(self):
        self.files = []; self.show_list(); self.sync()

    def show_list(self):
        self.lb.delete(0, "end"); tot = 0
        for p in self.files:
            r = self.info.get(p); m = r.duration_s / 60 if r is not None else 0; tot += m
            self.lb.insert("end", f"{p}   ({m:.1f} min" + (f"; {r.note}" if r is not None and r.note else "") + ")")
        self.n_lbl.config(text=tr("{n} videos, {m} min en total", n=len(self.files), m=f"{tot:.0f}"))

    def pick_out(self):
        d = filedialog.askdirectory(title=tr("Escoja la carpeta de resultados"))
        if d: self.out.set(os.path.normpath(d))

    def write(self, msg):
        self.log.config(state="normal"); self.log.insert("end", msg + "\n"); self.log.see("end"); self.log.config(state="disabled")

    # ---- analysis (worker thread)
    def start(self):
        if not self.files: messagebox.showerror(APP_NAME, tr("Escoja primero los videos.")); return
        out = self.out.get().strip()
        if not out: messagebox.showerror(APP_NAME, tr("Escoja la carpeta donde guardar los resultados.")); return
        try:
            mins = float(self.minutes.get().replace(",", ".") or 0); bn = float(self.bin.get().replace(",", ".")); assert bn > 0
        except (ValueError, AssertionError):
            messagebox.showerror(APP_NAME, tr("El número de minutos no es válido.")); return
        cal = self.calibration()
        if cal is False: messagebox.showerror(APP_NAME, tr("Falta calibrar la distancia: presione \"Calibrar...\" o escoja otra opción.")); return
        if isinstance(cal, dict) and self.dist.get() == "each":
            cal = {v: cal.get(v) for v in self.files}; cal = {v: c for v, c in cal.items() if c}
        if self.dist.get() == "lab":
            odd = [os.path.basename(v) for v in self.files if self.info.get(v) is not None and (self.info[v].w, self.info[v].h) != (852, 480)]
            if odd and not messagebox.askokcancel(APP_NAME, tr("{n} videos no son de 852 × 480 píxeles, así que no son de la cámara del laboratorio de entrenamiento y la calibración de esa arena no les sirve.\n\n¿Analizar de todos modos?", n=len(odd)), icon="warning"): return
        os.makedirs(out, exist_ok=True)
        if cal is not None:
            with open(os.path.join(out, "calibration.json"), "w", encoding="utf-8") as fh: json.dump(cal if "mode" in cal else {os.path.basename(k): v for k, v in cal.items()}, fh, indent=1)
        self.cancel.clear(); self.lang_box.config(state="disabled"); self.go_btn.config(state="disabled"); self.cancel_btn.config(state="normal"); self.open_btn.config(state="disabled")
        self.pb["value"] = 0; self.t0 = time.time()
        args = dict(videos=list(self.files), out_dir=out, calibration=cal, bin_s=bn * 60, max_seconds=mins * 60 if mins > 0 else None,
                    table_format=TABLE_FORMATS[self.fmt.get()], save_points=bool(self.points.get()), device="auto" if self.use_gpu.get() else "cpu")
        self.worker = threading.Thread(target=self.run_worker, args=(args,), daemon=True); self.worker.start()
        self.after(200, self.poll)

    def run_worker(self, args):
        try:
            self.q.put(("progress", 0, tr("Cargando los modelos...")))
            import analyze
            res = analyze.analyze(model_dir=MODEL_DIR, progress=lambda f, n, msg: self.q.put(("progress", f, msg)), cancel=self.cancel.is_set, **args)
            self.q.put(("done", res))
        except Exception as e:
            import analyze
            if isinstance(e, analyze.Cancelled): self.q.put(("cancelled",))
            else: self.q.put(("error", f"{e}\n\n{traceback.format_exc()}"))

    def poll(self):
        try:
            while True:
                m = self.q.get_nowait()
                if m[0] == "progress":
                    fr = max(0.0, min(1.0, m[1])); self.pb["value"] = 100 * fr; self.pct.config(text=f"{100 * fr:.0f} %")
                    el = time.time() - self.t0; eta = ""
                    if fr > 0.01 and el > 20:
                        rest = el * (1 - fr) / fr
                        eta = "   " + (tr("(faltan unos {t} min)", t=round(rest / 60)) if rest >= 90 else tr("(faltan unos {t} s)", t=round(max(rest, 1))))
                    msg = self.stage(m[2]); self.status.config(text=msg + eta)
                    name = msg.split(":")[0]
                    if m[2].startswith("device: "): self.write(msg)
                    elif ":" in msg and name != self.last_msg: self.last_msg = name; self.write(name)
                else:
                    self.finish(m); return
        except queue.Empty:
            pass
        self.after(250, self.poll)

    def device_text(self, d):
        return {"cuda": tr("tarjeta gráfica NVIDIA"), "directml": tr("tarjeta gráfica"), "cpu": tr("procesador"),
                "mixed": tr("tarjeta gráfica y procesador")}.get(d, d)

    def stage(self, msg):
        """the engine reports in English; show it in the language of the program"""
        if msg.startswith("device: "): return tr("Analizando con: {d}", d=self.device_text(msg[8:]))
        for en, es in (("body points", "puntos del cuerpo"), ("images and behaviors", "imágenes y conductas")):
            if msg.endswith(en): return msg[:-len(en)] + tr(es)
        return msg

    def finish(self, m):
        self.lang_box.config(state="readonly"); self.go_btn.config(state="normal"); self.cancel_btn.config(state="disabled")
        mins = (time.time() - self.t0) / 60
        if m[0] == "done":
            r = m[1]; self.pb["value"] = 100; self.pct.config(text="100 %"); self.open_btn.config(state="normal")
            txt = tr("Listo: {k} de {n} videos analizados en {m} min ({d}).", k=r["n_ok"], n=r["n_videos"], m=f"{mins:.1f}", d=self.device_text(r["device"]))
            self.status.config(text=txt); self.write(txt)
            for e in r["errors"]: self.write(f"  {e['video']}: {e['error']}")
            messagebox.showinfo(APP_NAME, txt + "\n\n" + tr("Resultados en:") + f"\n{self.out.get()}")
        elif m[0] == "cancelled":
            self.status.config(text=tr("Cancelado.")); self.write(tr("Cancelado (los videos ya terminados quedaron guardados)."))
        else:
            self.status.config(text="Error."); self.write(m[1]); messagebox.showerror(APP_NAME, m[1].split("\n")[0])

    def do_cancel(self):
        self.cancel.set(); self.status.config(text=tr("Cancelando..."))

    def open_out(self):
        d = self.out.get()
        if sys.platform.startswith("win"): os.startfile(d)
        elif sys.platform == "darwin": subprocess.Popen(["open", d])
        else: subprocess.Popen(["xdg-open", d])

    def on_close(self):
        if self.worker and self.worker.is_alive():
            if not messagebox.askyesno(APP_NAME, tr("Hay un análisis en curso. ¿Desea salir de todas formas?")): return
        self.destroy()


def selftest(report, video=None):
    """used by the build (GitHub Actions): opens the window in every language and analyzes a short synthetic video
    (or `video`); writes OK or the error to `report` (the program has no console)."""
    import tempfile, numpy as np, cv2, pandas as pd
    try:
        out = []
        for lang in LANGS:
            app = App(lang=lang); app.update(); app.about(); app.update(); t = app.go_btn["text"]; app.destroy(); out.append(f"window {lang}: ok ({t})")
        import analyze
        d = tempfile.mkdtemp()
        if video is None:                                                 # 12 s of a white blob moving on a dark floor
            video = os.path.join(d, "test.mp4"); w = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), 30, (852, 480))
            for i in range(360):
                f = np.full((480, 852, 3), 15, np.uint8); cv2.ellipse(f, (300 + i // 2, 240), (60, 25), i % 180, 0, 360, (230, 230, 230), -1); w.write(f)
            w.release()
        r = analyze.analyze([video], os.path.join(d, "out"), MODEL_DIR, calibration=dict(mode="line", px_per_cm=7.3), table_format="xlsx", save_points=True)
        if r["errors"] or r["n_ok"] != 1: raise RuntimeError(f"analysis: {r['errors']}")
        s = pd.read_excel(os.path.join(d, "out", "summary.xlsx"))
        for c in ("video", "Grooming_s", "Resting_episodes", "distance_cm", "cm_per_min"):
            if c not in s.columns: raise RuntimeError(f"summary without {c}: {list(s.columns)}")
        name = os.path.splitext(os.path.basename(video))[0]
        for f in ("by_bin.xlsx", "about_these_results.txt", f"per_video/{name}_timeline.csv", f"per_video/{name}_episodes.csv", f"per_video/{name}_points.csv"):
            if not os.path.exists(os.path.join(d, "out", f)): raise RuntimeError(f"no {f}")
        out.append(f"analysis: ok on {r['device']}, {s.analyzed_min[0]} min, " + ", ".join(f"{b} {s[b + '_s'][0]} s" for b in analyze.BEHAVIORS))
        open(report, "w", encoding="utf-8").write("OK\n" + "\n".join(out) + "\n"); return 0
    except Exception:
        open(report, "w", encoding="utf-8").write("ERROR\n" + traceback.format_exc()); return 1


if __name__ == "__main__":
    import multiprocessing; multiprocessing.freeze_support()
    if "--selftest" in sys.argv:
        i = sys.argv.index("--selftest"); sys.exit(selftest(sys.argv[i + 1], sys.argv[i + 2] if len(sys.argv) > i + 2 else None))
    ap = argparse.ArgumentParser(); ap.add_argument("--files", nargs="*", default=[]); ap.add_argument("--out", default=""); ap.add_argument("--lang", default=None, choices=list(LANGS))
    a = ap.parse_args()
    App(a.files, a.out, a.lang).mainloop()
