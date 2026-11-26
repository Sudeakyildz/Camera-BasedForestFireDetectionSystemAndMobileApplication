"""
Mask R-CNN Yangın Tespiti - Masaüstü Arayüz

Kullanım:
  cd MASKRCNN
  python fire_detection_app.py

- Görsel Yükle: Dosyadan resim seçer; yangın varsa "YANGIN VAR!" gösterir ve ses çalar.
- Video Yükle: Video dosyası açar; yangın tespit edilince uyarı ve ses (cooldown ile).
- Kamerayı Aç: Webcam canlı; yangın tespit edilince uyarı ve ses.
- Durdur: Video/kamerayı kapatır.
"""

import os
import sys
import threading

if os.name == "nt":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
from PIL import Image, ImageTk
import cv2

# MASKRCNN klasöründen import
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from test_inference import load_model

# Tkinter
try:
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
except ImportError:
    import Tkinter as tk
    import ttk
    from tkinter import filedialog, messagebox

# Ses (Windows)
try:
    import winsound
    HAS_SOUND = True
except ImportError:
    HAS_SOUND = False

# Varsayılan model
DEFAULT_MODEL = os.path.join(
    SCRIPT_DIR,
    "MASKRCNN_trained_models", "maskrcnn_fire_detection", "weights",
    "maskrcnn_maskrcnn_fire_detection_best.pth"
)
# Varsayılan güven eşiği (güneş/parlak ışık için yüksek tutun)
DEFAULT_THRESHOLD = 0.80
MAX_DISPLAY_SIZE = (1100, 850)
MAX_DETECTIONS_SHOW = 10
MIN_BOX_AREA = 800
ALARM_BEEP_HZ = 2000
ALARM_BEEP_MS = 400
ALARM_COOLDOWN_SEC = 2.0  # Videoda sürekli ötmesin diye


def numpy_to_tensor(rgb_image):
    """RGB numpy (H,W,3) uint8 -> tensor (3,H,W) float [0,1] - model list of (3,H,W) bekler"""
    from torchvision import transforms
    pil = Image.fromarray(rgb_image)
    return transforms.ToTensor()(pil)


def draw_prediction_on_frame(frame_rgb, prediction, threshold=0.5, max_boxes=10, min_area=400):
    """Tahminleri çerçeve üzerine çiz; sadece threshold üstü, min alan ve en yüksek skorlu max_boxes kadar."""
    img = frame_rgb.copy()
    boxes = prediction["boxes"].cpu().numpy()
    scores = prediction["scores"].cpu().numpy()
    masks = prediction["masks"].cpu().numpy()
    h, w = img.shape[:2]
    valid_idx = []
    for i in range(len(boxes)):
        if scores[i] < threshold:
            continue
        x1, y1, x2, y2 = boxes[i]
        area = (x2 - x1) * (y2 - y1)
        if area >= min_area:
            valid_idx.append((i, scores[i]))
    valid_idx.sort(key=lambda x: -x[1])
    valid_idx = [x[0] for x in valid_idx[:max_boxes]]
    for i in valid_idx:
        x1, y1, x2, y2 = boxes[i].astype(int)
        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(
            img, f"Yangin: {scores[i]:.2f}",
            (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2
        )
        mask = (masks[i][0] > 0.5).astype(np.uint8)
        if mask.size == img.shape[0] * img.shape[1]:
            overlay = img.copy()
            overlay[mask == 1] = [0, 0, 200]
            cv2.addWeighted(overlay, 0.35, img, 0.65, 0, img)
    return img


def play_alarm():
    """Yangın alarmı çal."""
    if HAS_SOUND:
        try:
            winsound.Beep(ALARM_BEEP_HZ, ALARM_BEEP_MS)
        except Exception:
            pass


class FireDetectionApp:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Mask R-CNN - Yangın Tespiti")
        self.root.geometry("1150x880")
        self.root.minsize(900, 650)
        self.root.configure(bg="#1a1a2e")

        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cap = None
        self.video_running = False
        self.last_alarm_time = 0
        self.frame_count = 0
        self.inference_every_n_frames = 8
        self.inference_busy = False

        self._build_ui()
        self._load_model()

    def _build_ui(self):
        main = ttk.Frame(self.root, padding=10)
        main.pack(fill=tk.BOTH, expand=True)

        # Üst: Başlık ve durum
        title = ttk.Label(main, text="Yangın Tespiti (Mask R-CNN)", font=("Segoe UI", 16, "bold"))
        title.pack(pady=(0, 5))
        self.status_var = tk.StringVar(value="Hazırlanıyor...")
        self.status_label = ttk.Label(main, textvariable=self.status_var, font=("Segoe UI", 12))
        self.status_label.pack(pady=(0, 5))
        # Güven eşiği kaydırıcı (yanlış tahminleri azaltmak için)
        th_frame = ttk.Frame(main)
        th_frame.pack(fill=tk.X, pady=(0, 5))
        ttk.Label(th_frame, text="Güven eşiği (yüksek = daha az yanlış alarm):").pack(side=tk.LEFT, padx=(0, 8))
        self.threshold_var = tk.DoubleVar(value=DEFAULT_THRESHOLD)
        self.threshold_scale = ttk.Scale(th_frame, from_=0.55, to=0.90, variable=self.threshold_var, length=200, orient=tk.HORIZONTAL)
        self.threshold_scale.pack(side=tk.LEFT, padx=4)
        self.threshold_label = ttk.Label(th_frame, text=f"{DEFAULT_THRESHOLD:.2f}")
        self.threshold_label.pack(side=tk.LEFT)
        def _update_th_label(*a):
            try:
                self.threshold_label.configure(text=f"{self.threshold_var.get():.2f}")
            except Exception:
                pass
        self.threshold_var.trace_add("write", _update_th_label)
        ttk.Label(main, text="(Güneş / parlak ışık yangın sanılıyorsa eşiği 0.82–0.88 yapın)", font=("Segoe UI", 9)).pack(anchor=tk.W)

        # Uyarı kutusu (yangın var)
        self.alert_frame = tk.Frame(main, bg="#8B0000", padx=20, pady=12)
        self.alert_label = tk.Label(
            self.alert_frame, text="YANGIN VAR!", font=("Segoe UI", 18, "bold"),
            fg="white", bg="#8B0000"
        )
        self.alert_label.pack()
        self.alert_frame.pack(pady=5)
        self.alert_frame.pack_forget()

        # Görüntü alanı (Canvas + kaydırma, görseller tam görünsün)
        img_container = ttk.Frame(main)
        img_container.pack(fill=tk.BOTH, expand=True, pady=10)
        self.canvas = tk.Canvas(img_container, highlightthickness=0, bg="#2d2d44")
        h_scroll = ttk.Scrollbar(img_container, orient=tk.HORIZONTAL, command=self.canvas.xview)
        v_scroll = ttk.Scrollbar(img_container, orient=tk.VERTICAL, command=self.canvas.yview)
        self.canvas.configure(xscrollcommand=h_scroll.set, yscrollcommand=v_scroll.set)
        v_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        h_scroll.pack(side=tk.BOTTOM, fill=tk.X)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.canvas.create_text(450, 220, text="Görsel / video yükleyin veya kamerayı açın", font=("Segoe UI", 12), fill="gray")

        # Butonlar
        btn_frame = ttk.Frame(main)
        btn_frame.pack(fill=tk.X, pady=10)
        ttk.Button(btn_frame, text="Görsel Yükle", command=self._on_load_image).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Video Yükle", command=self._on_load_video).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Kamerayı Aç", command=self._on_start_camera).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Durdur", command=self._on_stop).pack(side=tk.LEFT, padx=5)

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _load_model(self):
        def do_load():
            try:
                path = DEFAULT_MODEL
                if not os.path.isfile(path):
                    path = os.path.join(SCRIPT_DIR, "maskrcnn_fire_final.pth")
                if not os.path.isfile(path):
                    self.root.after(0, lambda: self.status_var.set("Hata: Model dosyası bulunamadı."))
                    return
                self.model = load_model(path, self.device)
                self.root.after(0, lambda: self.status_var.set("Hazır. Görsel / video yükleyin veya kamerayı açın."))
            except Exception as e:
                self.root.after(0, lambda: self.status_var.set(f"Hata: {e}"))

        threading.Thread(target=do_load, daemon=True).start()

    def _run_inference(self, frame_rgb):
        if self.model is None:
            return None, 0
        th = self.threshold_var.get()
        with torch.no_grad():
            tensor = numpy_to_tensor(frame_rgb).to(self.device)
            pred = self.model([tensor])[0]
        scores = pred["scores"].cpu().numpy()
        boxes = pred["boxes"].cpu().numpy()
        n_fire = 0
        for i in range(len(scores)):
            if scores[i] < th:
                continue
            x1, y1, x2, y2 = boxes[i]
            if (x2 - x1) * (y2 - y1) >= MIN_BOX_AREA:
                n_fire += 1
        n_fire = min(n_fire, MAX_DETECTIONS_SHOW)
        return pred, n_fire

    def _show_frame(self, frame_rgb, prediction=None, fire_count=0):
        if prediction is not None and fire_count > 0:
            th = self.threshold_var.get()
            frame_rgb = draw_prediction_on_frame(frame_rgb, prediction, th, MAX_DETECTIONS_SHOW, MIN_BOX_AREA)
        h, w = frame_rgb.shape[:2]
        if w > MAX_DISPLAY_SIZE[0] or h > MAX_DISPLAY_SIZE[1]:
            scale = min(MAX_DISPLAY_SIZE[0] / w, MAX_DISPLAY_SIZE[1] / h)
            nw, nh = int(w * scale), int(h * scale)
            frame_rgb = cv2.resize(frame_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        else:
            nw, nh = w, h
        img = Image.fromarray(frame_rgb)
        self.photo = ImageTk.PhotoImage(image=img)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.photo)
        self.canvas.config(scrollregion=(0, 0, nw, nh))
        self.canvas.image = self.photo
        if fire_count == -1:
            return
        if fire_count > 0:
            self.alert_frame.pack(pady=5)
            self.status_var.set(f"UYARI: {fire_count} yangın bölgesi tespit edildi!")
        else:
            self.alert_frame.pack_forget()
            self.status_var.set("Yangın tespit edilmedi.")

    def _on_load_image(self):
        if self.model is None:
            messagebox.showwarning("Uyarı", "Model henüz yüklenmedi. Birkaç saniye bekleyip tekrar deneyin.")
            return
        self._on_stop()
        path = filedialog.askopenfilename(
            title="Görsel seçin",
            filetypes=[("Görseller", "*.jpg *.jpeg *.png *.bmp"), ("Tümü", "*.*")]
        )
        if not path:
            return
        self.status_var.set("Analiz ediliyor...")
        self.root.update()

        def work():
            try:
                frame = cv2.imread(path)
                if frame is None:
                    self.root.after(0, lambda: messagebox.showerror("Hata", "Görsel açılamadı."))
                    return
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pred, n_fire = self._run_inference(frame_rgb)
                self.root.after(0, lambda: self._show_frame(frame_rgb, pred, n_fire))
                if n_fire > 0:
                    self.root.after(0, play_alarm)
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("Hata", str(e)))
                self.root.after(0, lambda: self.status_var.set("Hazır."))

        threading.Thread(target=work, daemon=True).start()

    def _on_load_video(self):
        if self.model is None:
            messagebox.showwarning("Uyarı", "Model henüz yüklenmedi. Birkaç saniye bekleyip tekrar deneyin.")
            return
        self._on_stop()
        path = filedialog.askopenfilename(
            title="Video seçin",
            filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv"), ("Tümü", "*.*")]
        )
        if not path:
            return
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            messagebox.showerror("Hata", "Video açılamadı.")
            return
        self.video_running = True
        self.status_var.set("Video oynatılıyor...")
        self._video_loop(path, is_file=True)

    def _on_start_camera(self):
        if self.model is None:
            messagebox.showwarning("Uyarı", "Model henüz yüklenmedi. Birkaç saniye bekleyip tekrar deneyin.")
            return
        self._on_stop()
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Hata", "Kamera açılamadı.")
            return
        self.video_running = True
        self.status_var.set("Kamera açık - tespit yapılıyor...")
        self._video_loop(None, is_file=False)

    def _video_loop(self, path, is_file=True):
        if not self.video_running or self.cap is None:
            return
        ret, frame = self.cap.read()
        if not ret:
            if is_file:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.root.after(30, lambda: self._video_loop(path, is_file))
            return
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.frame_count += 1
        # Her zaman önce kareyi göster (kamera donmasın)
        self._show_frame(frame_rgb, None, -1)
        # Belirli aralıklarla arka planda inference (ana thread bloke olmasın)
        if self.frame_count % self.inference_every_n_frames == 0 and not self.inference_busy:
            self.inference_busy = True
            frame_copy = frame_rgb.copy()

            def do_inference():
                try:
                    pred, n_fire = self._run_inference(frame_copy)
                    if n_fire > 0:
                        th = self.threshold_var.get()
                        drawn = draw_prediction_on_frame(frame_copy, pred, th, MAX_DETECTIONS_SHOW, MIN_BOX_AREA)
                        import time
                        now = time.time()
                        do_beep = (now - self.last_alarm_time) >= ALARM_COOLDOWN_SEC
                        if do_beep:
                            self.last_alarm_time = now
                        self.root.after(0, lambda: self._apply_inference_result(drawn, n_fire, do_beep))
                    else:
                        self.root.after(0, lambda: self._apply_inference_result(None, 0, False))
                finally:
                    self.inference_busy = False

            threading.Thread(target=do_inference, daemon=True).start()
        self.root.after(30, lambda: self._video_loop(path, is_file))

    def _apply_inference_result(self, drawn_frame, n_fire, play_sound):
        if not self.video_running:
            return
        if n_fire > 0:
            if drawn_frame is not None:
                self._show_frame(drawn_frame, None, n_fire)
            if play_sound:
                play_alarm()
        else:
            self.alert_frame.pack_forget()
            self.status_var.set("Kamera canlı - yangın tespit edilmedi.")

    def _on_stop(self):
        self.video_running = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.alert_frame.pack_forget()
        self.status_var.set("Hazır. Görsel / video yükleyin veya kamerayı açın.")
        self.canvas.delete("all")
        self.canvas.create_text(450, 220, text="Görsel / video yükleyin veya kamerayı açın", font=("Segoe UI", 12), fill="gray")

    def _on_close(self):
        self.video_running = False
        if self.cap is not None:
            self.cap.release()
        self.root.destroy()

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    app = FireDetectionApp()
    app.run()
