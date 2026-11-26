"""
Mask R-CNN - Mobil uygulama sunucusu (YOLO local_inference.py ile aynı API)

Mobil uygulamanın beklediği endpoint'leri sunar: /status, /frame, /ack, /register_push_token.
Webcam'den gelen görüntülerde Mask R-CNN ile yangın tespiti yapar; son kare ve alarm mobilde kullanılır.

Kullanım:
  cd MASKRCNN
  python server_mobile.py --port 8001

Mobil uygulamada Mask R-CNN sunucu adresi: http://BILGISAYAR_IP:8001
"""

import os
import sys
import time
import json
import threading
import argparse
from datetime import datetime

if os.name == "nt":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import cv2
import numpy as np
import torch
from PIL import Image
from flask import Flask, Response, request

# Model yolu (test_inference ile aynı öncelik)
def _default_model_path():
    epoch_best = os.path.join(SCRIPT_DIR, "epoch", "maskrcnn_maskrcnn_fire_detection_best.pth")
    trained = os.path.join(SCRIPT_DIR, "MASKRCNN_trained_models", "maskrcnn_fire_detection", "weights", "maskrcnn_maskrcnn_fire_detection_best.pth")
    if os.path.isfile(epoch_best):
        return epoch_best
    if os.path.isfile(trained):
        return trained
    return os.path.join(SCRIPT_DIR, "maskrcnn_fire_final.pth")

from test_inference import load_model

# Görsel işleme (fire_detection_app'ten uyarlama)
def numpy_to_tensor(rgb_image):
    from torchvision import transforms
    pil = Image.fromarray(rgb_image)
    return transforms.ToTensor()(pil)

MIN_BOX_AREA = 800
MAX_DETECTIONS_SHOW = 10

def _resize_for_inference(rgb_image, max_size=640):
    """Inference FPS icin kucuk goruntu dondurur; scale_back ile kutular orijinale cevrilir."""
    h, w = rgb_image.shape[:2]
    if max(h, w) <= max_size:
        return rgb_image, 1.0, 1.0
    if w >= h:
        new_w = max_size
        new_h = int(h * max_size / w)
    else:
        new_h = max_size
        new_w = int(w * max_size / h)
    small = cv2.resize(rgb_image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    scale_x = w / new_w
    scale_y = h / new_h
    return small, scale_x, scale_y


def draw_prediction_on_frame(frame_rgb, prediction, threshold=0.5, max_boxes=10, min_area=400, scale_x=1.0, scale_y=1.0, draw_masks=True):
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
        x1, y1, x2, y2 = x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y
        area = (x2 - x1) * (y2 - y1)
        if area >= min_area:
            valid_idx.append((i, scores[i]))
    valid_idx.sort(key=lambda x: -x[1])
    valid_idx = [x[0] for x in valid_idx[:max_boxes]]
    for i in valid_idx:
        x1, y1, x2, y2 = boxes[i]
        x1, y1, x2, y2 = x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y
        x1, x2 = max(0, int(x1)), min(w, int(x2))
        y1, y2 = max(0, int(y1)), min(h, int(y2))
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(img, f"Fire {scores[i]:.2f}", (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        if draw_masks and scale_x == 1.0 and scale_y == 1.0:
            mask = (masks[i][0] > 0.5).astype(np.uint8)
            if mask.size == img.shape[0] * img.shape[1]:
                overlay = img.copy()
                overlay[mask == 1] = [0, 0, 200]
                cv2.addWeighted(overlay, 0.35, img, 0.65, 0, img)
    return img


# --- Flask API (YOLO ile aynı) ---
app = Flask(__name__)
_latest = {"frame": None}
_events = []
_lock = threading.Lock()
_last_alarm = 0.0
STABLE_FRAMES = 3
MIN_ALARM_INTERVAL = 5.0
_push_tokens = set()
_fcm_tokens = set()

_firebase_app = None
def _init_firebase():
    global _firebase_app
    if _firebase_app is not None:
        return True
    try:
        import firebase_admin
        from firebase_admin import credentials
        cred_path = os.path.join(SCRIPT_DIR, "firebase-service-account.json")
        if not os.path.isfile(cred_path):
            return False
        _firebase_app = firebase_admin.initialize_app(credentials.Certificate(cred_path))
        print("[Push] Firebase Admin baslatildi; FCM ile bildirim gonderilecek.")
        return True
    except Exception as e:
        print("[Push] Firebase Admin yok veya hata:", e)
        return False

def send_push_notifications(agreed, solo):
    import urllib.request
    saat = datetime.now().strftime("%H:%M:%S")
    message = f"{saat} itibarıyla yangın tespit edildi. Canlı yayını kontrol edin."
    fcm_tokens = None
    expo_tokens = None
    with _lock:
        if _fcm_tokens:
            fcm_tokens = list(_fcm_tokens)
        if _push_tokens:
            expo_tokens = list(_push_tokens)
    if not fcm_tokens and not expo_tokens:
        return
    if _init_firebase() and fcm_tokens:
        try:
            from firebase_admin import messaging
            for token in fcm_tokens:
                try:
                    msg = messaging.Message(
                        notification=messaging.Notification(title="Yangın Uyarısı", body=message),
                        data={"openLive": "true"},
                        android=messaging.AndroidConfig(priority="high", notification=messaging.AndroidNotification(channel_id="default", sound="default")),
                        token=token,
                    )
                    messaging.send(msg)
                except Exception as e:
                    print("[Push] FCM hata:", e)
        except Exception as e:
            print("[Push] FCM gonderim hatasi:", e)
    if expo_tokens:
        for token in expo_tokens:
            payload = {"to": token, "title": "Yangın Uyarısı", "body": message, "sound": "default", "data": {"openLive": True}, "channelId": "default"}
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request("https://exp.host/--/api/v2/push/send", data=data, headers={"Content-Type": "application/json"}, method="POST")
            try:
                urllib.request.urlopen(req, timeout=10)
            except Exception:
                pass

class ServerState:
    @staticmethod
    def update_frame(b):
        with _lock:
            _latest["frame"] = b
    @staticmethod
    def push_event(e):
        with _lock:
            _events.append(e)

@app.route("/ack", methods=["POST"])
def ack():
    ServerState.push_event({"type": "ack", "timestamp": time.time()})
    return Response("ok", mimetype="text/plain")

@app.route("/register_push_token", methods=["POST"])
def register_push_token():
    data = request.get_json(silent=True) or {}
    token = data.get("token")
    fcm_token = data.get("fcm_token")
    with _lock:
        if isinstance(fcm_token, str) and fcm_token:
            _fcm_tokens.add(fcm_token)
        if isinstance(token, str) and token:
            _push_tokens.add(token)
    return Response("ok", mimetype="text/plain")

@app.route("/frame")
def frame_latest():
    b = None
    with _lock:
        b = _latest["frame"]
    if b is None:
        return Response(status=404)
    r = Response(b, mimetype="image/jpeg")
    r.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    r.headers["Pragma"] = "no-cache"
    return r

@app.route("/status")
def status():
    last = None
    with _lock:
        if _events:
            last = _events[-1]
    return Response(json.dumps({"last_event": last}), mimetype="application/json")


def _mjpeg_stream():
    while True:
        frame = None
        with _lock:
            frame = _latest.get("frame")
        if frame is not None:
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
        time.sleep(0.05)


@app.route("/stream")
def stream():
    return Response(_mjpeg_stream(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/live")
def live():
    """Mobil canli yayin: tek sayfa icinde MJPEG video akisi (kamera gibi)."""
    html = """<!DOCTYPE html>
<html><head><meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1"/>
<style>*{margin:0;padding:0}body{background:#000;min-height:100vh;display:flex;align-items:center;justify-content:center}
img{width:100%;height:100%;object-fit:contain}</style></head>
<body><img src="/stream" alt="Canli yayin"/></body></html>"""
    return Response(html, mimetype="text/html")


def _open_webcam():
    """Windows'ta CAP_DSHOW, CAP_MSMF ve varsayilan backend ile 0,1,2 indekslerini dene."""
    backends = []
    if os.name == "nt":
        backends = [(cv2.CAP_DSHOW, "DSHOW")]
        if getattr(cv2, "CAP_MSMF", None) is not None:
            backends.append((cv2.CAP_MSMF, "MSMF"))
        backends.append((cv2.CAP_ANY, "ANY"))
    else:
        backends = [(cv2.CAP_ANY, "ANY")]
    for backend, name in backends:
        for idx in [0, 1, 2]:
            try:
                cap = cv2.VideoCapture(idx, backend) if (os.name == "nt" and name != "ANY") else cv2.VideoCapture(idx)
            except Exception:
                cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                for _ in range(3):
                    cap.read()
                print("[OK] Kamera acildi (indeks %d, backend %s)." % (idx, name))
                return cap
            try:
                cap.release()
            except Exception:
                pass
    return None


def run_webcam_loop(model, device, port, show_window, threshold, inference_every_n=4, max_inference_size=640):
    """Webcam okur, Mask R-CNN ile tespit yapar. FPS icin kucuk cozunurluk ve seyrek inference kullanilir."""
    global _last_alarm
    cap = _open_webcam()
    if cap is None or not cap.isOpened():
        print("[HATA] Webcam acilamadi.")
        print("  - Kamerayi baska uygulama (Teams, Zoom, tarayici) kullaniyor olabilir; kapatip tekrar deneyin.")
        print("  - Cihaz Yoneticisi > Kameralar altinda kameranin etkin oldugunu kontrol edin.")
        return
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    print("[OK] Webcam acik. Mask R-CNN sunucusu port", port, "- Mobil uygulama http://BILGISAYAR_IP:%s adresine baglanabilir." % port)
    print("[FPS] Her %d karede bir tespit, inference cozunurlugu max %d px (daha akici goruntu)." % (inference_every_n, max_inference_size))
    win_name = "Mask R-CNN - Yangin Tespiti (Mobil Sunucu)"
    if show_window:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, 960, 540)
        try:
            cv2.moveWindow(win_name, 80, 80)
        except Exception:
            pass
        try:
            cv2.setWindowProperty(win_name, cv2.WND_PROP_TOPMOST, 1)
        except Exception:
            pass
        placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
        placeholder[:] = (40, 40, 40)
        cv2.putText(placeholder, "Kamera hazirlaniyor...", (120, 250), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.imshow(win_name, placeholder)
        cv2.waitKey(200)
        try:
            cv2.setWindowProperty(win_name, cv2.WND_PROP_TOPMOST, 0)
        except Exception:
            pass
        print("[Pencere] Kamera penceresi acildi. Goremiyorsaniz: http://localhost:%s/live adresini tarayicida acin." % port)
    stable_fire = 0
    FIRE_CLEAR_SECONDS = 15
    frame_idx = 0
    last_pred = None
    last_fire_count = 0
    last_scale_x, last_scale_y = 1.0, 1.0
    last_draw_masks = True
    fps_times = []
    had_fire_recently = False
    no_fire_since = None
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # Ilk karede hemen ekrani guncelle (pencere gorsun), inference sonra
        if show_window and frame_idx == 1:
            first_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            cv2.putText(first_bgr, "Yukleniyor...", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.imshow(win_name, first_bgr)
            cv2.waitKey(50)
        run_inference = (frame_idx % inference_every_n == 1)
        start = time.time()
        if run_inference:
            small_rgb, scale_x, scale_y = _resize_for_inference(frame_rgb, max_inference_size)
            with torch.no_grad():
                tensor = numpy_to_tensor(small_rgb).to(device)
                pred = model([tensor])[0]
            last_pred = pred
            last_scale_x, last_scale_y = scale_x, scale_y
            last_draw_masks = (scale_x == 1.0 and scale_y == 1.0)
            scores = pred["scores"].cpu().numpy()
            fire_count = 0
            for i in range(len(scores)):
                if scores[i] < threshold:
                    continue
                x1, y1, x2, y2 = pred["boxes"][i].cpu().numpy()
                if (x2 - x1) * (y2 - y1) >= MIN_BOX_AREA:
                    fire_count += 1
            last_fire_count = min(fire_count, MAX_DETECTIONS_SHOW)
        else:
            pred = last_pred
            fire_count = last_fire_count
        if pred is not None:
            drawn = draw_prediction_on_frame(
                frame_rgb, pred, threshold, MAX_DETECTIONS_SHOW, MIN_BOX_AREA,
                scale_x=last_scale_x, scale_y=last_scale_y, draw_masks=last_draw_masks
            )
        else:
            drawn = frame_rgb.copy()
        elapsed = time.time() - start
        fps_times.append(elapsed)
        if len(fps_times) > 30:
            fps_times.pop(0)
        fps = 1.0 / (sum(fps_times) / len(fps_times)) if fps_times else 0
        drawn_bgr = cv2.cvtColor(drawn, cv2.COLOR_RGB2BGR)
        cv2.putText(drawn_bgr, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(drawn_bgr, f"Fire: {fire_count}", (10, drawn_bgr.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        if device.type == "cuda":
            cv2.putText(drawn_bgr, "GPU", (drawn_bgr.shape[1] - 50, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        ok, jpg = cv2.imencode(".jpg", drawn_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if ok:
            ServerState.update_frame(jpg.tobytes())
        if fire_count > 0:
            stable_fire += 1
            had_fire_recently = True
            no_fire_since = None
        else:
            stable_fire = 0
            if had_fire_recently:
                if no_fire_since is None:
                    no_fire_since = time.time()
                elif (time.time() - no_fire_since) >= FIRE_CLEAR_SECONDS:
                    ServerState.push_event({"type": "fire_cleared", "timestamp": time.time()})
                    had_fire_recently = False
                    no_fire_since = None
        now = time.time()
        if stable_fire >= STABLE_FRAMES and (now - _last_alarm) >= MIN_ALARM_INTERVAL:
            _last_alarm = now
            ServerState.push_event({"type": "fire_detected", "agreed": fire_count, "solo": fire_count, "timestamp": now})
            send_push_notifications(fire_count, fire_count)
            try:
                import winsound
                winsound.Beep(1000, 400)
            except Exception:
                pass
        if show_window:
            cv2.imshow(win_name, drawn_bgr)
            key = cv2.waitKey(30) & 0xFF
            if key in [27, ord("q")]:
                break
    cap.release()
    if show_window:
        try:
            cv2.destroyWindow(win_name)
        except Exception:
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Mask R-CNN mobil sunucu (YOLO API uyumlu)")
    parser.add_argument("--port", type=int, default=8001, help="Sunucu portu (varsayilan 8001)")
    parser.add_argument("--model", type=str, default=None, help="Model .pth yolu (varsayilan: epoch/best.pth)")
    parser.add_argument("--threshold", type=float, default=0.5, help="Guven esigi (0-1)")
    parser.add_argument("--show", action="store_true", help="Webcam penceresi ac")
    parser.add_argument("--skip", type=int, default=4, help="Her N karede bir tespit yap (4 = daha yuksek FPS)")
    parser.add_argument("--max-size", type=int, default=640, help="Tespit icin max goruntu kenari (640 = hizli)")
    args = parser.parse_args()
    model_path = args.model or _default_model_path()
    if not os.path.isfile(model_path):
        print("[HATA] Model bulunamadi:", model_path)
        sys.exit(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print("[*] Cihaz: CUDA (GPU) -", torch.cuda.get_device_name(0))
    else:
        print("[*] Cihaz: CPU (GPU yok veya CUDA yuklu degil)")
    print("[*] Model yukleniyor:", model_path)
    model = load_model(model_path, device)
    print("[OK] Model yuklendi.")
    ServerState.update_frame(None)
    # Flask'i arka planda baslat
    def run_flask():
        app.run(host="0.0.0.0", port=args.port, debug=False, threaded=True, use_reloader=False)
    flask_thread = threading.Thread(target=run_flask, daemon=True)
    flask_thread.start()
    time.sleep(0.5)
    try:
        run_webcam_loop(model, device, args.port, args.show, args.threshold, args.skip, args.max_size)
    except KeyboardInterrupt:
        print("\n[OK] Sunucu kapatildi (Ctrl+C).")
        sys.exit(0)


if __name__ == "__main__":
    main()
