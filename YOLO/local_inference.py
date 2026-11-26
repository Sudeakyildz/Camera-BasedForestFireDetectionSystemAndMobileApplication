import argparse
import cv2
import time
from datetime import datetime
from ultralytics import YOLO
import os
from pathlib import Path
import threading
import json
import numpy as np
from flask import Flask, Response, send_from_directory, request
try:
    import winsound
except ImportError:  # Windows disi
    winsound = None


def beep(freq=1000, ms=400):
    if winsound is not None:
        try:
            winsound.Beep(freq, ms)
        except Exception:
            pass
import urllib.request
import urllib.error

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(Path(__file__).parent / "forest_fire_detection/weights/best.pt"))
    p.add_argument("--source", default="webcam")
    p.add_argument("--conf", type=float, default=0.7, help="Guven esigi (0.7: yanlis alarmlari azaltir, 0.5: daha hassas)")
    p.add_argument("--show", action="store_true")
    p.add_argument("--save", action="store_true", default=True)
    p.add_argument("--mode", choices=["yolo8", "hybrid", "world"], default="yolo8")
    p.add_argument("--format", choices=["mp4", "avi"], default="mp4")
    p.add_argument("--server", action="store_true")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--world_size", choices=["s", "m", "x"], default="s")
    p.add_argument("--world_conf", type=float, default=0.3)
    p.add_argument("--agree_iou", type=float, default=0.5)
    p.add_argument("--min_area", type=int, default=2000)
    p.add_argument("--stable_frames", type=int, default=3)
    p.add_argument("--min_color_ratio", type=float, default=0.15)
    p.add_argument("--min_alarm_interval", type=float, default=5.0)
    p.add_argument("--roi_json", type=str, default=str(Path(__file__).parent / "roi.json"))
    p.add_argument("--solo_conf", type=float, default=0.7)
    return p.parse_args()

app = Flask(__name__)
_latest = {"frame": None}
_events = []
_event_base = 0  # silinen eski olay sayisi
MAX_EVENTS = 500
_lock = threading.Lock()
Runtime = {
    "world_conf": 0.3,
    "agree_iou": 0.5,
    "min_area": 2000,
    "stable_frames": 3,
    "min_color_ratio": 0.15,
    "min_alarm_interval": 5.0,
    "solo_conf": 0.7,
}
_last_alarm = 0.0
_exclude_mask = None
_push_tokens = set()
_fcm_tokens = set()

_firebase_app = None
def _init_firebase():
    global _firebase_app
    if _firebase_app is not None:
        return True
    try:
        import firebase_admin
        from firebase_admin import credentials, messaging
        cred_path = Path(__file__).parent / "firebase-service-account.json"
        if not cred_path.is_file():
            return False
        _firebase_app = firebase_admin.initialize_app(credentials.Certificate(str(cred_path)))
        return True
    except Exception as e:
        print("[Push] Firebase Admin yok veya hata:", e)
        return False

class ServerState:
    @staticmethod
    def start():
        pass
    @staticmethod
    def update_frame(b):
        with _lock:
            _latest["frame"] = b
    @staticmethod
    def push_event(e):
        global _event_base
        with _lock:
            _events.append(e)
            if len(_events) > MAX_EVENTS:
                drop = len(_events) - MAX_EVENTS
                del _events[:drop]
                _event_base += drop

def send_push_notifications(agreed, solo):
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
        print("[Push] Uyari: Kayitli cihaz yok. Uygulamayi acip sunucu adresini girip bir kez bekleyin; token kaydedilir.")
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
                    print("[Push] FCM hata (token atlandi):", e)
        except Exception as e:
            print("[Push] FCM gonderim hatasi:", e)
    if expo_tokens:
        for token in expo_tokens:
            payload = {
                "to": token,
                "title": "Yangın Uyarısı",
                "body": message,
                "sound": "default",
                "data": {"openLive": True},
                "channelId": "default",
            }
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request("https://exp.host/--/api/v2/push/send", data=data, headers={"Content-Type": "application/json"}, method="POST")
            try:
                resp = urllib.request.urlopen(req, timeout=10)
                body = resp.read().decode("utf-8", errors="ignore")
                out = json.loads(body) if body else {}
                if out.get("data") and out["data"][0].get("status") == "error":
                    print("[Push] Expo hata:", out["data"][0].get("message", body))
            except Exception as e:
                print("[Push] Expo istek hatasi:", e)

@app.route("/")
def index():
    root = Path(__file__).parent / "web"
    return send_from_directory(str(root), "index.html")

@app.route("/app.js")
def app_js():
    root = Path(__file__).parent / "web"
    return send_from_directory(str(root), "app.js")

@app.route("/style.css")
def style_css():
    root = Path(__file__).parent / "web"
    return send_from_directory(str(root), "style.css")

def mjpeg_stream():
    while True:
        frame = None
        with _lock:
            frame = _latest["frame"]
        if frame is not None:
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
        time.sleep(0.05)

@app.route("/stream")
def stream():
    return Response(mjpeg_stream(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/live")
def live():
    """Mobil canli yayin: tek sayfa icinde MJPEG video akisi (kamera gibi)."""
    html = """<!DOCTYPE html>
<html><head><meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1"/>
<style>*{margin:0;padding:0}body{background:#000;min-height:100vh;display:flex;align-items:center;justify-content:center}
img{width:100%;height:100%;object-fit:contain}</style></head>
<body><img src="/stream" alt="Canli yayin"/></body></html>"""
    return Response(html, mimetype="text/html")

def sse_stream():
    with _lock:
        i = _event_base + len(_events)  # sadece yeni olaylar
    while True:
        data = None
        with _lock:
            i = max(i, _event_base)
            if i - _event_base < len(_events):
                data = _events[i - _event_base]
                i += 1
        if data is not None:
            yield f"data: {json.dumps(data)}\n\n"
        time.sleep(0.5)

@app.route("/events")
def events():
    return Response(sse_stream(), mimetype="text/event-stream")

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

@app.route("/config", methods=["GET", "POST"])
def config():
    if request.method == "POST":
        token = os.environ.get("CONFIG_TOKEN")
        if token and request.headers.get("X-Config-Token") != token:
            return Response("unauthorized", status=401, mimetype="text/plain")
        data = request.get_json(silent=True) or {}
        for k in ["world_conf", "agree_iou", "min_area", "stable_frames", "min_color_ratio", "min_alarm_interval", "solo_conf"]:
            if k in data:
                Runtime[k] = float(data[k]) if k not in ["min_area", "stable_frames"] else int(data[k])
        return Response(json.dumps(Runtime), mimetype="application/json")
    return Response(json.dumps(Runtime), mimetype="application/json")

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

@app.route("/health")
def health():
    with _lock:
        has_frame = _latest["frame"] is not None
        n_tokens = len(_push_tokens) + len(_fcm_tokens)
    return Response(json.dumps({"ok": True, "has_frame": has_frame, "push_devices": n_tokens}), mimetype="application/json")

@app.route("/status")
def status():
    last = None
    with _lock:
        if _events:
            last = _events[-1]
    return Response(json.dumps({"last_event": last}), mimetype="application/json")
class WebServer:
    _thread = None
    @staticmethod
    def start(port=8000):
        if WebServer._thread and WebServer._thread.is_alive():
            return
        def run():
            app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
        WebServer._thread = threading.Thread(target=run, daemon=True)
        WebServer._thread.start()
def run_predict(model_path, source, conf, show, save):
    m = YOLO(model_path)
    m.predict(source=source, conf=conf, show=show, save=save)

def load_world(size="s"):
    wm = YOLO(f"yolov8{size}-world.pt")
    wm.set_classes(["fire", "smoke", "flame", "burning", "forest fire"])
    return wm

def _build_exclude_mask(w, h, roi_path):
    if not roi_path:
        return None
    try:
        if not Path(roi_path).exists():
            return None
        with open(roi_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        polys = cfg.get("exclude_polygons", [])
        if not polys:
            return None
        mask = np.zeros((h, w), dtype="uint8")
        pts = [np.array(p, dtype="int32") for p in polys]
        cv2.fillPoly(mask, pts, 255)
        return mask
    except Exception:
        return None

def _get_inference_device():
    """GPU (CUDA) varsa 0, yoksa CPU. Konsola yazdirir."""
    try:
        import torch
        if torch.cuda.is_available():
            print("[*] Cihaz: CUDA (GPU) - ", torch.cuda.get_device_name(0))
            return 0
    except Exception:
        pass
    print("[*] Cihaz: CPU (GPU yok veya CUDA yuklu degil)")
    return "cpu"

def _open_webcam():
    """Windows'ta CAP_DSHOW denemeli; 0, 1, 2 indekslerini dene."""
    if os.name == "nt":
        for idx in [0, 1, 2]:
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if cap.isOpened():
                return cap
            cap.release()
        for idx in [0, 1, 2]:
            cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                return cap
            cap.release()
    else:
        for idx in [0, 1, 2]:
            cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                return cap
            cap.release()
    return None


def run_webcam_yolo8(model_path, conf):
    y8 = YOLO(model_path)
    device = _get_inference_device()
    cap = _open_webcam()
    if cap is None or not cap.isOpened():
        print("[HATA] Webcam acilamadi. Kamerayi baska uygulama kullaniyor olabilir; kapatip tekrar deneyin.")
        return
    cap.set(cv2.CAP_PROP_FPS, 30)
    stable_fire = 0
    STABLE_FRAMES = 6  # alarm icin ardisik tespit sayisi (3'ten yukseltildi: anlik yanlis alarmlari eler)
    MIN_ALARM_INTERVAL = 5.0
    FIRE_CLEAR_SECONDS = 15
    INFERENCE_EVERY_N = 2
    frame_idx = 0
    last_results = None
    last_fire_count = 0
    fps_times = []
    had_fire_recently = False
    no_fire_since = None
    server_mode = bool(getattr(globals().get('Args', None), 'server', False))
    show_window = (not server_mode) or bool(getattr(globals().get('Args', None), 'show', False))
    read_fail = 0
    while True:
        if cap is None:
            time.sleep(1.0)
            cap = _open_webcam()
            read_fail += 1
            if cap is None and read_fail > 50:
                break
            continue
        ret, frame = cap.read()
        if not ret:
            read_fail += 1
            if server_mode and read_fail <= 50:
                print(f"[Kamera] Kare okunamadi ({read_fail}/50), yeniden aciliyor...")
                cap.release()
                time.sleep(1.0)
                cap = _open_webcam()
                continue
            break
        read_fail = 0
        frame_idx += 1
        run_inference = (frame_idx % INFERENCE_EVERY_N == 1)
        start = time.time()
        if run_inference:
            results = y8(frame, conf=conf, device=device, verbose=False)
            last_results = results
            fire_count = 0
            if len(results) > 0:
                r = results[0]
                for box in r.boxes:
                    cls_id = int(box.cls[0].item())
                    if cls_id != 0:
                        continue
                    fire_count += 1
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    confv = float(box.conf[0].item())
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    label = f"fire {confv:.2f}"
                    cv2.putText(frame, label, (x1, max(0, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            last_fire_count = fire_count
        else:
            if last_results is not None and len(last_results) > 0:
                r = last_results[0]
                for box in r.boxes:
                    cls_id = int(box.cls[0].item())
                    if cls_id != 0:
                        continue
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    confv = float(box.conf[0].item())
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, f"fire {confv:.2f}", (x1, max(0, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            fire_count = last_fire_count
        fps_times.append(time.time() - start)
        if len(fps_times) > 30:
            fps_times.pop(0)
        fps = 1.0 / (sum(fps_times) / len(fps_times)) if fps_times else 0
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(frame, f"Fire count: {fire_count}", (10, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        if device == 0:
            cv2.putText(frame, "GPU", (frame.shape[1] - 50, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        # Yangin ard arda tespit edilirse: kamera uyari sesi + mobil bildirim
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
            globals()["_last_alarm"] = now
            ServerState.push_event({"type": "fire_detected", "agreed": fire_count, "solo": fire_count, "timestamp": now})
            send_push_notifications(fire_count, fire_count)
            try:
                beep(1000, 400)
            except Exception:
                pass
            cv2.putText(frame, "YANGIN UYARISI!", (frame.shape[1]//2 - 120, frame.shape[0]//2), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if ok:
            ServerState.update_frame(jpg.tobytes())
        if show_window:
            cv2.imshow("Forest Fire Detection - Webcam", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord("q"):
                break
    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()

def run_webcam_hybrid(model_path, conf, world_size="s"):
    y8 = YOLO(model_path)
    yw = load_world(world_size)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Webcam acilamadi")
        return
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_src = cap.get(cv2.CAP_PROP_FPS)
    recording = False
    writer = None
    out_path = None
    base_dir = save_dir() / "webcam"
    base_dir.mkdir(parents=True, exist_ok=True)
    ServerState.start()  # ensure server state initialized
    global _exclude_mask
    try:
        roi_path = getattr(globals().get('Args', None), 'roi_json', None)
        _exclude_mask = _build_exclude_mask(w, h, roi_path)
    except Exception:
        _exclude_mask = None
    def _iou(a, b):
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)
        iw = max(0, ix2 - ix1)
        ih = max(0, iy2 - iy1)
        inter = iw * ih
        a_area = max(0, (ax2 - ax1)) * max(0, (ay2 - ay1))
        b_area = max(0, (bx2 - bx1)) * max(0, (by2 - by1))
        union = a_area + b_area - inter
        return inter / union if union > 0 else 0.0
    stable = 0
    stable_agreed = 0
    stable_solo = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        start = time.time()
        Runtime["world_conf"] = getattr(globals().get('Args', None), 'world_conf', Runtime["world_conf"])
        Runtime["agree_iou"] = getattr(globals().get('Args', None), 'agree_iou', Runtime["agree_iou"])
        Runtime["min_area"] = getattr(globals().get('Args', None), 'min_area', Runtime["min_area"])
        Runtime["stable_frames"] = getattr(globals().get('Args', None), 'stable_frames', Runtime["stable_frames"])
        wr = yw.predict(source=frame, conf=Runtime["world_conf"], verbose=False)
        yr = y8(frame, conf=conf)
        end = time.time()
        fire_count = 0
        agreed_fire = 0
        solo_fire = 0
        world_boxes = []
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        if len(wr) > 0:
            wb = wr[0].boxes
            for box in wb:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                confv = float(box.conf[0].item())
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(frame, f"World {confv:.2f}", (x1, max(0, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
                world_boxes.append((x1, y1, x2, y2))
        if len(yr) > 0:
            r = yr[0]
            for box in r.boxes:
                cls_id = int(box.cls[0].item())
                if cls_id != 0:
                    continue
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                confv = float(box.conf[0].item())
                # clamp to frame bounds
                x1 = max(0, min(x1, w - 1))
                y1 = max(0, min(y1, h - 1))
                x2 = max(0, min(x2, w))
                y2 = max(0, min(y2, h))
                if x2 <= x1 + 1 or y2 <= y1 + 1:
                    continue
                area = (x2 - x1) * (y2 - y1)
                if area < Runtime["min_area"]:
                    continue
                if _exclude_mask is not None:
                    cx = (x1 + x2) // 2
                    cy = (y1 + y2) // 2
                    if 0 <= cx < w and 0 <= cy < h and _exclude_mask[cy, cx] == 255:
                        continue
                h_low1 = (0, 100, 150)
                h_high1 = (30, 255, 255)
                mask1 = cv2.inRange(hsv[y1:y2, x1:x2], h_low1, h_high1)
                h_low2 = (160, 100, 150)
                h_high2 = (180, 255, 255)
                mask2 = cv2.inRange(hsv[y1:y2, x1:x2], h_low2, h_high2)
                total = max(1, (y2 - y1) * (x2 - x1))
                ratio = float((cv2.countNonZero(mask1) + cv2.countNonZero(mask2)) / total)
                Runtime["min_color_ratio"] = getattr(globals().get('Args', None), 'min_color_ratio', Runtime["min_color_ratio"])
                if ratio < Runtime["min_color_ratio"]:
                    continue
                fire_count += 1
                agree_ok = False
                for wb in world_boxes:
                    if _iou((x1, y1, x2, y2), wb) >= Runtime["agree_iou"]:
                        agree_ok = True
                        break
                if agree_ok:
                    agreed_fire += 1
                elif confv >= Runtime["solo_conf"]:
                    solo_fire += 1
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
                cv2.putText(frame, f"Fire {confv:.2f}", (x1, max(0, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        fps = 1.0 / max(1e-6, end - start)
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(frame, f"Fire count: {fire_count}", (10, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(frame, f"Agreed: {agreed_fire} Solo: {solo_fire}", (10, frame.shape[0] - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        ok, jpg = cv2.imencode(".jpg", frame)
        if ok:
            ServerState.update_frame(jpg.tobytes())
        if agreed_fire > 0:
            stable_agreed += 1
        else:
            stable_agreed = 0
        if solo_fire > 0:
            stable_solo += 1
        else:
            stable_solo = 0
        Runtime["stable_frames"] = getattr(globals().get('Args', None), 'stable_frames', Runtime["stable_frames"])
        Runtime["min_alarm_interval"] = getattr(globals().get('Args', None), 'min_alarm_interval', Runtime["min_alarm_interval"])
        now = time.time()
        if (stable_agreed >= Runtime["stable_frames"] or stable_solo >= Runtime["stable_frames"]) and (now - _last_alarm) >= Runtime["min_alarm_interval"]:
            beep(1000, 400)
            ServerState.push_event({"type": "fire_detected", "agreed": agreed_fire, "solo": solo_fire, "timestamp": now})
            send_push_notifications(agreed_fire, solo_fire)
            stable_agreed = 0
            stable_solo = 0
            globals()["_last_alarm"] = now
        if recording:
            cv2.putText(frame, "REC", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            if writer:
                writer.write(frame)
        cv2.imshow("Forest Fire Detection - Webcam (Hybrid)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("r"):
            if not recording:
                ts = time.strftime("%Y%m%d_%H%M%S")
                out_path = base_dir / f"hybrid_webcam_{ts}.mp4"
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(out_path), fourcc, fps_src if fps_src and fps_src > 0 else 25.0, (w, h))
                if not writer or not writer.isOpened():
                    out_path = base_dir / f"hybrid_webcam_{ts}.avi"
                    fourcc = cv2.VideoWriter_fourcc(*"XVID")
                    writer = cv2.VideoWriter(str(out_path), fourcc, fps_src if fps_src and fps_src > 0 else 25.0, (w, h))
                recording = True
                print(f"Kayit basladi: {out_path}")
            else:
                recording = False
                if writer:
                    writer.release()
                    writer = None
                    print(f"Kayit tamamlandi: {out_path}")
                out_path = None
        elif key == ord("s"):
            ts = time.strftime("%Y%m%d_%H%M%S")
            img_out = base_dir / f"snapshot_{ts}.jpg"
            cv2.imwrite(str(img_out), frame)
            print(f"Snapshot kaydedildi: {img_out}")
        if key == 27 or key == ord("q"):
            break
    cap.release()
    if writer:
        writer.release()
        print(f"Kayit tamamlandi: {out_path}")
    cv2.destroyAllWindows()

def save_dir():
    d = Path("runs/detect/hybrid")
    d.mkdir(parents=True, exist_ok=True)
    return d

def run_image_hybrid(model_path, source, conf, show, save, world_size="s"):
    y8 = YOLO(model_path)
    yw = load_world(world_size)
    img = cv2.imread(source)
    if img is None:
        print("Goruntu acilamadi")
        return
    wr = yw.predict(source=img, conf=Args.world_conf if 'Args' in globals() else 0.3, verbose=False)
    yr = y8(img, conf=conf)
    if len(wr) > 0:
        wb = wr[0].boxes
        for box in wb:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            confv = float(box.conf[0].item())
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(img, f"World {confv:.2f}", (x1, max(0, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
    if len(yr) > 0:
        r = yr[0]
        for box in r.boxes:
            cls_id = int(box.cls[0].item())
            if cls_id != 0:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            confv = float(box.conf[0].item())
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.putText(img, f"Fire {confv:.2f}", (x1, max(0, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    if show:
        cv2.imshow("Hybrid Image", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    if save:
        out = save_dir() / f"hybrid_{Path(source).stem}.jpg"
        cv2.imwrite(str(out), img)
        print(f"Kaydedildi: {out}")

def run_video_hybrid(model_path, source, conf, show, save, fmt="mp4", world_size="s"):
    y8 = YOLO(model_path)
    yw = load_world(world_size)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print("Video acilamadi")
        return
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    writer = None
    out_path = None
    if save:
        if fmt == "mp4":
            out_path = save_dir() / f"hybrid_{Path(source).stem}.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_path), fourcc, fps if fps > 0 else 25.0, (w, h))
            if not writer or not writer.isOpened():
                out_path = save_dir() / f"hybrid_{Path(source).stem}.avi"
                fourcc = cv2.VideoWriter_fourcc(*"XVID")
                writer = cv2.VideoWriter(str(out_path), fourcc, fps if fps > 0 else 25.0, (w, h))
        else:
            out_path = save_dir() / f"hybrid_{Path(source).stem}.avi"
            fourcc = cv2.VideoWriter_fourcc(*"XVID")
            writer = cv2.VideoWriter(str(out_path), fourcc, fps if fps > 0 else 25.0, (w, h))
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        wr = yw.predict(source=frame, conf=Args.world_conf if 'Args' in globals() else 0.3, verbose=False)
        yr = y8(frame, conf=conf)
        if len(wr) > 0:
            wb = wr[0].boxes
            for box in wb:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                confv = float(box.conf[0].item())
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(frame, f"World {confv:.2f}", (x1, max(0, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        if len(yr) > 0:
            r = yr[0]
            for box in r.boxes:
                cls_id = int(box.cls[0].item())
                if cls_id != 0:
                    continue
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                confv = float(box.conf[0].item())
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
                cv2.putText(frame, f"Fire {confv:.2f}", (x1, max(0, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        if show:
            cv2.imshow("Hybrid Video", frame)
            if (cv2.waitKey(1) & 0xFF) in [27, ord("q")]:
                break
        if writer:
            writer.write(frame)
    cap.release()
    if writer:
        writer.release()
        print(f"Kaydedildi: {out_path}")
    cv2.destroyAllWindows()

def main():
    args = parse_args()
    globals()['Args'] = args
    Runtime["world_conf"] = args.world_conf
    Runtime["agree_iou"] = args.agree_iou
    Runtime["min_area"] = args.min_area
    Runtime["stable_frames"] = args.stable_frames
    Runtime["min_color_ratio"] = getattr(args, "min_color_ratio", Runtime["min_color_ratio"])
    Runtime["min_alarm_interval"] = getattr(args, "min_alarm_interval", Runtime["min_alarm_interval"])
    Runtime["solo_conf"] = getattr(args, "solo_conf", Runtime["solo_conf"])
    src = args.source
    if args.server:
        ServerState.start()
        if _init_firebase():
            print("[Push] Firebase Admin baslatildi; FCM ile bildirim gonderilecek.")
        else:
            print("[Push] Firebase Admin yok - firebase-service-account.json YOLO klasorunde var mi? FCM token ile kapaliyken bildirim icin gerekli.")
        WebServer.start(port=args.port)
    if args.mode == "yolo8":
        if src == "0" or src == "webcam" or (src.isdigit() and int(src) == 0):
            run_webcam_yolo8(args.model, args.conf)
        else:
            run_predict(args.model, src, args.show, args.save)
    elif args.mode == "hybrid":
        if src == "0" or src == "webcam" or (src.isdigit() and int(src) == 0):
            if args.server:
                WebServer.start(port=args.port)
            run_webcam_hybrid(args.model, args.conf, args.world_size)
        else:
            if Path(src).suffix.lower() in [".mp4", ".avi", ".mov", ".mkv"]:
                run_video_hybrid(args.model, src, args.conf, args.show, args.save, args.format, args.world_size)
            else:
                run_image_hybrid(args.model, src, args.conf, args.show, args.save, args.world_size)
    elif args.mode == "world":
        yw = load_world(args.world_size)
        yw.predict(source=src, conf=0.2, show=args.show, save=args.save, verbose=False)

if __name__ == "__main__":
    main()
    # Sunucu modunda kamera dongusu bitse bile API ayakta kalsin (Ctrl-C ile cik)
    if globals().get('Args') is not None and Args.server:
        print("[Sunucu] Kamera dongusu bitti; API acik kaliyor. Cikmak icin Ctrl-C.")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
