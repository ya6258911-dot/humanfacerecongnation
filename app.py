"""
Human Emotion Detection System - Web App
Flask + SocketIO + ONNX FER+ Model (Real AI, No TensorFlow!)
Works perfectly on Python 3.14+
"""

import cv2
import numpy as np
import base64
import threading
import time
import os
import urllib.request
from flask import Flask, render_template
from flask_socketio import SocketIO, emit

app = Flask(__name__)
app.config["SECRET_KEY"] = "emotion_secret_2024"
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

# ── Emotion config ──────────────────────────────────────────────────────────
# FER+ model output order
EMOTIONS = ["neutral", "happy", "surprise", "sad", "angry", "disgust", "fear", "contempt"]

EMOTION_COLORS_HEX = {
    "happy":    "#00e676",
    "sad":      "#42a5f5",
    "angry":    "#ef5350",
    "fear":     "#ab47bc",
    "surprise": "#ffa726",
    "disgust":  "#26a69a",
    "neutral":  "#90a4ae",
    "contempt": "#ff7043",
}

EMOTION_EMOJI = {
    "happy":    "😊",
    "sad":      "😢",
    "angry":    "😠",
    "fear":     "😨",
    "surprise": "😲",
    "disgust":  "🤢",
    "neutral":  "😐",
    "contempt": "😤",
}

EMOTION_COLORS_BGR = {
    "happy":    (0, 230, 118),
    "sad":      (235, 165, 66),
    "angry":    (80, 83, 239),
    "fear":     (188, 71, 171),
    "surprise": (38, 167, 255),
    "disgust":  (154, 166, 38),
    "neutral":  (164, 164, 144),
    "contempt": (48, 112, 255),
}

# ── State ───────────────────────────────────────────────────────────────────
camera_running = False
cap            = None
thread_lock    = threading.Lock()

# ── ONNX Model ──────────────────────────────────────────────────────────────
MODEL_DIR  = os.path.join(os.path.dirname(__file__), "models")
MODEL_PATH = os.path.join(MODEL_DIR, "emotion-ferplus.onnx")
MODEL_URL  = "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx"

ort_session = None

def download_model():
    """Download ONNX model if not present."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    if os.path.exists(MODEL_PATH):
        print(f"  [OK] Model found: {MODEL_PATH}")
        return True
    print(f"  [INFO] Downloading emotion model (~8MB)...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print(f"  [OK] Model downloaded!")
        return True
    except Exception as e:
        print(f"  [ERROR] Download failed: {e}")
        return False

def load_model():
    """Load ONNX model."""
    global ort_session
    try:
        import onnxruntime as ort
        ort_session = ort.InferenceSession(MODEL_PATH,
                        providers=["CPUExecutionProvider"])
        print("  [OK] Emotion AI model loaded!")
        return True
    except Exception as e:
        print(f"  [ERROR] Model load failed: {e}")
        return False

def preprocess_face(face_bgr):
    """Preprocess face for FER+ model: 64x64 grayscale float32."""
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (64, 64))
    gray = gray.astype(np.float32)
    # Shape: (1, 1, 64, 64)
    return gray.reshape(1, 1, 64, 64)

def predict_emotion(face_bgr):
    """Run ONNX inference and return (dominant, scores_dict)."""
    global ort_session
    if ort_session is None:
        return "neutral", {e: (100.0 if e == "neutral" else 0.0) for e in EMOTIONS}
    try:
        inp   = preprocess_face(face_bgr)
        name  = ort_session.get_inputs()[0].name
        out   = ort_session.run(None, {name: inp})[0][0]  # shape (8,)

        # Softmax
        out   = out - out.max()
        probs = np.exp(out) / np.exp(out).sum()
        probs = (probs * 100).round(1)

        scores = {EMOTIONS[i]: float(probs[i]) for i in range(len(EMOTIONS))}
        dominant = max(scores, key=scores.get)
        return dominant, scores
    except Exception as e:
        return "neutral", {e: (100.0 if e == "neutral" else 0.0) for e in EMOTIONS}

# ── OpenCV helpers ───────────────────────────────────────────────────────────
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

def draw_rounded_rect(img, pt1, pt2, color, thickness, radius=12):
    x1, y1 = pt1; x2, y2 = pt2
    cv2.line(img, (x1+radius, y1), (x2-radius, y1), color, thickness)
    cv2.line(img, (x1+radius, y2), (x2-radius, y2), color, thickness)
    cv2.line(img, (x1, y1+radius), (x1, y2-radius), color, thickness)
    cv2.line(img, (x2, y1+radius), (x2, y2-radius), color, thickness)
    cv2.ellipse(img, (x1+radius, y1+radius), (radius,radius), 180, 0, 90, color, thickness)
    cv2.ellipse(img, (x2-radius, y1+radius), (radius,radius), 270, 0, 90, color, thickness)
    cv2.ellipse(img, (x1+radius, y2-radius), (radius,radius),  90, 0, 90, color, thickness)
    cv2.ellipse(img, (x2-radius, y2-radius), (radius,radius),   0, 0, 90, color, thickness)

# ── Camera worker ────────────────────────────────────────────────────────────
def camera_worker():
    global camera_running, cap

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  854)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        socketio.emit("error", {"msg": "Webcam nahi mila. Camera connect karo."})
        camera_running = False
        return

    last_dominant = "neutral"
    last_scores   = {e: (100.0 if e == "neutral" else 0.0) for e in EMOTIONS}
    frame_idx     = 0
    fps_counter   = 0
    fps_timer     = time.time()
    fps_val       = 0.0
    analyze_every = 3

    socketio.emit("status", {"msg": "Camera started", "running": True})

    while camera_running:
        ret, frame = cap.read()
        if not ret:
            break

        frame       = cv2.flip(frame, 1)
        frame_idx  += 1
        fps_counter += 1

        if fps_counter >= 20:
            fps_val     = fps_counter / (time.time() - fps_timer)
            fps_counter = 0
            fps_timer   = time.time()

        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80)
        )

        # ── AI emotion analysis ───────────────────────────────────────────
        if frame_idx % analyze_every == 0 and len(faces) > 0:
            x, y, w, h = faces[0]
            pad = 15
            x1 = max(0, x-pad); y1 = max(0, y-pad)
            x2 = min(frame.shape[1], x+w+pad)
            y2 = min(frame.shape[0], y+h+pad)
            face_crop = frame[y1:y2, x1:x2]

            last_dominant, last_scores = predict_emotion(face_crop)

            # Keep only 7 main emotions for UI
            display_scores = {k: v for k, v in last_scores.items()
                              if k in EMOTION_EMOJI}

            socketio.emit("emotion_data", {
                "dominant": last_dominant,
                "emoji":    EMOTION_EMOJI.get(last_dominant, "😐"),
                "color":    EMOTION_COLORS_HEX.get(last_dominant, "#90a4ae"),
                "scores":   display_scores,
                "age":      "—",
                "gender":   "—",
                "fps":      round(fps_val, 1),
                "faces":    len(faces),
            })

        # ── Draw overlay ──────────────────────────────────────────────────
        overlay = frame.copy()
        for (x, y, w, h) in faces:
            color = EMOTION_COLORS_BGR.get(last_dominant, (164, 164, 144))
            label = EMOTION_EMOJI.get(last_dominant, "") + " " + last_dominant.upper()

            cv2.rectangle(overlay, (x, y), (x+w, y+h), color, -1)
            cv2.addWeighted(overlay, 0.12, frame, 0.88, 0, frame)

            draw_rounded_rect(frame, (x, y), (x+w, y+h), color, 2, 14)

            cl = 18
            for cx, cy, dx, dy in [(x,y,1,1),(x+w,y,-1,1),(x,y+h,1,-1),(x+w,y+h,-1,-1)]:
                cv2.line(frame, (cx, cy), (cx+dx*cl, cy), color, 3)
                cv2.line(frame, (cx, cy), (cx, cy+dy*cl), color, 3)

            (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.6, 1)
            py1 = y - 34; py2 = y - 4
            if py1 < 0:
                py1, py2 = y+h+4, y+h+34
            cv2.rectangle(frame, (x, py1), (x+tw+16, py2), color, -1)
            cv2.putText(frame, label, (x+8, py2-8),
                        cv2.FONT_HERSHEY_DUPLEX, 0.6, (0,0,0), 1, cv2.LINE_AA)

            # Confidence bar under label
            conf = last_scores.get(last_dominant, 0)
            bar_w = int((conf / 100.0) * w)
            cv2.rectangle(frame, (x, py2+2), (x+w, py2+8), (50,50,50), -1)
            cv2.rectangle(frame, (x, py2+2), (x+bar_w, py2+8), color, -1)

        # ── Top HUD ───────────────────────────────────────────────────────
        bar = np.zeros((44, frame.shape[1], 3), dtype=np.uint8)
        bar[:] = (20, 20, 30)
        frame[0:44] = cv2.addWeighted(frame[0:44], 0.25, bar, 0.75, 0)
        cv2.putText(frame, "EMOTION AI", (12, 30),
                    cv2.FONT_HERSHEY_DUPLEX, 0.85, (0,200,255), 2, cv2.LINE_AA)
        fps_txt = f"FPS {fps_val:.0f}   Faces {len(faces)}"
        (fw, _), _ = cv2.getTextSize(fps_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.putText(frame, fps_txt, (frame.shape[1]-fw-12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150,255,150), 1, cv2.LINE_AA)

        # ── Bottom bar ────────────────────────────────────────────────────
        bbar = np.zeros((28, frame.shape[1], 3), dtype=np.uint8)
        bbar[:] = (20, 20, 30)
        frame[-28:] = cv2.addWeighted(frame[-28:], 0.25, bbar, 0.75, 0)
        cv2.putText(frame, "Powered by FER+ ONNX AI Model",
                    (8, frame.shape[0]-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100,100,120), 1, cv2.LINE_AA)

        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        b64 = base64.b64encode(buf).decode("utf-8")
        socketio.emit("frame", {"img": b64})
        time.sleep(0.01)

    cap.release()
    cap = None
    socketio.emit("status", {"msg": "Camera stopped", "running": False})


# ── SocketIO events ──────────────────────────────────────────────────────────
@socketio.on("start_camera")
def handle_start():
    global camera_running
    with thread_lock:
        if not camera_running:
            camera_running = True
            socketio.start_background_task(camera_worker)
            emit("status", {"msg": "Starting camera...", "running": True})
        else:
            emit("status", {"msg": "Camera already running", "running": True})

@socketio.on("stop_camera")
def handle_stop():
    global camera_running
    camera_running = False
    emit("status", {"msg": "Stopping camera...", "running": False})

@socketio.on("disconnect")
def handle_disconnect():
    global camera_running
    camera_running = False

@socketio.on("process_face")
def handle_process_face(data):
    """Process a face crop received from the client-side webcam."""
    try:
        b64_data = data.get("img")
        if not b64_data:
            return
        
        # Decode base64 image
        if "," in b64_data:
            b64_data = b64_data.split(",")[1]
        img_bytes = base64.b64decode(b64_data)
        nparr = np.frombuffer(img_bytes, np.uint8)
        face_crop = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if face_crop is None:
            return

        dominant, scores = predict_emotion(face_crop)
        
        # Keep only main emotions for UI
        display_scores = {k: v for k, v in scores.items() if k in EMOTION_EMOJI}
        
        emit("emotion_data", {
            "dominant": dominant,
            "emoji":    EMOTION_EMOJI.get(dominant, "😐"),
            "color":    EMOTION_COLORS_HEX.get(dominant, "#90a4ae"),
            "scores":   display_scores,
            "age":      "—",
            "gender":   "—",
            "faces":    1,
        })
    except Exception as e:
        print(f"Error in process_face: {e}")

# ── Routes ───────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


if __name__ == "__main__":
    print("\n" + "="*50)
    print("  Emotion Detection - FER+ AI Model")
    print("  Open: http://localhost:5000")
    print("="*50)

    # Download model if needed
    if not os.path.exists(MODEL_PATH):
        ok = download_model()
        if not ok:
            print("\n[!] Model download failed. Check internet.")
            exit(1)

    # Load model
    if not load_model():
        print("\n[!] Could not load model.")
        exit(1)

    print("\n  Ready! Open http://localhost:5000\n")
    socketio.run(app, host="0.0.0.0", port=5000, debug=False, allow_unsafe_werkzeug=True)
