import onnxruntime as ort
import numpy as np
import cv2
import os

MODEL_PATH = r"c:\humanfacerecongnation\models\emotion-ferplus.onnx"

if not os.path.exists(MODEL_PATH):
    print("Model not found!")
    exit(1)

session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
emotions = ['neutral', 'happy', 'surprise', 'sad', 'angry', 'disgust', 'fear', 'contempt']

# Create a dummy "smiling face" - we can make a white canvas and draw a circle and smile on it
img = np.zeros((100, 100), dtype=np.uint8) + 50 # grey background
cv2.circle(img, (50, 50), 40, 255, -1) # face circle
cv2.circle(img, (35, 40), 5, 0, -1) # left eye
cv2.circle(img, (65, 40), 5, 0, -1) # right eye
cv2.ellipse(img, (50, 60), (20, 15), 0, 0, 180, 0, 5) # smile

# Let's save it to see
cv2.imwrite("scratch/smile_test.png", img)

# Preprocess method 1: 0-255 range (raw pixels)
crop1 = cv2.resize(img, (64, 64)).astype(np.float32)
inp1 = crop1.reshape(1, 1, 64, 64)

# Preprocess method 2: Mean/std normalized (as in original app.py)
crop2 = cv2.resize(img, (64, 64)).astype(np.float32)
crop2 = (crop2 - crop2.mean()) / (crop2.std() + 1e-6)
inp2 = crop2.reshape(1, 1, 64, 64)

# Preprocess method 3: scaled 0-1 range
crop3 = cv2.resize(img, (64, 64)).astype(np.float32) / 255.0
inp3 = crop3.reshape(1, 1, 64, 64)

def run_inf(inp, name):
    out = session.run(None, {input_name: inp})[0][0]
    # Softmax
    out = out - out.max()
    probs = np.exp(out) / np.exp(out).sum()
    scores = {emotions[i]: float(probs[i] * 100) for i in range(8)}
    dominant = max(scores, key=scores.get)
    print(f"[{name}] Dominant: {dominant} | Scores: { {k: round(v, 1) for k, v in scores.items()} }")

run_inf(inp1, "0-255 raw")
run_inf(inp2, "mean-std normalized")
run_inf(inp3, "0-1 normalized")
