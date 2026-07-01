"""
Human Emotion Detection - Desktop Webcam Window
Pure OpenCV - No TensorFlow / DeepFace needed
Works on Python 3.14+
Run: python emotion_detector.py
Press Q to quit.
"""

import cv2
import numpy as np
import time

EMOTION_COLORS = {
    "happy":    (0, 230, 118),
    "sad":      (235, 165, 66),
    "angry":    (80, 83, 239),
    "fear":     (188, 71, 171),
    "surprise": (38, 167, 255),
    "disgust":  (154, 166, 38),
    "neutral":  (164, 164, 144),
}

EMOTION_LABELS = {
    "happy":    "HAPPY :)",
    "sad":      "SAD :(",
    "angry":    "ANGRY >:(",
    "fear":     "FEAR D:",
    "surprise": "SURPRISE :O",
    "disgust":  "DISGUST >.<",
    "neutral":  "NEUTRAL :|",
}

face_cascade  = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_smile.xml")
eye_cascade   = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")


def analyze_emotion(face_gray):
    h, w = face_gray.shape
    scores = {e: 0.0 for e in EMOTION_LABELS}

    # Smile
    smiles = smile_cascade.detectMultiScale(face_gray[h//2:, :], 1.7, 22, minSize=(25, 25))
    smile_score = min(len(smiles) * 40.0, 90.0)

    # Eyes
    eyes = eye_cascade.detectMultiScale(face_gray[:h//2, :], 1.1, 5, minSize=(20, 20))
    eye_count = len(eyes)

    # Stats
    mean_val = np.mean(face_gray)
    std_val  = np.std(face_gray)
    lap_mean = np.mean(np.abs(cv2.Laplacian(face_gray, cv2.CV_64F)))

    top_mean    = np.mean(face_gray[:h//3, :])
    middle_mean = np.mean(face_gray[h//3:2*h//3, :])
    bottom_mean = np.mean(face_gray[2*h//3:, :])

    left_mean  = np.mean(face_gray[:, :w//2])
    right_mean = np.mean(face_gray[:, w//2:])
    asymmetry  = abs(left_mean - right_mean)

    # Score each emotion
    scores["happy"]    = smile_score + 10 if smile_score > 30 else max(0, smile_score - 10)
    scores["angry"]    = min(30 + lap_mean * 1.5, 80) if lap_mean > 12 and mean_val < 120 else max(0, lap_mean * 0.5 - 5)
    scores["sad"]      = min(40 + (40 - std_val), 75) if std_val < 40 and bottom_mean < middle_mean - 3 else max(0, 20 - std_val * 0.3)
    scores["surprise"] = min(50 + std_val * 0.5, 80) if eye_count >= 2 and mean_val > 130 else max(0, std_val * 0.3 - 5)
    scores["fear"]     = min(30 + lap_mean, 70) if eye_count >= 2 and mean_val < 100 else max(0, 10 - mean_val * 0.05)
    scores["disgust"]  = min(20 + asymmetry * 2, 60) if asymmetry > 8 and lap_mean > 8 else max(0, asymmetry * 0.5)

    max_other = max(scores[e] for e in scores if e != "neutral")
    scores["neutral"] = 100 - max_other if max_other < 35 else max(0, 100 - max_other * 1.2)

    total = sum(scores.values())
    if total > 0:
        scores = {k: round((v / total) * 100, 1) for k, v in scores.items()}

    return max(scores, key=scores.get), scores


def draw_rounded_rect(img, pt1, pt2, color, thickness, radius=12):
    x1, y1 = pt1
    x2, y2 = pt2
    cv2.line(img, (x1+radius, y1), (x2-radius, y1), color, thickness)
    cv2.line(img, (x1+radius, y2), (x2-radius, y2), color, thickness)
    cv2.line(img, (x1, y1+radius), (x1, y2-radius), color, thickness)
    cv2.line(img, (x2, y1+radius), (x2, y2-radius), color, thickness)
    cv2.ellipse(img, (x1+radius, y1+radius), (radius, radius), 180, 0, 90, color, thickness)
    cv2.ellipse(img, (x2-radius, y1+radius), (radius, radius), 270, 0, 90, color, thickness)
    cv2.ellipse(img, (x1+radius, y2-radius), (radius, radius),  90, 0, 90, color, thickness)
    cv2.ellipse(img, (x2-radius, y2-radius), (radius, radius),   0, 0, 90, color, thickness)


def draw_emotion_bars(frame, scores, x, y):
    BAR_W, BAR_H, GAP = 190, 16, 5
    for i, (em, score) in enumerate(sorted(scores.items(), key=lambda k: k[1], reverse=True)):
        by = y + i * (BAR_H + GAP)
        if by + BAR_H > frame.shape[0] - 10:
            break
        col = EMOTION_COLORS.get(em, (164, 164, 144))
        cv2.rectangle(frame, (x, by), (x + BAR_W, by + BAR_H), (40, 40, 50), -1)
        fill = int((score / 100.0) * BAR_W)
        cv2.rectangle(frame, (x, by), (x + fill, by + BAR_H), col, -1)
        txt = f"{em[:7].capitalize()} {score:.0f}%"
        cv2.putText(frame, txt, (x + 5, by + BAR_H - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)


def run():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Webcam nahi mila!")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 854)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    last_dominant = "neutral"
    last_scores   = {}
    frame_idx     = 0
    fps_t = time.time()
    fps   = 0.0

    print("[INFO] Press Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        frame_idx += 1

        if frame_idx % 30 == 0:
            fps   = 30 / (time.time() - fps_t)
            fps_t = time.time()

        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray  = cv2.equalizeHist(gray)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))

        if frame_idx % 3 == 0 and len(faces) > 0:
            x, y, w, h = faces[0]
            face_gray = gray[y:y+h, x:x+w]
            last_dominant, last_scores = analyze_emotion(face_gray)

        for (x, y, w, h) in faces:
            color = EMOTION_COLORS.get(last_dominant, (164, 164, 144))
            label = EMOTION_LABELS.get(last_dominant, last_dominant.upper())

            overlay = frame.copy()
            cv2.rectangle(overlay, (x, y), (x+w, y+h), color, -1)
            cv2.addWeighted(overlay, 0.08, frame, 0.92, 0, frame)

            draw_rounded_rect(frame, (x, y), (x+w, y+h), color, 2, 14)
            cl = 20
            for cx, cy, dx, dy in [(x,y,1,1),(x+w,y,-1,1),(x,y+h,1,-1),(x+w,y+h,-1,-1)]:
                cv2.line(frame, (cx, cy), (cx+dx*cl, cy), color, 3)
                cv2.line(frame, (cx, cy), (cx, cy+dy*cl), color, 3)

            (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.62, 1)
            py1 = max(y - 36, 0)
            py2 = py1 + 28
            cv2.rectangle(frame, (x, py1), (x + tw + 14, py2), color, -1)
            cv2.putText(frame, label, (x+7, py2-7),
                        cv2.FONT_HERSHEY_DUPLEX, 0.62, (0, 0, 0), 1, cv2.LINE_AA)

            if last_scores:
                bx = x + w + 10
                if bx + 200 < frame.shape[1]:
                    draw_emotion_bars(frame, last_scores, bx, y)

        # Top HUD
        hud = np.zeros((44, frame.shape[1], 3), dtype=np.uint8)
        hud[:] = (18, 18, 26)
        frame[0:44] = cv2.addWeighted(frame[0:44], 0.2, hud, 0.8, 0)
        cv2.putText(frame, "EMOTION AI", (12, 29),
                    cv2.FONT_HERSHEY_DUPLEX, 0.9, (0, 200, 255), 2, cv2.LINE_AA)
        info = f"FPS:{fps:.0f}  Faces:{len(faces)}"
        (iw, _), _ = cv2.getTextSize(info, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.putText(frame, info, (frame.shape[1]-iw-12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 255, 150), 1, cv2.LINE_AA)

        # Bottom bar
        bot = np.zeros((26, frame.shape[1], 3), dtype=np.uint8)
        bot[:] = (18, 18, 26)
        frame[-26:] = cv2.addWeighted(frame[-26:], 0.2, bot, 0.8, 0)
        cv2.putText(frame, "Press Q to quit  |  Pure OpenCV - No TensorFlow",
                    (10, frame.shape[0]-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.43, (100, 100, 120), 1, cv2.LINE_AA)

        cv2.imshow("Emotion AI - Desktop", frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("\n[INFO] Closed.")


if __name__ == "__main__":
    run()
