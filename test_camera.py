"""
QUICK TEST - Sirf webcam check karne ke liye
Deepface ya numpy ki zaroorat nahi
Run: python test_camera.py
"""

import sys

print("=" * 50)
print("  EMOTION AI - Quick Test")
print("=" * 50)

# Step 1: Check opencv
print("\n[1/3] OpenCV check kar raha hoon...")
try:
    import cv2
    print(f"  ✓ OpenCV installed: v{cv2.__version__}")
except ImportError:
    print("  ✗ OpenCV NOT installed!")
    print("  FIX: pip install opencv-python --user")
    sys.exit(1)

# Step 2: Check numpy
print("\n[2/3] NumPy check kar raha hoon...")
try:
    import numpy as np
    print(f"  ✓ NumPy installed: v{np.__version__}")
except ImportError:
    print("  ✗ NumPy NOT installed!")
    print("  FIX: pip install numpy --user")
    sys.exit(1)

# Step 3: Webcam test
print("\n[3/3] Webcam open kar raha hoon...")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("  ✗ Webcam nahi mila! Camera connect karo.")
    sys.exit(1)

print("  ✓ Webcam found!")
print("\n" + "=" * 50)
print("  Webcam window khul rahi hai...")
print("  Q press karo band karne ke liye")
print("=" * 50 + "\n")

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Frame nahi aaya!")
        break

    frame = cv2.flip(frame, 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, "Face Detected!", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Status bar
    status = f"Faces: {len(faces)}  |  Press Q to quit"
    cv2.putText(frame, status, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)

    if len(faces) > 0:
        msg = "✓ Face detection KAM KAR RAHA HAI!"
        cv2.putText(frame, msg, (10, frame.shape[0]-15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 100), 2)

    cv2.imshow("Emotion AI - Camera Test (Q = quit)", frame)

    if cv2.waitKey(1) & 0xFF in (ord('q'), ord('Q'), 27):
        break

cap.release()
cv2.destroyAllWindows()
print("\n✓ Test complete! Webcam kaam kar raha hai.")
print("  Ab deepface install karo aur main project run karo.")
