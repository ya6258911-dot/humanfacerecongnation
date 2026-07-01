"""
Emotion detection ONNX model downloader
Run this once: python download_model.py
"""
import urllib.request
import os
import sys

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# FER+ emotion model (ONNX) - Microsoft's emotion recognition model
# Source: https://github.com/onnx/models/tree/main/validated/vision/body_analysis/emotion_ferplus
MODEL_URL  = "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx"
MODEL_PATH = os.path.join(MODEL_DIR, "emotion-ferplus.onnx")

def download(url, dest):
    print(f"\nDownloading emotion AI model...")
    print(f"URL: {url}")
    print(f"Save to: {dest}")
    print("Please wait...\n")

    def progress(count, block_size, total_size):
        pct = min(int(count * block_size * 100 / total_size), 100)
        bar = "█" * (pct // 2) + "░" * (50 - pct // 2)
        print(f"\r[{bar}] {pct}%", end="", flush=True)

    try:
        urllib.request.urlretrieve(url, dest, reporthook=progress)
        print(f"\n\n✓ Model downloaded! ({os.path.getsize(dest)//1024} KB)")
        return True
    except Exception as e:
        print(f"\n✗ Download failed: {e}")
        return False

if __name__ == "__main__":
    if os.path.exists(MODEL_PATH):
        print(f"✓ Model already exists: {MODEL_PATH}")
        print(f"  Size: {os.path.getsize(MODEL_PATH)//1024} KB")
        sys.exit(0)

    success = download(MODEL_URL, MODEL_PATH)
    if success:
        print("\n✓ Ready! Now run: python app.py")
    else:
        print("\n✗ Failed. Check internet connection.")
        sys.exit(1)
