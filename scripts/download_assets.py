"""Download YOLO11 weights and demo videos (works when GitHub/HF are restricted).

Weights are fetched from the Hugging Face mirror (hf-mirror.com),
sample videos from raw.githubusercontent.com.

Usage:
    python scripts/download_assets.py
"""

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
ASSETS = ROOT / "assets"

WEIGHTS = {
    "yolo11n.pt": "https://hf-mirror.com/Ultralytics/YOLO11/resolve/main/yolo11n.pt",
    "yolo11s.pt": "https://hf-mirror.com/Ultralytics/YOLO11/resolve/main/yolo11s.pt",
    "yolo11m.pt": "https://hf-mirror.com/Ultralytics/YOLO11/resolve/main/yolo11m.pt",
}

VIDEOS = {
    # primary 20 s highway clip (dual carriageway, 601 frames, 1280x720)
    "highway_spring.mp4": "https://raw.githubusercontent.com/FarzadNekouee/YOLOv8_Traffic_Density_Estimation/HEAD/sample_video.mp4",
    # secondary winter highway clip (downscaled from 4K by the author)
    "highway_winter.mp4": "https://raw.githubusercontent.com/Hassi34/traffic-monitoring-yolov8/HEAD/Videos/traffic2.mp4",
    # Intel sample videos (sparse top-down road & parking lot with persons/bicycles)
    "overhead_road.mp4": "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/car-detection.mp4",
    "parking_lot.mp4": "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/person-bicycle-car-detection.mp4",
}


def download(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 1024:
        print(f"[skip] {dest.name} already exists ({dest.stat().st_size / 1e6:.1f} MB)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[get ] {dest.name} <- {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as f:
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            f.write(chunk)
    tmp.replace(dest)
    print(f"[ok  ] {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")


def main():
    for name, url in WEIGHTS.items():
        try:
            download(url, MODELS / name)
        except Exception as e:
            print(f"[FAIL] {name}: {e}", file=sys.stderr)
    for name, url in VIDEOS.items():
        try:
            download(url, ASSETS / name)
        except Exception as e:
            print(f"[FAIL] {name}: {e}", file=sys.stderr)
    # highway_winter.mp4 is sourced as 4K; if downloaded fresh, downscale with OpenCV
    winter = ASSETS / "highway_winter.mp4"
    try:
        import cv2

        cap = cv2.VideoCapture(str(winter))
        w, h = int(cap.get(3)), int(cap.get(4))
        if w > 1280 or h > 720:
            cap.release()
            print("[note] downscaling highway_winter.mp4 to 1280x720 ...")
            cap = cv2.VideoCapture(str(winter))
            tmp = winter.with_name("highway_winter_720.mp4")
            writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), 25, (1280, 720))
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                writer.write(cv2.resize(f, (1280, 720)))
            writer.release()
            cap.release()
            tmp.replace(winter)
    except Exception as e:
        print(f"[warn] winter downscale skipped: {e}")


if __name__ == "__main__":
    main()
