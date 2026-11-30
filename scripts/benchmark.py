from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
from navvision.detector import load_detector


def main():
    parser = argparse.ArgumentParser(description="Measure detector throughput on images in a directory")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--source", required=True, help="directory containing benchmark images")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--warmup", type=int, default=10)
    args = parser.parse_args()
    paths = sorted(p for p in Path(args.source).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    if not paths:
        raise SystemExit("No images found in source directory")
    frames = [cv2.imread(str(p)) for p in paths]
    frames = [im for im in frames if im is not None]
    if not frames:
        raise SystemExit("No readable images found")
    model = load_detector(args.weights)
    for i in range(args.warmup):
        model.predict(frames[i % len(frames)], imgsz=args.imgsz, device=args.device, verbose=False)
    start = time.perf_counter()
    for frame in frames:
        model.predict(frame, imgsz=args.imgsz, device=args.device, verbose=False)
    elapsed = time.perf_counter() - start
    total = len(frames)
    print(f"device={args.device} images={total} imgsz={args.imgsz} elapsed_s={elapsed:.3f} latency_ms={elapsed * 1000 / total:.2f} fps={total / elapsed:.2f}")


if __name__ == "__main__":
    main()
