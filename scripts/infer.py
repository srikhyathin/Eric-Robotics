from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import yaml

from navvision.detector import load_detector, predict_and_annotate
from navvision.distance import CameraGeometry


def main():
    parser = argparse.ArgumentParser(description="Detect navigation objects and annotate monocular range")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--source", required=True, help="image, video, or webcam index")
    parser.add_argument("--camera", default="configs/camera.yaml")
    parser.add_argument("--output", default="outputs")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    with open(args.camera, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    camera = CameraGeometry(float(cfg["focal_length_px"]), cfg["object_heights_m"])
    model = load_detector(args.weights)
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open source: {args.source}")
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = None
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        annotated, _ = predict_and_annotate(model, frame, camera, device=args.device)
        if isinstance(source, int):
            cv2.imshow("Navigation detections", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        else:
            if writer is None:
                h, w = annotated.shape[:2]
                fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                writer = cv2.VideoWriter(str(out_dir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(annotated)
        frame_idx += 1
    if frame_idx == 1 and not isinstance(source, int):
        cv2.imwrite(str(out_dir / "annotated.jpg"), annotated)
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
