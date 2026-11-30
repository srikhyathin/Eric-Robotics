from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

from PIL import Image


def main():
    parser = argparse.ArgumentParser(description="Convert BDD100K detection labels into YOLO format")
    parser.add_argument("--labels-dir", required=True)
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--output", default="data/bdd-bootstrap")
    parser.add_argument("--map-traffic-sign-to-stop-sign", action="store_true", help="noisy proxy only; signs are not all stop signs")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    labels_dir, images_dir, out = Path(args.labels_dir), Path(args.images_dir), Path(args.output)
    if not 0 < args.val_fraction < 1:
        raise SystemExit("val-fraction must be between 0 and 1")
    files = sorted(labels_dir.glob("*.json"))
    random.Random(args.seed).shuffle(files)
    val_count = max(1, round(len(files) * args.val_fraction))
    val_stems = {p.stem for p in files[:val_count]}
    mapping = {"traffic sign": 2} if args.map_traffic_sign_to_stop_sign else {}
    for label_file in files:
        split = "val" if label_file.stem in val_stems else "train"
        image_path = images_dir / f"{label_file.stem}.jpg"
        if not image_path.exists():
            image_path = images_dir / split / f"{label_file.stem}.jpg"
        if not image_path.exists():
            continue
        with Image.open(image_path) as im:
            width, height = im.size
        data = json.loads(label_file.read_text(encoding="utf-8"))
        rows = []
        for label in data.get("frames", [{}])[0].get("objects", []):
            cls = mapping.get(label.get("category"))
            box = label.get("box2d")
            if cls is None or not box:
                continue
            x1, y1, x2, y2 = (float(box[k]) for k in ("x1", "y1", "x2", "y2"))
            bw, bh = max(0, x2 - x1), max(0, y2 - y1)
            if bw == 0 or bh == 0:
                continue
            rows.append(f"{cls} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} {bw / width:.6f} {bh / height:.6f}")
        image_out = out / "images" / split / image_path.name
        label_out = out / "labels" / split / f"{label_file.stem}.txt"
        image_out.parent.mkdir(parents=True, exist_ok=True)
        label_out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image_path, image_out)
        label_out.write_text("\n".join(rows), encoding="utf-8")
    print(f"Converted BDD labels under {out}. Only traffic-sign proxy labels may be present; no cone/barrier labels are created.")


if __name__ == "__main__":
    main()
