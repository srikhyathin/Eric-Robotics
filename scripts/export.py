from __future__ import annotations

import argparse
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Export an edge-friendly inference model")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--format", default="onnx", choices=["onnx", "openvino", "engine"])
    parser.add_argument("--int8", action="store_true", help="calibrated INT8 export where supported")
    parser.add_argument("--data", help="representative dataset YAML required for INT8 calibration")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    if args.int8 and not args.data:
        parser.error("--data is required for INT8 calibration")
    YOLO(args.weights).export(format=args.format, int8=args.int8, data=args.data, imgsz=args.imgsz)


if __name__ == "__main__":
    main()
