# Object Detection and Distance Estimation for Robotics Navigation

Author: SRI KHYATHI NAGENDLA

This repository contains a modular YOLO-based pipeline for detecting navigation objects and attaching monocular, geometry-based distance estimates. It includes dataset preparation, transfer-learning training, inference, optional ONNX export, and CPU/GPU benchmarking.

## Contact

- Name: SRI KHYATHI NAGENDLA
- Phone: 8179263699
- Email: nsrikhyathi@gmail.com


## Scope and dataset note

The target classes are `cone`, `barrier`, and `stop_sign`. BDD100K detection labels do **not** provide these three labels as a clean set: they include generic `traffic sign`, `traffic light`, and vehicle/road-object classes, but do not distinguish stop signs from other signs or label cones and barriers. Therefore, blindly training the requested classes on BDD100K would give misleading results. This project supports two routes:

1. Train on a custom YOLO-format dataset annotated with the three target classes. The included BDD converter is an optional bootstrap that maps BDD `traffic sign` to `stop_sign` as a noisy proxy; it explicitly does not create cone/barrier labels.
2. Use a pretrained COCO checkpoint for a quick smoke run. It detects `stop sign`, but COCO has no cone/barrier classes. Use a checkpoint fine-tuned on target annotations for the complete task.

For a defensible submission, annotate a representative subset of BDD100K (and optionally another suitable dataset) with the three target classes, then train using the workflow below. Record the annotation source and split in your results.

## Setup

Python 3.10+ is recommended. Install PyTorch for your hardware using the official PyTorch selector, then install:

```bash
pip install -r requirements.txt
pip install -e .
```

## Dataset format

Use standard Ultralytics YOLO detection layout and class IDs in this order: `cone=0`, `barrier=1`, `stop_sign=2`.

```text
data/navigation/
  images/{train,val}/...
  labels/{train,val}/...  # normalized: class x_center y_center width height
```

Set the dataset location in `configs/navigation.yaml` or pass a custom YAML to the scripts. `data/` is ignored by git; do not commit BDD100K or other datasets.

### Optional BDD100K bootstrap

Download the BDD100K detection images and labels from the official dataset site, then convert the labels:

```bash
python scripts/convert_bdd100k.py \
  --labels-dir /path/to/bdd100k/labels/det_20 \
  --images-dir /path/to/bdd100k/images/100k \
  --output data/bdd-bootstrap \
  --map-traffic-sign-to-stop-sign
```

This converter maps only generic traffic signs to `stop_sign`, which is a noisy proxy, and drops unsupported classes. Its output has no cone or barrier examples. Add properly annotated target examples before claiming full-class performance.

## Train

```bash
python scripts/train.py --data configs/navigation.yaml --model yolov8n.pt --epochs 50 --imgsz 640
```

The pretrained YOLOv8 nano checkpoint is a compact transfer-learning starting point. Training writes weights and run metadata under `runs/` (ignored by git). Choose a train/validation split by source scene or sequence where possible to reduce leakage.

## Inference with distance annotations

The distance model uses the pinhole relation `Z = f_px * H / h_px`, where `f_px` is camera focal length in pixels, `H` is the assumed physical object height, and `h_px` is the detected box height. Calibrate `f_px = f_mm * image_width_px / sensor_width_mm` from the actual camera, or estimate it with a calibration target. The default values in `configs/camera.yaml` are illustrative only and must be replaced for meaningful metric distances. Assumed object height and partial occlusion introduce error; monocular box geometry estimates camera-to-object depth, not ground-truth robot range.

For the integrated laptop camera, an approximate calibration was entered as `focal_length_px: 460` using an A4 sheet's 21 cm side, held about 15 cm from the lens. The paper was tilted, so this value is an estimate; it applies only near the calibration image resolution. Object heights in `configs/camera.yaml` are still assumptions. Treat resulting distances as demonstrations until the focal length and target heights are measured more carefully.

```bash
python scripts/infer.py --weights runs/detect/train/weights/best.pt \
  --source path/to/image-or-video --camera configs/camera.yaml --output outputs
```

Labels are rendered as `Cone, 1.5m`, `Barrier, 4.0m`, and `Stop Sign, 3.2m`. Use `--device cpu` or `--device 0` to select execution device.

## Edge optimization and benchmark

The included export path creates an ONNX model for portable CPU runtimes; an optional INT8 export uses a calibration dataset. Compare accuracy on the same held-out validation set before adopting quantization because small objects can be sensitive to precision loss.

```bash
python scripts/export.py --weights runs/detect/train/weights/best.pt --format onnx
python scripts/export.py --weights runs/detect/train/weights/best.pt --format onnx --int8 --data configs/navigation.yaml
python scripts/benchmark.py --weights runs/detect/train/weights/best.pt --source path/to/validation/images --device cpu
python scripts/benchmark.py --weights runs/detect/train/weights/best.pt --source path/to/validation/images --device 0
```

Benchmark reports warm-up-adjusted mean inference FPS and latency on the selected hardware. Include GPU model, CPU model, image size, batch size, runtime, and precision in any submitted results. GPU measurements require a CUDA-enabled PyTorch installation and compatible GPU. No benchmark values are hard-coded because they depend on the machine and model.

### Recorded CPU comparison (starter dataset)

Measured on an Intel Core i5-13500H CPU with four validation images at 640 pixels, batch size 1. The baseline PyTorch checkpoint measured 4.19 FPS (238.51 ms/image). ONNX Runtime CPU measured 13.95 FPS (71.70 ms/image) and 14.14 FPS (70.70 ms/image) across two runs, averaging 14.05 FPS (71.20 ms/image), about 3.35x the measured baseline throughput. The test set is only four images, so treat these timings and the model's low validation accuracy as a small demonstration, not a representative performance evaluation. GPU results were not measured; this environment reports a CPU-only PyTorch build.

### Recorded validation results (starter dataset)

The 50-epoch `navigation-10` run evaluated four images with nine labeled instances. Overall precision was 0.779, recall 0.083, mAP@0.50 0.102, and mAP@0.50:0.95 0.072. The validation split contained one stop-sign image and one barrier image; both classes had zero recall and zero mAP. The small dataset is only a pipeline demonstration and does not support reliable performance claims.

## Repository layout

- `src/navvision/distance.py`: camera geometry and range formatting.
- `src/navvision/detector.py`: model loading, prediction, and annotated rendering.
- `scripts/convert_bdd100k.py`: BDD100K label conversion.
- `scripts/train.py`, `infer.py`, `export.py`, `benchmark.py`: task entry points.
- `configs/`: target classes and illustrative camera calibration.

The experimental checkpoint from the small sample-data run is included at `models/best.pt`. To try inference with it, use `--weights models/best.pt`. Its validation metrics are recorded above; they are low and should not be treated as reliable model performance.

## Contact

For assignment follow-up, contact **SRI KHYATHI NAGENDLA** at **[Your phone number]** or **nsrikhyathi@gmail.com**.
