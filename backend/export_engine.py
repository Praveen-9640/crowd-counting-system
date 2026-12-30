"""Run only on the target NVIDIA system with TensorRT installed."""

import argparse

from ultralytics import YOLO

from app.pipeline import ROOT, gpu

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, choices=[320, 416, 512, 640], default=416)
    parser.add_argument("--model", choices=["yolo11n", "yolov8n"], default="yolo11n")
    args = parser.parse_args()
    if not gpu():
        raise SystemExit("A CUDA GPU and CUDA PyTorch are required")
    from pathlib import Path

    import tensorrt  # noqa: F401

    ROOT.mkdir(exist_ok=True)
    model = YOLO(str(ROOT / f"{args.model}.pt"))
    output = model.export(
        format="engine", imgsz=args.size, device=0, batch=1, dynamic=False
    )
    print(Path(output).replace(ROOT / f"{args.model}-{args.size}.engine"))
