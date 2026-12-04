
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA no disponible")

    print("GPU:", torch.cuda.get_device_name(0))

    model = YOLO(str(ROOT / "yolo26n.pt"))

    model.train(
        data=str(ROOT / "dataset_v2" / "data.yaml"),

        epochs=30,
        imgsz=640,
        batch=8,
        device=0,

        workers=2,
        amp=True,
        cache=False,

        optimizer="AdamW",
        lr0=0.001,
        patience=7,

        pretrained=True,
        seed=42,
        deterministic=True,

        degrees=15,
        scale=0.4,
        translate=0.1,
        fliplr=0.5,

        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,

        mosaic=0.5,
        close_mosaic=5,

        project=str(ROOT / "runs" / "aula_alert"),
        name="phone_detector_e03",

        plots=True,
        save=True,
        save_period=5
    )


if __name__ == "__main__":
    main()
