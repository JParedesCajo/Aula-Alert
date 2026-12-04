
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


def main():

    model = YOLO(str(
        ROOT / "runs" / "aula_alert"
        / "phone_detector_e03"
        / "weights" / "best.pt"
    ))

    model.train(
        data=str(ROOT / "dataset_v3/data.yaml"),

        epochs=25,
        imgsz=640,
        batch=8,
        device=0,

        workers=2,
        amp=True,
        cache=False,

        optimizer="AdamW",
        lr0=0.0005,
        patience=10,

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

        project=str(ROOT / "runs/aula_alert"),
        name="phone_detector_e05",

        plots=True,
        save=True
    )


if __name__ == "__main__":
    main()
