
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


def main():

    model = YOLO(str(ROOT / "e05_backup.pt"))

    metrics = model.val(
        data=str(ROOT / "dataset_v3/data.yaml"),
        split="val",
        imgsz=640,
        batch=4,
        workers=0,
        device=0,
        plots=True,
        project=str(ROOT / "runs/aula_alert"),
        name="validation_e05"
    )

    print("\nRESULTADOS E05")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")

    p = metrics.box.mp
    r = metrics.box.mr

    f1 = 2 * p * r / (p + r + 1e-12)

    print(f"F1-Score: {f1:.4f}")


if __name__ == "__main__":
    main()
