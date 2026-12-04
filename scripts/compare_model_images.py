
import sys
from pathlib import Path
import cv2
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from config.settings import MODEL_PATH, DEVICE

DATASET_DIR = ROOT_DIR / "dataset"
LIVE_IMAGE = ROOT_DIR / "evidence" / "diagnostic" / "live_original.jpg"


def find_test_image():
    labels_dir = DATASET_DIR / "test" / "labels"
    images_dir = DATASET_DIR / "test" / "images"

    for label_path in sorted(labels_dir.glob("*.txt")):
        if label_path.stat().st_size == 0:
            continue

        image_path = images_dir / f"{label_path.stem}.jpg"

        if not image_path.exists():
            for extension in [".png", ".jpeg", ".webp"]:
                alternative = images_dir / f"{label_path.stem}{extension}"
                if alternative.exists():
                    image_path = alternative
                    break

        if image_path.exists():
            return image_path

    raise FileNotFoundError(
        "No se encontró una imagen de TEST con anotaciones."
    )


def evaluate(model, image_path, description):
    image = cv2.imread(str(image_path))

    if image is None:
        print(f"No se pudo leer: {image_path}")
        return

    print(f"\n{description}")
    print(f"Archivo: {image_path}")
    print(f"Resolución: {image.shape[1]}x{image.shape[0]}")

    results = model.predict(
        source=image,
        conf=0.001,
        imgsz=640,
        device=DEVICE,
        verbose=False
    )

    result = results[0]
    boxes = result.boxes

    if boxes is None or len(boxes) == 0:
        print("Resultado: SIN DETECCIONES")
    else:
        print(f"Detecciones: {len(boxes)}")

        for confidence, bbox in zip(
            boxes.conf.cpu().tolist(),
            boxes.xyxy.cpu().tolist()
        ):
            print(
                f"Confianza: {confidence:.5f} | "
                f"Caja: {bbox}"
            )

    output_dir = ROOT_DIR / "evidence" / "diagnostic"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_name = (
        "comparison_test.jpg"
        if description.startswith("IMAGEN TEST")
        else "comparison_webcam.jpg"
    )

    output_path = output_dir / output_name
    cv2.imwrite(str(output_path), result.plot())
    print(f"Imagen anotada: {output_path}")


def main():
    print("Cargando modelo E02...")
    model = YOLO(str(MODEL_PATH))

    test_image = find_test_image()

    evaluate(model, test_image, "IMAGEN TEST DEL DATASET")
    evaluate(model, LIVE_IMAGE, "IMAGEN CAPTURADA DE WEBCAM")


if __name__ == "__main__":
    main()
