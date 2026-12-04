
import cv2
import time
from pathlib import Path
from modules.camera import Camera

ROOT = Path(__file__).resolve().parent

OUTPUT = ROOT / "hard_negatives"
IMAGES = OUTPUT / "images"
LABELS = OUTPUT / "labels"

IMAGES.mkdir(parents=True, exist_ok=True)
LABELS.mkdir(parents=True, exist_ok=True)

camera = Camera()
count = len(list(IMAGES.glob("*.jpg")))

try:
    camera.open()

    while True:

        success, frame = camera.read()

        if not success or frame is None:
            break

        preview = frame.copy()

        cv2.putText(
            preview,
            f"Negativos capturados: {count}",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (0, 255, 0), 2
        )

        cv2.putText(
            preview,
            "S: Guardar | Q: Salir",
            (15, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (0, 255, 255), 2
        )

        cv2.imshow(
            "Aula-Alert | Hard Negatives",
            preview
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("s"):

            name = f"negative_{time.time_ns()}"

            image_path = IMAGES / f"{name}.jpg"
            label_path = LABELS / f"{name}.txt"

            if cv2.imwrite(str(image_path), frame):

                label_path.write_text(
                    "", encoding="utf-8"
                )

                count += 1
                print(f"Guardada: {count}")

        elif key == ord("q"):
            break

finally:
    camera.release()

print("Total de capturas:", count)
