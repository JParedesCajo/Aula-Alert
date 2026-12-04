
import cv2
import torch
import time
from pathlib import Path
from ultralytics import YOLO
from modules.camera import Camera

ROOT = Path(__file__).resolve().parent

DEVICE = 0 if torch.cuda.is_available() else "cpu"
CONF = 0.40
IMG_SIZE = 640

# Cargar los dos modelos
model_coco = YOLO(str(ROOT / "yolo26n.pt"))

model_e02 = YOLO(str(ROOT / "e05_backup.pt"))

print("Dispositivo:", DEVICE)
print("Clases E02:", model_e02.names)

# Identificar la clase celular automáticamente
phone_class = next(
    k for k, v in model_coco.names.items()
    if v.lower() == "cell phone"
)

camera = Camera()

output_dir = ROOT / "evidence" / "comparison"
output_dir.mkdir(parents=True, exist_ok=True)

try:
    camera.open()

    while True:

        success, frame = camera.read()

        if not success:
            break

        start = time.perf_counter()

        # Modelo original COCO
        result_coco = model_coco.predict(
            frame,
            classes=[phone_class],
            conf=CONF,
            imgsz=IMG_SIZE,
            device=DEVICE,
            verbose=False
        )[0]

        # Modelo personalizado E02
        result_e02 = model_e02.predict(
            frame,
            conf=CONF,
            imgsz=IMG_SIZE,
            device=DEVICE,
            verbose=False
        )[0]

        img_coco = result_coco.plot()
        img_e02 = result_e02.plot()

        count_coco = len(result_coco.boxes)
        count_e02 = len(result_e02.boxes)

        elapsed = time.perf_counter() - start
        fps = 1 / max(elapsed, 0.000001)

        cv2.putText(
            img_coco,
            f"COCO | Detectados: {count_coco}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (0, 255, 0), 2
        )

        cv2.putText(
            img_e02,
            f"E05 | Detectados: {count_e02}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (0, 255, 255), 2
        )

        comparison = cv2.hconcat([
            img_coco, img_e02
        ])

        cv2.putText(
            comparison,
            f"FPS comparacion: {fps:.1f}",
            (10, comparison.shape[0] - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (255, 255, 255), 2
        )

        cv2.imshow(
            "Aula-Alert - Comparacion",
            comparison
        )

        key = cv2.waitKey(1) & 0xFF

        # Guardar evidencia con S
        if key == ord("s"):
            filename = output_dir / (
                f"comparison_{time.time_ns()}.jpg"
            )

            cv2.imwrite(str(filename), comparison)
            print("Captura guardada:", filename)

        # Salir con Q
        if key == ord("q"):
            break

finally:
    camera.release()
