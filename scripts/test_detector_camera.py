
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import cv2
from modules.camera import Camera
from modules.detector import PhoneDetector


def main():
    camera = Camera()

    try:
        print("=" * 50)
        print("AULA-ALERT | PRUEBA DIRECTA DE YOLO")
        print("=" * 50)

        camera.open()

        detector = PhoneDetector()
        model = detector.get_model()

        print(f"Clases del modelo: {model.names}")
        print("Confianza de prueba: 0.10")
        print("Presiona Q para salir.\n")

        frame_count = 0

        while True:
            success, frame = camera.read()

            if not success:
                print("Error capturando imagen.")
                break

            # Probar YOLO sin ByteTrack
            results = model.predict(
    source=frame,
    imgsz=960,
    conf=0.05,
    device=0,
    verbose=False,
    max_det=100
)

            result = results[0]
            detections = result.boxes

            count = len(detections)

            # Mostrar resultados cada 30 fotogramas
            if frame_count % 30 == 0:
                print(f"\nFotograma: {frame_count}")
                print(f"Celulares detectados: {count}")

                for i, box in enumerate(detections):
                    confidence = float(box.conf[0])
                    class_id = int(box.cls[0])

                    print(
                        f"Detección {i + 1}: "
                        f"clase={class_id}, "
                        f"confianza={confidence:.2%}"
                    )

            annotated = result.plot()

            cv2.putText(
                annotated,
                f"Detecciones YOLO: {count}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.imshow(
                "AULA-ALERT | YOLO sin ByteTrack",
                annotated
            )

            frame_count += 1

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.release()


if __name__ == "__main__":
    main()
