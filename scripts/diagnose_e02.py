
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import cv2
from modules.camera import Camera
from modules.detector import PhoneDetector

OUTPUT_DIR = ROOT_DIR / "evidence" / "diagnostic"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    camera = Camera()

    try:
        print("=" * 55)
        print("AULA-ALERT | DIAGNOSTICO DEL MODELO E02")
        print("=" * 55)

        camera.open()

        print("\nCargando modelo E02...")
        detector = PhoneDetector()
        model = detector.get_model()

        print(f"Clases: {model.names}")

        print("\nColoca el celular frente a la webcam.")
        print("Presiona ESPACIO para capturar una imagen.")
        print("Presiona Q para cancelar.")

        captured_frame = None

        while True:
            success, frame = camera.read()

            if not success:
                raise RuntimeError("No se pudo leer la webcam.")

            cv2.imshow("Diagnostico E02 - ESPACIO para capturar", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord(" "):
                captured_frame = frame.copy()
                break

            if key == ord("q"):
                print("Prueba cancelada.")
                return

        camera.release()
        cv2.destroyAllWindows()

        original_path = OUTPUT_DIR / "captured_phone.jpg"
        cv2.imwrite(str(original_path), captured_frame)

        print(f"\nImagen guardada: {original_path}")

        # Probar dos resoluciones y una confianza muy baja
        for image_size in [640, 960]:

            print(f"\n{'-' * 45}")
            print(f"PRUEBA imgsz={image_size}")
            print("-" * 45)

            results = model.predict(
                source=captured_frame,
                imgsz=image_size,
                conf=0.001,
                iou=0.7,
                device=0,
                max_det=100,
                verbose=False
            )

            result = results[0]
            boxes = result.boxes

            print(f"Detecciones: {len(boxes)}")

            if len(boxes) == 0:
                print("No hay detecciones sobre el umbral 0.001.")
            else:
                confidences = boxes.conf.cpu().tolist()
                class_ids = boxes.cls.int().cpu().tolist()

                for index, (confidence, class_id) in enumerate(
                    zip(confidences, class_ids), start=1
                ):
                    print(
                        f"Deteccion {index}: "
                        f"clase={class_id}, "
                        f"confianza={confidence:.4f}"
                    )

                print(
                    "Confianza maxima: "
                    f"{max(confidences):.4f}"
                )

            annotated = result.plot()

            output_path = (
                OUTPUT_DIR / f"prediction_{image_size}.jpg"
            )

            cv2.imwrite(str(output_path), annotated)
            print(f"Resultado guardado: {output_path}")

        print("\nDIAGNOSTICO FINALIZADO")
        print(f"Archivos disponibles en: {OUTPUT_DIR}")

    finally:
        camera.release()


if __name__ == "__main__":
    main()
