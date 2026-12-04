
import sys
from pathlib import Path
import cv2
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from config.settings import MODEL_PATH, CAMERA_SOURCE, DEVICE


def main():
    print("=" * 55)
    print("AULA-ALERT | DIAGNOSTICO DE DETECCION EN VIVO")
    print("=" * 55)

    model = YOLO(str(MODEL_PATH))
    print(f"Modelo: {MODEL_PATH}")
    print(f"Clases: {model.names}")

    camera = cv2.VideoCapture(CAMERA_SOURCE)

    if not camera.isOpened():
        raise RuntimeError("No se pudo abrir la webcam.")

    print("\nColoca un celular frente a la cámara.")
    print("Presiona S para capturar la imagen.")
    print("Presiona Q para salir.")

    captured_frame = None

    while True:
        success, frame = camera.read()

        if not success:
            print("No se pudo leer un fotograma.")
            break

        cv2.imshow("Aula-Alert - Captura de diagnostico", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("s"):
            captured_frame = frame.copy()
            break

        if key == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()

    if captured_frame is None:
        print("No se capturo ninguna imagen.")
        return

    output_dir = ROOT_DIR / "evidence" / "diagnostic"
    output_dir.mkdir(parents=True, exist_ok=True)

    original_path = output_dir / "live_original.jpg"
    cv2.imwrite(str(original_path), captured_frame)

    print(f"\nImagen guardada: {original_path}")

    for image_size in [640, 960]:
        print("\n" + "-" * 45)
        print(f"EVALUACION CON IMGSZ = {image_size}")
        print("-" * 45)

        results = model.predict(
            source=captured_frame,
            conf=0.001,
            imgsz=image_size,
            device=DEVICE,
            verbose=False
        )

        result = results[0]
        boxes = result.boxes

        if boxes is None or len(boxes) == 0:
            print("No se encontraron detecciones.")
        else:
            confidences = boxes.conf.cpu().tolist()
            coordinates = boxes.xyxy.cpu().tolist()

            print(f"Detecciones encontradas: {len(confidences)}")

            for index, (confidence, bbox) in enumerate(
                zip(confidences, coordinates), start=1
            ):
                print(
                    f"Deteccion {index}: "
                    f"confianza={confidence:.5f}, "
                    f"caja={bbox}"
                )

        annotated = result.plot()
        output_path = output_dir / f"live_prediction_{image_size}.jpg"
        cv2.imwrite(str(output_path), annotated)

        print(f"Imagen anotada: {output_path}")

    print("\nDiagnostico finalizado.")


if __name__ == "__main__":
    main()
