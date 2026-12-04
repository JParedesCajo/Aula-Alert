
import sys
import time
from pathlib import Path

# Agregar la raíz del proyecto a las rutas de Python
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import cv2

from modules.camera import Camera
from modules.detector import PhoneDetector
from modules.tracker import PhoneTracker


def main():

    camera = Camera()

    try:
        print("=" * 55)
        print("AULA-ALERT | PRUEBA DE CÁMARA Y BYTETRACK")
        print("=" * 55)

        # 1. Inicializar cámara
        camera.open()

        # 2. Cargar modelo E02
        detector = PhoneDetector()

        # 3. Inicializar ByteTrack
        tracker = PhoneTracker(detector)

        print("\nSistema iniciado.")
        print("Muestra un celular frente a la cámara.")
        print("Presiona Q para finalizar.\n")

        previous_ids = set()

        frame_count = 0
        start_time = time.perf_counter()

        while True:

            # Capturar fotograma
            success, frame = camera.read()

            if not success:
                print("No se pudo capturar un fotograma.")
                break

            # Detectar y seguir celulares
            detections, annotated_frame = (
                tracker.process_frame(frame)
            )

            frame_count += 1

            current_ids = {
                detection["track_id"]
                for detection in detections
            }

            # Mostrar cambios en los identificadores
            if current_ids != previous_ids:
                print(
                    f"IDs activos: {sorted(current_ids)}"
                )
                previous_ids = current_ids.copy()

            # Mostrar información en pantalla
            cv2.putText(
                annotated_frame,
                f"Celulares detectados: {len(detections)}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.imshow(
                "AULA-ALERT | Deteccion y seguimiento",
                annotated_frame
            )

            # Finalizar con Q
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        elapsed = time.perf_counter() - start_time

        if elapsed > 0:
            fps = frame_count / elapsed
            print("\nRESUMEN DE LA PRUEBA")
            print(f"Fotogramas procesados: {frame_count}")
            print(f"Duración: {elapsed:.2f} segundos")
            print(f"FPS promedio: {fps:.2f}")

    except KeyboardInterrupt:
        print("\nPrueba interrumpida por el usuario.")

    except Exception as error:
        print(f"\nError durante la prueba: {error}")
        raise

    finally:
        camera.release()


if __name__ == "__main__":
    main()
