
import cv2
import numpy as np

CAMERA_INDEX = 0

camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_MSMF)

if not camera.isOpened():
    raise RuntimeError("No se pudo abrir la cámara con MSMF.")

camera.set(cv2.CAP_PROP_CONVERT_RGB, 1)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("Cámara abierta mediante MSMF.")
print("Presiona Q para salir.")

while True:
    success, frame = camera.read()

    if not success or frame is None:
        print("Error al recibir fotograma.")
        break

    height, width = frame.shape[:2]

    print(
        f"\rResolución: {width}x{height} | "
        f"Promedio BGR: {np.mean(frame, axis=(0, 1)).round(1)}",
        end=""
    )

    cv2.imshow("Diagnostico DroidCam", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
