
import cv2

from config.settings import (
    CAMERA_SOURCE,
    FRAME_WIDTH,
    FRAME_HEIGHT
)


class Camera:

    def __init__(self, source=CAMERA_SOURCE):
        self.source = source
        self.capture = None
        self.backend_name = None

    def open(self):

        backends = [
            ("MSMF", cv2.CAP_MSMF),
            ("DSHOW", cv2.CAP_DSHOW)
        ]

        for backend_name, backend in backends:

            print(f"Probando cámara con {backend_name}...")

            capture = cv2.VideoCapture(self.source, backend)

            if not capture.isOpened():
                capture.release()
                continue

            capture.set(
                cv2.CAP_PROP_FRAME_WIDTH,
                FRAME_WIDTH
            )

            capture.set(
                cv2.CAP_PROP_FRAME_HEIGHT,
                FRAME_HEIGHT
            )

            # Solicitar formato MJPG cuando el controlador lo admita
            capture.set(
                cv2.CAP_PROP_FOURCC,
                cv2.VideoWriter_fourcc(*"MJPG")
            )

            try:
                success, frame = capture.read()

                if (
                    not success
                    or frame is None
                    or frame.size == 0
                    or len(frame.shape) != 3
                    or frame.shape[2] != 3
                ):
                    capture.release()
                    continue

            except cv2.error:
                capture.release()
                continue

            self.capture = capture
            self.backend_name = backend_name

            height, width = frame.shape[:2]

            print(f"Cámara conectada mediante {backend_name}.")
            print(f"Resolución real: {width}x{height}")

            return True

        raise RuntimeError(
            "No se pudo obtener una imagen válida de DroidCam. "
            "Comprueba que DroidCam Client muestre correctamente "
            "la cámara del iPhone."
        )

    def read(self):

        if self.capture is None:
            return False, None

        try:
            success, frame = self.capture.read()

            if (
                not success
                or frame is None
                or frame.size == 0
                or len(frame.shape) != 3
                or frame.shape[2] != 3
            ):
                return False, None

            return True, frame

        except cv2.error as error:
            print(f"Error leyendo la cámara: {error}")
            return False, None

    def release(self):

        if self.capture is not None:
            self.capture.release()
            self.capture = None

        cv2.destroyAllWindows()
        print("Cámara liberada correctamente.")
