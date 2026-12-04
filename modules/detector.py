
from pathlib import Path
from ultralytics import YOLO

from config.settings import (
    MODEL_PATH,
    CONFIDENCE_THRESHOLD,
    IMAGE_SIZE,
    DEVICE
)


class PhoneDetector:

    def __init__(self):
        self.model_path = Path(MODEL_PATH)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"No se encontró el modelo: {self.model_path}"
            )

        print("Cargando modelo Aula-Alert...")

        self.model = YOLO(str(self.model_path))

        if len(self.model.names) != 1:
            raise ValueError(
                "El modelo debe tener una sola clase: celular."
            )

        print("Modelo E05 cargado correctamente.")
        print(f"Clases disponibles: {self.model.names}")

    def get_model(self):
        return self.model

    def get_prediction_settings(self):
        return {
            "conf": CONFIDENCE_THRESHOLD,
            "imgsz": IMAGE_SIZE,
            "device": DEVICE
        }
