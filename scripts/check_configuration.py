
import sys
from pathlib import Path

# Incorporar la raíz del proyecto a las rutas de búsqueda
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from config.settings import (
    MODEL_PATH,
    EVIDENCE_DIR,
    LOGS_DIR,
    PHONE_VISIBLE_SECONDS,
    TRACKER_LOST_SECONDS
)


def main():
    print("=" * 50)
    print("VERIFICACIÓN DE AULA-ALERT")
    print("=" * 50)

    print(f"Modelo: {MODEL_PATH}")
    print(f"Modelo encontrado: {MODEL_PATH.exists()}")

    print(f"Directorio de evidencias: {EVIDENCE_DIR}")
    print(f"Directorio de registros: {LOGS_DIR}")

    print(f"Tiempo de alerta: {PHONE_VISIBLE_SECONDS} segundos")
    print(f"Tolerancia de pérdida: {TRACKER_LOST_SECONDS} segundos")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo: {MODEL_PATH}"
        )

    print("\nConfiguración verificada correctamente.")


if __name__ == "__main__":
    main()
