
from pathlib import Path
import argparse
import yaml
from ultralytics import YOLO


# ============================================================
# CONFIGURACIÓN GENERAL
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

DEFAULT_DATA = ROOT / "dataset" / "data.yaml"
DEFAULT_MODEL = "yolo26n.pt"

PROJECT_DIR = ROOT / "runs" / "aula_alert"
EXPERIMENT_NAME = "phone_detector_e02"

EXPECTED_CLASSES = 1


# ============================================================
# VALIDACIÓN DEL DATASET
# ============================================================

def validate_configuration(yaml_path):
    """
    Comprueba que el archivo YAML exista y tenga
    una configuración válida para detección de celulares.
    """

    if not yaml_path.exists():
        raise FileNotFoundError(
            f"No se encontró el dataset: {yaml_path}"
        )

    with open(yaml_path, "r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    if not isinstance(data, dict):
        raise ValueError(
            "El archivo YAML no contiene una configuración válida."
        )

    # Comprobar número de clases
    if data.get("nc") != EXPECTED_CLASSES:
        raise ValueError(
            f"Se esperaba nc: {EXPECTED_CLASSES}, "
            f"pero se encontró nc: {data.get('nc')}"
        )

    # Comprobar nombre de clase
    names = data.get("names")

    if isinstance(names, dict):
        names = list(names.values())

    if not isinstance(names, list) or len(names) != 1:
        raise ValueError(
            "El dataset debe contener exactamente una clase."
        )

    if names[0] not in ["cell-phone", "cell-phones"]:
        raise ValueError(
            f"Nombre de clase inesperado: {names[0]}"
        )

    # Comprobar particiones
    for split in ["train", "val", "test"]:
        if split not in data:
            raise ValueError(
                f"Falta la partición '{split}' en data.yaml."
            )

    print("\nConfiguración del dataset validada.")
    print(f"Archivo: {yaml_path}")
    print(f"Número de clases: {data['nc']}")
    print(f"Clase objetivo: {names[0]}")

    return data


# ============================================================
# ARGUMENTOS DE EJECUCIÓN
# ============================================================

def parse_arguments():

    parser = argparse.ArgumentParser(
        description="Entrenamiento YOLO26n - Aula-Alert E02"
    )

    parser.add_argument(
        "--data",
        type=str,
        default=str(DEFAULT_DATA),
        help="Ruta del archivo data.yaml"
    )

    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help="Modelo inicial de YOLO"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Número máximo de épocas"
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Tamaño de imagen"
    )

    parser.add_argument(
        "--batch",
        type=int,
        default=2,
        help="Tamaño del batch"
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Número de workers"
    )

    parser.add_argument(
        "--device",
        type=str,
        default="0",
        help="GPU o CPU. Ejemplo: 0 o cpu"
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=15,
        help="Épocas de paciencia para Early Stopping"
    )

    return parser.parse_args()


# ============================================================
# ENTRENAMIENTO
# ============================================================

def train_model(args):

    data_path = Path(args.data).resolve()

    # Validar configuración
    validate_configuration(data_path)

    # Comprobar que el directorio del experimento no exista
    output_dir = PROJECT_DIR / EXPERIMENT_NAME

    if output_dir.exists():
        raise FileExistsError(
            f"El experimento ya existe: {output_dir}\n"
            "No se sobrescribirán resultados anteriores. "
            "Cambia EXPERIMENT_NAME para crear otro experimento."
        )

    print("\n" + "=" * 60)
    print("ENTRENAMIENTO AULA-ALERT E02")
    print("=" * 60)

    print(f"Proyecto: {ROOT}")
    print(f"Dataset: {data_path}")
    print(f"Modelo inicial: {args.model}")
    print(f"Épocas: {args.epochs}")
    print(f"Imagen: {args.imgsz}")
    print(f"Batch: {args.batch}")
    print(f"Workers: {args.workers}")
    print(f"GPU: {args.device}")
    print(f"Paciencia: {args.patience}")
    print(f"Experimento: {EXPERIMENT_NAME}")

    # Cargar modelo preentrenado
    model = YOLO(args.model)

    # Parámetros de entrenamiento
    training_options = {

        "data": str(data_path),

        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "patience": args.patience,

        "device": args.device,

        # Directorio independiente para E02
        "project": str(PROJECT_DIR),
        "name": EXPERIMENT_NAME,
        "exist_ok": False,

        # Configuración de entrenamiento
        "pretrained": True,
        "optimizer": "auto",
        "seed": 42,
        "deterministic": True,

        # Resultados y gráficas
        "plots": True,
        "save": True,
        "save_period": 10,
        "verbose": True
    }

    print("\nIniciando entrenamiento...\n")

    results = model.train(**training_options)

    # ========================================================
    # RESULTADOS
    # ========================================================

    print("\n" + "=" * 60)
    print("ENTRENAMIENTO FINALIZADO")
    print("=" * 60)

    print(f"Directorio de resultados: {results.save_dir}")

    weights_dir = Path(results.save_dir) / "weights"

    best_model = weights_dir / "best.pt"
    last_model = weights_dir / "last.pt"

    print(f"\nMejor modelo: {best_model}")
    print(f"Último modelo: {last_model}")

    if best_model.exists():
        print("\nEl archivo best.pt se guardó correctamente.")
    else:
        print("\nADVERTENCIA: No se encontró best.pt.")

    print("\nRevisa results.csv y las gráficas para analizar")
    print("la evolución del entrenamiento.")


# ============================================================
# FUNCIÓN PRINCIPAL
# ============================================================

def main():

    args = parse_arguments()

    try:
        train_model(args)

    except Exception as error:
        print("\nERROR DURANTE EL ENTRENAMIENTO")
        print("-" * 60)
        print(error)
        raise


if __name__ == "__main__":
    main()
