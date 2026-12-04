from pathlib import Path
from collections import Counter
from PIL import Image
import yaml

# Directorio raíz del proyecto
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Ubicación del dataset
DATASET = PROJECT_ROOT / "dataset"

# Buscar automáticamente data.yaml
yaml_files = list(DATASET.rglob("data.yaml"))

if not yaml_files:
    raise FileNotFoundError(
        f"No se encontró data.yaml dentro de: {DATASET}"
    )

if len(yaml_files) > 1:
    print("Se encontraron varios archivos data.yaml:")

    for index, file in enumerate(yaml_files, start=1):
        print(f"{index}. {file}")

    raise RuntimeError(
        "Hay varios YAML. Debemos seleccionar el archivo correcto."
    )

YAML_FILE = yaml_files[0]

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def get_class_names():
    with open(YAML_FILE, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    return config["names"]


def validate_split(split, class_names):
    image_dir = DATASET / split / "images"
    label_dir = DATASET / split / "labels"

    images = [
        p for p in image_dir.rglob("*")
        if p.suffix.lower() in EXTENSIONS
    ]

    class_counts = Counter()
    errors = []
    missing_labels = 0
    empty_labels = 0

    for image_path in images:
        try:
            with Image.open(image_path) as img:
                img.verify()
        except Exception:
            errors.append(f"Imagen dañada: {image_path}")
            continue

        label_path = label_dir / (image_path.stem + ".txt")

        if not label_path.exists():
            missing_labels += 1
            continue

        content = label_path.read_text(encoding="utf-8").strip()

        if not content:
            empty_labels += 1
            continue

        for line_number, line in enumerate(content.splitlines(), 1):
            values = line.split()

            if len(values) != 5:
                errors.append(f"Etiqueta incorrecta: {label_path}")
                continue

            try:
                class_id = int(values[0])
                x, y, w, h = map(float, values[1:])
            except ValueError:
                errors.append(f"Valores inválidos: {label_path}")
                continue

            if class_id not in range(len(class_names)):
                errors.append(f"Clase inexistente: {label_path}")
                continue

            if not all(0 <= v <= 1 for v in (x, y, w, h)):
                errors.append(f"Coordenadas incorrectas: {label_path}")
                continue

            if w <= 0 or h <= 0:
                errors.append(f"Caja sin dimensiones: {label_path}")
                continue

            if x - w / 2 < 0 or x + w / 2 > 1:
                errors.append(f"Caja fuera del eje X: {label_path}")
                continue

            if y - h / 2 < 0 or y + h / 2 > 1:
                errors.append(f"Caja fuera del eje Y: {label_path}")
                continue

            class_counts[class_id] += 1

    print(f"\n--- {split.upper()} ---")
    print(f"Imágenes: {len(images)}")
    print(f"Etiquetas faltantes: {missing_labels}")
    print(f"Etiquetas vacías: {empty_labels}")

    for class_id, name in enumerate(class_names):
        print(f"Objetos {name}: {class_counts[class_id]}")

    print(f"Errores: {len(errors)}")

    for error in errors[:15]:
        print("  ", error)

    return len(errors) == 0


def main():
    if not YAML_FILE.exists():
        raise FileNotFoundError(f"No existe: {YAML_FILE}")

    classes = get_class_names()

    print("VALIDACIÓN DATASET AULA-ALERT")
    print("Clases:", classes)

    results = []

    for split in ["train", "valid", "test"]:
        results.append(validate_split(split, classes))

    print("\nRESULTADO:", "REVISIÓN SUPERADA" if all(results)
          else "SE ENCONTRARON PROBLEMAS")


if __name__ == "__main__":
    main()
