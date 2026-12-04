
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset"

SPLITS = ["train", "valid", "test"]

def main():
    errors = []
    total_images = 0
    total_labels = 0

    for split in SPLITS:
        images_dir = DATASET / split / "images"
        labels_dir = DATASET / split / "labels"

        images = list(images_dir.glob("*"))
        labels = list(labels_dir.glob("*.txt"))

        total_images += len(images)
        split_count = 0

        for label_file in labels:
            with open(label_file, "r", encoding="utf-8") as file:
                for line_number, line in enumerate(file, 1):
                    parts = line.strip().split()

                    if not parts:
                        continue

                    if len(parts) != 5:
                        errors.append(
                            f"{label_file}: línea {line_number}, "
                            "formato incorrecto"
                        )
                        continue

                    if parts[0] != "0":
                        errors.append(
                            f"{label_file}: clase incorrecta "
                            f"{parts[0]}"
                        )
                        continue

                    try:
                        coords = [float(x) for x in parts[1:]]

                        if not all(0 <= x <= 1 for x in coords):
                            errors.append(
                                f"{label_file}: coordenadas fuera de rango"
                            )
                            continue

                        if coords[2] <= 0 or coords[3] <= 0:
                            errors.append(
                                f"{label_file}: ancho o alto inválido"
                            )
                            continue

                    except ValueError:
                        errors.append(
                            f"{label_file}: coordenadas no numéricas"
                        )
                        continue

                    split_count += 1

        total_labels += split_count

        print(f"\n{split.upper()}")
        print(f"Imágenes: {len(images)}")
        print(f"Archivos de etiquetas: {len(labels)}")
        print(f"Anotaciones válidas: {split_count}")

    print("\n" + "=" * 45)
    print("RESULTADO DE VERIFICACIÓN")
    print("=" * 45)
    print(f"Total de imágenes: {total_images}")
    print(f"Total de anotaciones: {total_labels}")
    print(f"Errores: {len(errors)}")

    for error in errors:
        print("ERROR:", error)

    if errors:
        raise SystemExit("Verificación fallida.")

    print("\nDataset de una sola clase verificado.")

if __name__ == "__main__":
    main()
