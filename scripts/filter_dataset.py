
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset"

SPLITS = ["train", "valid", "test"]

# Clase original de celulares en el dataset Roboflow
PHONE_CLASS_ID = 0

def main():
    total_before = 0
    total_after = 0
    removed = 0

    backup = ROOT / "dataset_backup"

    if not backup.exists():
        shutil.copytree(DATASET, backup)
        print(f"Copia de seguridad creada: {backup}")
    else:
        print(f"Copia de seguridad existente: {backup}")

    for split in SPLITS:
        labels_dir = DATASET / split / "labels"

        if not labels_dir.exists():
            raise FileNotFoundError(
                f"No se encontró la carpeta: {labels_dir}"
            )

        split_before = 0
        split_after = 0

        for label_file in labels_dir.glob("*.txt"):
            filtered_lines = []

            with open(label_file, "r", encoding="utf-8") as file:
                lines = file.readlines()

            for line in lines:
                parts = line.strip().split()

                if not parts:
                    continue

                class_id = int(parts[0])
                split_before += 1

                if class_id == PHONE_CLASS_ID:
                    # La clase celular seguirá siendo 0
                    parts[0] = "0"
                    filtered_lines.append(" ".join(parts) + "\n")
                    split_after += 1

            with open(label_file, "w", encoding="utf-8") as file:
                file.writelines(filtered_lines)

        total_before += split_before
        total_after += split_after
        removed += split_before - split_after

        print(f"\n{split.upper()}")
        print(f"Anotaciones originales: {split_before}")
        print(f"Anotaciones conservadas: {split_after}")
        print(f"Anotaciones eliminadas: {split_before - split_after}")

    print("\n" + "=" * 45)
    print("FILTRADO COMPLETADO")
    print("=" * 45)
    print(f"Anotaciones originales: {total_before}")
    print(f"Anotaciones conservadas: {total_after}")
    print(f"Anotaciones eliminadas: {removed}")


if __name__ == "__main__":
    main()
