
import random
import re
import shutil
from pathlib import Path
from collections import defaultdict

import fiftyone.zoo as foz

ROOT = Path(__file__).resolve().parent
OLD = ROOT / "dataset"
NEW = ROOT / "dataset_v2"

SEED = 42
random.seed(SEED)

for split in ["train", "valid", "test"]:
    (NEW / split / "images").mkdir(
        parents=True, exist_ok=True
    )
    (NEW / split / "labels").mkdir(
        parents=True, exist_ok=True
    )

# ==========================================
# 1. Recuperar dataset original por video
# ==========================================

groups = defaultdict(dict)

for split in ["train", "valid", "test"]:
    for img in (OLD / split / "images").glob("*"):
        if img.suffix.lower() not in [
            ".jpg", ".jpeg", ".png"
        ]:
            continue

        match = re.match(
            r"Class_\d+_Video_\d+", img.name
        )

        if not match:
            continue

        label = (
            OLD / split / "labels"
            / f"{img.stem}.txt"
        )

        groups[match.group()][img.name] = (
            img, label
        )

videos = sorted(groups.keys())
random.shuffle(videos)

if len(videos) < 3:
    raise RuntimeError(
        "No hay suficientes videos independientes"
    )

n_train = max(1, int(len(videos) * 0.70))
n_valid = max(1, int(len(videos) * 0.15))

assignments = {
    "train": videos[:n_train],
    "valid": videos[n_train:n_train+n_valid],
    "test": videos[n_train+n_valid:]
}

for split, selected in assignments.items():
    print(split, "Videos:", selected)

    for video in selected:
        for img, label in groups[video].values():
            if not label.exists():
                print("Sin anotacion:", img.name)
                continue

            name = "classroom_" + img.stem

            shutil.copy2(
                img,
                NEW / split / "images"
                / f"{name}{img.suffix}"
            )

            shutil.copy2(
                label,
                NEW / split / "labels"
                / f"{name}.txt"
            )

# ==========================================
# 2. Descargar Open Images V7
# ==========================================

def download_openimages(
    source_split, target_split,
    max_samples, classes, negative=False
):
    ds = foz.load_zoo_dataset(
        "open-images-v7",
        split=source_split,
        label_types=["detections"],
        classes=classes,
        max_samples=max_samples,
        shuffle=True,
        seed=SEED,
        dataset_name=(
            f"aula_{target_split}_{negative}"
        )
    )

    count = 0

    for sample in ds:
        src = Path(sample.filepath)

        detections = (
            sample.ground_truth.detections
        )

        boxes = []

        for det in detections:
            if det.label.lower() != "mobile phone":
                continue

            x, y, w, h = det.bounding_box

            if w <= 0 or h <= 0:
                continue

            boxes.append(
                f"0 {x+w/2:.6f} {y+h/2:.6f} "
                f"{w:.6f} {h:.6f}"
            )

        if negative and boxes:
            continue

        if not negative and not boxes:
            continue

        name = f"oi_{source_split}_{src.stem}"

        shutil.copy2(
            src,
            NEW / target_split / "images"
            / f"{name}{src.suffix}"
        )

        label_file = (
            NEW / target_split / "labels"
            / f"{name}.txt"
        )

        label_file.write_text(
            "\n".join(boxes),
            encoding="utf-8"
        )

        count += 1

    print(target_split, "Exportadas:", count)

# Imagenes positivas
download_openimages(
    "train", "train", 500, ["Mobile phone"]
)

download_openimages(
    "validation", "valid", 100,
    ["Mobile phone"]
)

download_openimages(
    "test", "test", 100, ["Mobile phone"]
)

# Candidatas negativas de entrenamiento.
# Revisar visualmente antes de entrenar.
download_openimages(
    "train", "train", 100,
    ["Calculator", "Remote control"],
    negative=True
)

# ==========================================
# 3. Generar configuracion YOLO
# ==========================================

yaml_content = f"""
path: "{NEW.resolve().as_posix()}"
train: train/images
val: valid/images
test: test/images

nc: 1
names:
  0: cell-phone
"""

(NEW / "data.yaml").write_text(
    yaml_content.strip(),
    encoding="utf-8"
)

print("\nDATASET GENERADO")

for split in ["train", "valid", "test"]:
    images = list(
        (NEW / split / "images").glob("*")
    )

    print(split, ":", len(images), "imagenes")

print("Configuracion:", NEW / "data.yaml")
