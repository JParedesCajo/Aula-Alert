
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent

SOURCE = ROOT / "dataset_v2"
TARGET = ROOT / "dataset_v3"
NEGATIVES = ROOT / "hard_negatives"

if TARGET.exists():
    raise RuntimeError(
        "dataset_v3 ya existe"
    )

shutil.copytree(SOURCE, TARGET)

images = list(
    (NEGATIVES / "images").glob("*.jpg")
)

for image in images:

    shutil.copy2(
        image,
        TARGET / "train" / "images" / image.name
    )

    label = (
        TARGET / "train" / "labels"
        / f"{image.stem}.txt"
    )

    label.write_text("", encoding="utf-8")

# Eliminar caches de anotaciones anteriores
for cache in TARGET.rglob("*.cache"):
    cache.unlink()

yaml_content = f"""
path: "{TARGET.resolve().as_posix()}"
train: train/images
val: valid/images
test: test/images

nc: 1
names:
  0: cell-phone
"""

(TARGET / "data.yaml").write_text(
    yaml_content.strip(),
    encoding="utf-8"
)

print("Dataset V3 creado")
print("Negativos incorporados:", len(images))

for split in ["train", "valid", "test"]:

    files = list(
        (TARGET / split / "images").glob("*")
    )

    print(split, ":", len(files), "imagenes")
