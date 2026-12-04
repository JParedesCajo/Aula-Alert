
import csv
import random
from pathlib import Path

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pywt

from skimage.feature import hog
from skimage.metrics import structural_similarity


# ==========================================
# 1. CONFIGURACION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "dataset_v3" / "train" / "images"

OUTPUT = ROOT / "figures" / "signal_analysis"

OUTPUT.mkdir(parents=True, exist_ok=True)

SEED = 42
random.seed(SEED)

IMG_SIZE = 640

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


# ==========================================
# 2. CARGAR IMAGENES
# ==========================================

images = sorted([
    p for p in DATASET.iterdir()
    if p.suffix.lower() in EXTENSIONS
])

if not images:
    raise RuntimeError(
        "No se encontraron imagenes en el dataset"
    )

print("Imagenes disponibles:", len(images))


# ==========================================
# 3. FUNCIONES DE ANALISIS
# ==========================================

def calculate_entropy(image):

    histogram = np.bincount(
        image.ravel(),
        minlength=256
    ).astype(float)

    probabilities = histogram / histogram.sum()

    probabilities = probabilities[
        probabilities > 0
    ]

    return float(
        -np.sum(
            probabilities * np.log2(probabilities)
        )
    )


def analyze_image(path):

    image = cv2.imread(str(path))

    if image is None:
        print("Imagen invalida:", path.name)
        return None

    original_h, original_w = image.shape[:2]

    # Redimensionar conservando proporcion
    ratio = IMG_SIZE / max(original_h, original_w)

    image = cv2.resize(
        image,
        (
            max(1, round(original_w * ratio)),
            max(1, round(original_h * ratio))
        )
    )

    rgb = cv2.cvtColor(
        image, cv2.COLOR_BGR2RGB
    )

    gray = cv2.cvtColor(
        image, cv2.COLOR_BGR2GRAY
    )

    # ======================================
    # 4. FILTRADO DE MEDIANA
    # ======================================

    median = cv2.medianBlur(gray, 3)

    # ======================================
    # 5. MEJORA DE CONTRASTE CLAHE
    # ======================================

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)

    # ======================================
    # 6. TRANSFORMADA DE FOURIER
    # ======================================

    fft = np.fft.fft2(gray)

    fft_shift = np.fft.fftshift(fft)

    spectrum = np.log1p(
        np.abs(fft_shift)
    )

    # ======================================
    # 7. TRANSFORMADA WAVELET
    # ======================================

    LL, (LH, HL, HH) = pywt.dwt2(
        gray.astype(np.float32) / 255.0,
        "db4"
    )

    # Energia relativa de las subbandas
    bands = [LL, LH, HL, HH]

    energies = [
        float(np.sum(band ** 2))
        for band in bands
    ]

    total_energy = sum(energies) + 1e-12

    energies = [
        energy / total_energy
        for energy in energies
    ]

    # ======================================
    # 8. EXTRACCION DE HOG
    # ======================================

    hog_features, hog_image = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        visualize=True,
        feature_vector=True
    )

    # ======================================
    # 9. ESTADISTICAS
    # ======================================

    stats = {
        "image": path.name,
        "original_width": original_w,
        "original_height": original_h,

        "mean_intensity": float(gray.mean()),
        "std_intensity": float(gray.std()),

        "entropy_original": calculate_entropy(gray),
        "entropy_median": calculate_entropy(median),
        "entropy_clahe": calculate_entropy(enhanced),

        "ssim_median": structural_similarity(
            gray, median, data_range=255
        ),

        "ssim_clahe": structural_similarity(
            gray, enhanced, data_range=255
        ),

        "wavelet_LL": energies[0],
        "wavelet_LH": energies[1],
        "wavelet_HL": energies[2],
        "wavelet_HH": energies[3],

        "hog_dimensions": len(hog_features)
    }

    # ======================================
    # 10. GENERAR FIGURAS
    # ======================================

    fig, axes = plt.subplots(
        3, 4,
        figsize=(16, 12)
    )

    axes = axes.ravel()

    panels = [
        (rgb, "Imagen original", None),

        (gray, "Escala de grises", "gray"),

        (median, "Filtro de mediana", "gray"),

        (enhanced, "CLAHE", "gray"),

        (spectrum, "Espectro FFT", "magma"),

        (hog_image, "Descriptor HOG", "gray"),

        (LL, "Wavelet LL", "gray"),

        (np.abs(LH), "Wavelet LH", "gray"),

        (np.abs(HL), "Wavelet HL", "gray"),

        (np.abs(HH), "Wavelet HH", "gray")
    ]

    for ax, (img, title, cmap) in zip(
        axes, panels
    ):
        ax.imshow(img, cmap=cmap)
        ax.set_title(title)
        ax.axis("off")

    axes[10].hist(
        gray.ravel(),
        bins=256,
        range=(0, 256),
        color="gray"
    )

    axes[10].set_title(
        "Histograma original"
    )

    axes[10].set_xlabel("Intensidad")
    axes[10].set_ylabel("Frecuencia")

    axes[11].hist(
        enhanced.ravel(),
        bins=256,
        range=(0, 256),
        color="steelblue"
    )

    axes[11].set_title(
        "Histograma CLAHE"
    )

    axes[11].set_xlabel("Intensidad")

    fig.suptitle(
        "AULA-ALERT | Analisis de senales",
        fontsize=18
    )

    plt.tight_layout()

    destination = OUTPUT / f"{path.stem}.png"

    plt.savefig(
        destination,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Figura generada:", destination.name)

    return stats


# ==========================================
# 11. SELECCIONAR MUESTRAS
# ==========================================

classroom = [
    p for p in images
    if p.name.startswith("classroom_")
]

openimages = [
    p for p in images
    if p.name.startswith("oi_")
]

negatives = [
    p for p in images
    if p.name.startswith("negative_")
]

selected = (
    random.sample(classroom, min(3, len(classroom)))
    + random.sample(openimages, min(3, len(openimages)))
    + random.sample(negatives, min(3, len(negatives)))
)

if not selected:
    selected = random.sample(
        images, min(9, len(images))
    )

results = []


# ==========================================
# 12. EJECUTAR ANALISIS
# ==========================================

for path in selected:

    result = analyze_image(path)

    if result is not None:
        results.append(result)


# ==========================================
# 13. EXPORTAR RESULTADOS CSV
# ==========================================

if results:

    csv_path = OUTPUT / "signal_metrics.csv"

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    print("Metricas guardadas:", csv_path)


print("\nANALISIS ESPECTRAL FINALIZADO")

print("Imagenes analizadas:", len(results))

print("Resultados:", OUTPUT)
