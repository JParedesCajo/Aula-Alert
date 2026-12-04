
"""
Aula-Alert
Baseline clasico HOG + SVM para deteccion de celulares.

Incluye:
- Extraccion de caracteristicas HOG.
- Entrenamiento LinearSVC.
- Optimizacion del hiperparametro C.
- Deteccion mediante ventanas deslizantes multiescala.
- Non-Maximum Suppression.
- Calibracion del umbral sobre validacion.
- Evaluacion mediante IoU, Precision, Recall, F1 y mAP.
- Exportacion de metricas y graficas.

Semilla: 42
"""

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score


# ==========================================
# 1. CONFIGURACION GENERAL
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

SEED = 42

IMAGE_SIZE = 640

NEGATIVE_SAMPLES = 40

NMS_THRESHOLD = 0.40

MAX_DETECTIONS = 300

C_VALUES = [0.01, 0.1, 1.0]

EXT = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp"
}

HOG = cv2.HOGDescriptor(
    (32, 32),
    (16, 16),
    (8, 8),
    (8, 8),
    9
)


# ==========================================
# 2. INTERSECTION OVER UNION
# ==========================================

def iou(box, boxes):

    box = np.asarray(box, dtype=float)

    if not len(boxes):
        return np.empty(0)

    boxes = np.asarray(
        boxes, dtype=float
    ).reshape(-1, 4)

    wh = np.maximum(
        0,
        np.minimum(box[2:], boxes[:, 2:])
        - np.maximum(box[:2], boxes[:, :2])
    )

    intersection = wh.prod(axis=1)

    area_box = np.prod(
        np.maximum(0, box[2:] - box[:2])
    )

    areas_boxes = np.prod(
        np.maximum(
            0,
            boxes[:, 2:] - boxes[:, :2]
        ),
        axis=1
    )

    union = (
        area_box
        + areas_boxes
        - intersection
    )

    return intersection / np.maximum(
        1e-9, union
    )


# ==========================================
# 3. CARGA DEL DATASET YOLO
# ==========================================

def samples(root, split):

    image_dir = root / split / "images"
    label_dir = root / split / "labels"

    if not image_dir.exists():
        raise FileNotFoundError(image_dir)

    for path in sorted(image_dir.iterdir()):

        if path.suffix.lower() not in EXT:
            continue

        label = label_dir / f"{path.stem}.txt"

        if not label.exists():
            raise ValueError(
                f"Falta etiqueta: {label}"
            )

        image = cv2.imread(
            str(path),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:
            raise ValueError(
                f"Imagen invalida: {path}"
            )

        h, w = image.shape

        boxes = []

        for line in label.read_text(
            encoding="utf-8"
        ).splitlines():

            if not line.strip():
                continue

            c, x, y, bw, bh = map(
                float,
                line.split()
            )

            if c != 0 or bw <= 0 or bh <= 0:
                raise ValueError(
                    f"Etiqueta invalida: {label}"
                )

            box = np.array([
                (x - bw / 2) * w,
                (y - bh / 2) * h,
                (x + bw / 2) * w,
                (y + bh / 2) * h
            ])

            box = np.clip(
                box,
                0,
                [w, h, w, h]
            )

            if np.any(box[2:] <= box[:2]):
                raise ValueError(
                    f"Caja invalida: {label}"
                )

            boxes.append(box)

        yield (
            path,
            image,
            np.asarray(boxes).reshape(-1, 4)
        )


# ==========================================
# 4. EXTRACCION DE CARACTERISTICAS HOG
# ==========================================

def feat(image, box):

    x1 = int(np.floor(box[0]))
    y1 = int(np.floor(box[1]))

    x2 = int(np.ceil(box[2]))
    y2 = int(np.ceil(box[3]))

    crop = image[y1:y2, x1:x2]

    if crop.size == 0:
        raise ValueError("Recorte vacio")

    crop = cv2.resize(
        crop,
        (32, 32),
        interpolation=cv2.INTER_LINEAR
    )

    descriptor = HOG.compute(crop)

    return descriptor.ravel()


# ==========================================
# 5. GENERACION DE MUESTRAS
# ==========================================

def crops(root, split):

    rng = np.random.default_rng(SEED)

    X = []
    y = []

    for index, (_, image, boxes) in enumerate(
        samples(root, split), 1
    ):

        h, w = image.shape

        # ----------------------------------
        # Muestras positivas
        # ----------------------------------

        for box in boxes:

            X.append(feat(image, box))
            y.append(1)

            # Aumento de datos solo en train
            if split == "train":

                x1, y1, x2, y2 = map(int, [
                    np.floor(box[0]),
                    np.floor(box[1]),
                    np.ceil(box[2]),
                    np.ceil(box[3])
                ])

                crop = image[y1:y2, x1:x2]

                if crop.size > 0:

                    crop = cv2.resize(
                        crop, (32, 32)
                    )

                    flipped = cv2.flip(crop, 1)

                    X.append(
                        HOG.compute(flipped).ravel()
                    )

                    y.append(1)

        # ----------------------------------
        # Muestras negativas
        # ----------------------------------

        for _ in range(NEGATIVE_SAMPLES):

            if min(h, w) < 4:
                break

            ww = int(
                rng.uniform(0.025, 0.5) * w
            )

            hh = int(
                ww * rng.choice([0.5, 1.0, 2.0])
            )

            ww = max(4, min(w, ww))
            hh = max(4, min(h, hh))

            x = int(
                rng.integers(0, w - ww + 1)
            )

            z = int(
                rng.integers(0, h - hh + 1)
            )

            box = np.array([
                x,
                z,
                x + ww,
                z + hh
            ])

            # Evitar negativos sobre celulares
            if len(boxes):

                if iou(box, boxes).max() >= 0.05:
                    continue

                intersection_wh = np.maximum(
                    0,
                    np.minimum(
                        box[2:], boxes[:, 2:]
                    )
                    - np.maximum(
                        box[:2], boxes[:, :2]
                    )
                )

                intersection = (
                    intersection_wh.prod(axis=1)
                )

                phone_areas = np.prod(
                    boxes[:, 2:] - boxes[:, :2],
                    axis=1
                )

                coverage = intersection / np.maximum(
                    phone_areas, 1e-9
                )

                if coverage.max() > 0.20:
                    continue

            X.append(feat(image, box))
            y.append(0)

        if index % 100 == 0:

            print(
                f"{split}: {index} imagenes procesadas",
                flush=True
            )

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y)
    )


# ==========================================
# 6. ENTRENAMIENTO LINEAR SVM
# ==========================================

def train_svm(root, out):

    print(
        "\nExtrayendo caracteristicas HOG...",
        flush=True
    )

    X, y = crops(root, "train")
    V, z = crops(root, "valid")

    print("\nDATASET HOG")

    print("Ventanas train:", len(y))
    print("Positivas train:", int(y.sum()))
    print("Negativas train:", int((y == 0).sum()))

    print("Ventanas valid:", len(z))
    print("Positivas valid:", int(z.sum()))

    print("Dimensiones HOG:", X.shape[1])

    best_f1 = -1.0
    best_model = None

    grid = []

    print("\nOPTIMIZACION DE C")

    for C in C_VALUES:

        model = LinearSVC(
            C=C,
            class_weight="balanced",
            random_state=SEED,
            max_iter=5000
        )

        start = time.perf_counter()

        model.fit(X, y)

        prediction = model.predict(V)

        f1 = float(
            f1_score(
                z,
                prediction,
                zero_division=0
            )
        )

        elapsed = time.perf_counter() - start

        result = {
            "C": C,
            "f1_recortes_valid": f1,
            "training_seconds": elapsed
        }

        grid.append(result)

        print(result, flush=True)

        if f1 > best_f1:

            best_f1 = f1
            best_model = model

    if best_model is None:
        raise RuntimeError(
            "No se pudo entrenar SVM"
        )

    model_path = out / "hog_svm.joblib"

    joblib.dump(
        best_model,
        model_path
    )

    (out / "grid.json").write_text(
        json.dumps(grid, indent=2),
        encoding="utf-8"
    )

    print("\nMejor C:", best_model.C)
    print("Mejor F1 recortes:", best_f1)
    print("Modelo guardado:", model_path)

    del X, y, V, z

    return best_model


# ==========================================
# 7. DETECCION MULTIESCALA
# ==========================================

def detect(image, svm):

    h, w = image.shape

    scale = IMAGE_SIZE / max(h, w)

    base = cv2.resize(
        image,
        (
            max(1, round(w * scale)),
            max(1, round(h * scale))
        )
    )

    detector = np.r_[
        svm.coef_.ravel(),
        svm.intercept_
    ].astype(np.float32)

    HOG.setSVMDetector(detector)

    candidates = []
    scores = []

    # Diferentes relaciones de aspecto
    for ratio in (0.5, 1.0, 2.0):

        ww = max(
            32,
            round(base.shape[1] / ratio)
        )

        hh = max(32, base.shape[0])

        resized = cv2.resize(
            base,
            (ww, hh)
        )

        sx = ww / w
        sy = hh / h

        rects, weights = HOG.detectMultiScale(
    resized,
    -0.75,
    (8, 8),
    (0, 0),
    1.2,
    0,
    False
)

        for rect, score in zip(
            rects,
            np.asarray(weights).ravel()
        ):

            x, y, bw, bh = rect

            x1 = max(0, x / sx)
            y1 = max(0, y / sy)

            x2 = min(w, (x + bw) / sx)
            y2 = min(h, (y + bh) / sy)

            if x2 <= x1 or y2 <= y1:
                continue

            candidates.append([
                x1,
                y1,
                x2 - x1,
                y2 - y1
            ])

            scores.append(float(score))

    if not candidates:
        return []

    # --------------------------------------
    # NON-MAXIMUM SUPPRESSION
    # --------------------------------------

    # OpenCV requiere puntuaciones positivas.
    # El desplazamiento conserva el orden SVM.

    offset = max(
        1.0,
        1.0 - min(scores)
    )

    shifted_scores = [
        s + offset for s in scores
    ]

    ids = cv2.dnn.NMSBoxes(
        candidates,
        shifted_scores,
        0.0,
        NMS_THRESHOLD
    )

    if ids is None or len(ids) == 0:
        return []

    ids = sorted(
        np.asarray(ids).ravel(),
        key=lambda j: scores[j],
        reverse=True
    )[:MAX_DETECTIONS]

    output = []

    for j in ids:

        x, y, bw, bh = candidates[j]

        box = np.array([
            x,
            y,
            min(w, x + bw),
            min(h, y + bh)
        ])

        output.append(
            (scores[j], box)
        )

    return output


# ==========================================
# 8. EVALUACION DE DETECCIONES
# ==========================================

def match_detections(
    records,
    gt,
    iou_threshold
):

    used = {
        key: set()
        for key in gt
    }

    sorted_records = sorted(
        records,
        key=lambda item: -item[0]
    )

    scores = []
    tp = []
    fp = []
    overlaps = []

    for score, key, box in sorted_records:

        ov = iou(box, gt[key])

        order = np.argsort(-ov)

        match = next(
            (
                int(j)
                for j in order
                if ov[j] >= iou_threshold
                and int(j) not in used[key]
            ),
            None
        )

        scores.append(float(score))

        if match is not None:

            used[key].add(match)

            tp.append(1)
            fp.append(0)

            overlaps.append(
                float(ov[match])
            )

        else:

            tp.append(0)
            fp.append(1)

            overlaps.append(0.0)

    return {
        "scores": np.asarray(scores),
        "tp": np.asarray(tp, dtype=int),
        "fp": np.asarray(fp, dtype=int),
        "overlaps": np.asarray(overlaps),
        "total_gt": sum(
            len(v) for v in gt.values()
        )
    }


# ==========================================
# 9. CALCULO DE AVERAGE PRECISION
# ==========================================

def average_precision(matched):

    total_gt = matched["total_gt"]

    if total_gt == 0:
        return 0.0

    tp = np.cumsum(matched["tp"])
    fp = np.cumsum(matched["fp"])

    recall = tp / total_gt

    precision = tp / np.maximum(
        1, tp + fp
    )

    # Interpolacion de 101 puntos
    ap = np.mean([
        np.max(
            precision[recall >= r],
            initial=0.0
        )
        for r in np.linspace(0, 1, 101)
    ])

    return float(ap)


# ==========================================
# 10. METRICAS PARA UN UMBRAL SVM
# ==========================================

def metrics_at_threshold(
    matched,
    threshold
):

    mask = matched["scores"] >= threshold

    tp = int(
        matched["tp"][mask].sum()
    )

    fp = int(
        matched["fp"][mask].sum()
    )

    fn = matched["total_gt"] - tp

    precision = tp / max(1, tp + fp)

    recall = tp / max(1, tp + fn)

    f1 = (
        2 * precision * recall
        / max(1e-12, precision + recall)
    )

    valid_overlaps = matched["overlaps"][
        mask & (matched["tp"] == 1)
    ]

    mean_iou = (
        float(valid_overlaps.mean())
        if len(valid_overlaps)
        else 0.0
    )

    return {
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "mean_iou_tp": mean_iou
    }


# ==========================================
# 11. CALIBRACION SOBRE VALIDACION
# ==========================================

def calibrate_threshold(matched, out):

    print("\nCALIBRANDO UMBRAL SVM")

    calibration = []

    scores = matched["scores"]

    if len(scores):

        upper = max(
            3.0,
            float(scores.max()) + 0.05
        )

        thresholds = np.unique(
            np.r_[
                np.arange(-0.75, upper, 0.1),
                np.quantile(
                    scores,
                    np.linspace(0, 1, 101)
                ),
                0.0
            ]
        )

    else:
        thresholds = np.array([0.0])

    best_result = None

    for threshold in thresholds:

        result = metrics_at_threshold(
            matched,
            float(threshold)
        )

        calibration.append(result)

        # Maximizar F1.
        # En empate, priorizar precision.

        if (
            best_result is None
            or result["f1"] > best_result["f1"]
            or (
                result["f1"] == best_result["f1"]
                and result["precision"]
                > best_result["precision"]
            )
        ):

            best_result = result

    best_threshold = best_result["threshold"]

    (out / "threshold_calibration.json").write_text(
        json.dumps(calibration, indent=2),
        encoding="utf-8"
    )

    (out / "selected_threshold.json").write_text(
        json.dumps(best_result, indent=2),
        encoding="utf-8"
    )

    with (
        out / "threshold_calibration.csv"
    ).open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=calibration[0].keys()
        )

        writer.writeheader()
        writer.writerows(calibration)

    print("\nMEJOR UMBRAL")

    print(
        json.dumps(
            best_result,
            indent=2
        )
    )

    # --------------------------------------
    # Grafica de calibracion
    # --------------------------------------

    thresholds = [
        row["threshold"]
        for row in calibration
    ]

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    ax.plot(
        thresholds,
        [r["precision"] for r in calibration],
        label="Precision"
    )

    ax.plot(
        thresholds,
        [r["recall"] for r in calibration],
        label="Recall"
    )

    ax.plot(
        thresholds,
        [r["f1"] for r in calibration],
        label="F1-Score"
    )

    ax.axvline(
        best_threshold,
        linestyle="--",
        label=f"Umbral optimo: {best_threshold:.3f}"
    )

    ax.set_title(
        "Aula-Alert | Calibracion HOG + SVM"
    )

    ax.set_xlabel("Margen de decision SVM")
    ax.set_ylabel("Metrica")

    ax.set_ylim(0, 1)

    ax.grid(alpha=0.25)
    ax.legend()

    plt.tight_layout()

    plt.savefig(
        out / "threshold_calibration.png",
        dpi=150
    )

    plt.close(fig)

    return best_threshold


# ==========================================
# 12. CURVA PRECISION-RECALL
# ==========================================

def save_pr_curve(matched, out, split):

    tp = np.cumsum(matched["tp"])
    fp = np.cumsum(matched["fp"])

    recall = tp / max(
        1,
        matched["total_gt"]
    )

    precision = tp / np.maximum(
        1,
        tp + fp
    )

    ap = average_precision(matched)

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    ax.plot(
        recall,
        precision,
        label=f"AP50 = {ap:.4f}"
    )

    ax.set_title(
        f"HOG + SVM | Precision-Recall ({split})"
    )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.grid(alpha=0.25)
    ax.legend()

    plt.tight_layout()

    plt.savefig(
        out / f"precision_recall_{split}.png",
        dpi=150
    )

    plt.close(fig)


# ==========================================
# 13. PROGRAMA PRINCIPAL
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="Aula-Alert HOG + SVM"
    )

    parser.add_argument(
        "--data",
        default=str(ROOT / "dataset_v3")
    )

    parser.add_argument(
        "--split",
        choices=["valid", "test"],
        default="valid"
    )

    parser.add_argument(
        "--load",
        action="store_true"
    )

    args = parser.parse_args()

    cv2.setNumThreads(2)

    root = Path(args.data).resolve()

    out = (
        ROOT
        / "figures"
        / "baseline_hog_svm_v2"
    )

    out.mkdir(
        parents=True,
        exist_ok=True
    )

    model_path = out / "hog_svm.joblib"

    threshold_path = (
        out / "selected_threshold.json"
    )

    # Proteger el conjunto de prueba
    if args.split == "test" and not args.load:

        parser.error(
            "Para test utiliza --load despues "
            "de entrenar y calibrar en validacion."
        )

    if args.split == "test":

        if not threshold_path.exists():

            parser.error(
                "Primero debes calibrar el "
                "umbral sobre validacion."
            )

    # --------------------------------------
    # CARGA O ENTRENAMIENTO DEL MODELO
    # --------------------------------------

    if args.load:

        if not model_path.exists():

            raise FileNotFoundError(
                f"Modelo no encontrado: {model_path}"
            )

        svm = joblib.load(model_path)

        print("Modelo cargado:", model_path)

    else:

        svm = train_svm(root, out)

        # Eliminar umbral de un modelo anterior
        if threshold_path.exists():
            threshold_path.unlink()

    # --------------------------------------
    # DETECCION SOBRE IMAGENES COMPLETAS
    # --------------------------------------

    records = []
    gt = {}
    times = []

    print(f"\nEVALUANDO SPLIT: {args.split}")

    for index, (
        path,
        image,
        boxes
    ) in enumerate(
        samples(root, args.split), 1
    ):

        start = time.perf_counter()

        predictions = detect(
            image,
            svm
        )

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        times.append(elapsed)

        gt[path.name] = boxes

        records.extend([
            (
                score,
                path.name,
                box
            )
            for score, box in predictions
        ])

        if index % 10 == 0:

            print(
                "Imagenes evaluadas:",
                index,
                flush=True
            )

    if not gt:

        raise RuntimeError(
            "No hay imagenes para evaluar"
        )

    print("Detecciones candidatas:", len(records))

    # --------------------------------------
    # EMPAREJAMIENTO IoU 0.50
    # --------------------------------------

    matched50 = match_detections(
        records,
        gt,
        0.50
    )

    # --------------------------------------
    # CALIBRACION DEL UMBRAL
    # --------------------------------------

    if args.split == "valid":

        best_threshold = calibrate_threshold(
            matched50,
            out
        )

    else:

        config = json.loads(
            threshold_path.read_text(
                encoding="utf-8"
            )
        )

        best_threshold = float(
            config["threshold"]
        )

        print(
            "Umbral obtenido de validacion:",
            best_threshold
        )

    # --------------------------------------
    # CALCULO mAP50 Y mAP50:95
    # --------------------------------------

    aps = []

    for threshold in np.linspace(
        0.50, 0.95, 10
    ):

        if np.isclose(threshold, 0.50):

            matched = matched50

        else:

            matched = match_detections(
                records,
                gt,
                float(threshold)
            )

        aps.append(
            average_precision(matched)
        )

    # --------------------------------------
    # METRICAS FINALES
    # --------------------------------------

    selected = metrics_at_threshold(
        matched50,
        best_threshold
    )

    result = {

        "split": args.split,

        "images": len(gt),

        "instances": matched50["total_gt"],

        "C": float(svm.C),

        "precision": selected["precision"],

        "recall": selected["recall"],

        "f1": selected["f1"],

        "mAP50": aps[0],

        "mAP50_95": float(np.mean(aps)),

        "mean_iou_tp": selected["mean_iou_tp"],

        "tp": selected["tp"],

        "fp": selected["fp"],

        "fn": selected["fn"],

        "fp_per_image": (
            selected["fp"] / len(gt)
        ),

        "latency_mean_ms": float(
            np.mean(times)
        ),

        "latency_p50_ms": float(
            np.median(times)
        ),

        "latency_p95_ms": float(
            np.percentile(times, 95)
        ),

        "fps_estimated": float(
            1000 / max(
                1e-9,
                np.mean(times)
            )
        ),

        "score_threshold": best_threshold,

        "seed": SEED
    }

    # --------------------------------------
    # EXPORTAR CSV
    # --------------------------------------

    csv_path = (
        out / f"metrics_{args.split}.csv"
    )

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=result.keys()
        )

        writer.writeheader()
        writer.writerow(result)

    # --------------------------------------
    # EXPORTAR JSON
    # --------------------------------------

    json_path = (
        out / f"metrics_{args.split}.json"
    )

    json_path.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8"
    )

    # --------------------------------------
    # GUARDAR CURVA PRECISION-RECALL
    # --------------------------------------

    save_pr_curve(
        matched50,
        out,
        args.split
    )

    print("\n" + "=" * 50)

    print("RESULTADOS HOG + SVM")

    print("=" * 50)

    print(
        json.dumps(result, indent=2)
    )

    print("\nResultados guardados en:")

    print(out)


if __name__ == "__main__":
    main()
