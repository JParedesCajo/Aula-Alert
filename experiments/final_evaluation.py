
"""
Aula-Alert | Evaluacion final y MLflow
Evaluacion sin reentrenamiento.
"""

import csv
import json
import hashlib
from pathlib import Path

import torch
import mlflow
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from mlflow.tracking import MlflowClient
from ultralytics import YOLO


# ==========================================
# 1. CONFIGURACION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "dataset_v3" / "data.yaml"

OUTPUT = ROOT / "figures" / "final_evaluation"

OUTPUT.mkdir(parents=True, exist_ok=True)

MLFLOW_URI = "http://localhost:5050"

EXPERIMENT = "Aula-Alert"

E05_RUN_ID = "eb624b52480342cb9ef5fdad8aed7e58"

DEVICE = 0 if torch.cuda.is_available() else "cpu"

MODELS = {
    "E03": (
        ROOT / "runs" / "aula_alert"
        / "phone_detector_e03"
        / "weights" / "best.pt"
    ),
    "E05": ROOT / "e05_backup.pt"
}


# ==========================================
# 2. EVALUACION YOLO
# ==========================================

def evaluate_model(name, path, split):

    if not path.exists():
        raise FileNotFoundError(path)

    print(f"\nEvaluando {name} | {split}")

    model = YOLO(str(path))

    metrics = model.val(
        data=str(DATASET),
        split=split,
        imgsz=640,
        batch=4,
        workers=0,
        device=DEVICE,
        plots=True,
        project=str(OUTPUT),
        name=f"{name}_{split}",
        exist_ok=True
    )

    p = float(metrics.box.mp)
    r = float(metrics.box.mr)

    f1 = 2 * p * r / max(p + r, 1e-12)

    result = {
        "model": name,
        "split": split,
        "precision": p,
        "recall": r,
        "f1": f1,
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
        "inference_ms": float(
            metrics.speed["inference"]
        )
    }

    print(json.dumps(result, indent=2))

    save_dir = Path(metrics.save_dir)

    (save_dir / "metrics.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8"
    )

    del model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result, save_dir


# ==========================================
# 3. REGISTRAR METRICAS Y ARTEFACTOS
# ==========================================

def log_evaluation(client, run_id, result, folder):

    split = result["split"]

    prefix = "val" if split == "val" else "test"

    for key, value in result.items():

        if isinstance(value, (int, float)):

            client.log_metric(
                run_id,
                f"{prefix}_{key}",
                float(value)
            )

    client.log_artifacts(
        run_id,
        str(folder),
        artifact_path=f"evaluation/{prefix}"
    )


# ==========================================
# 4. REGISTRAR HISTORIAL DE ENTRENAMIENTO
# ==========================================

def log_history(client, run_id, model_name):

    folder = (
        ROOT / "runs" / "aula_alert"
        / f"phone_detector_{model_name.lower()}"
    )

    results_path = folder / "results.csv"
    args_path = folder / "args.yaml"

    if args_path.exists():

        client.log_artifact(
            run_id,
            str(args_path),
            artifact_path="training"
        )

    if not results_path.exists():
        return

    client.log_artifact(
        run_id,
        str(results_path),
        artifact_path="training"
    )

    with results_path.open(
        encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)

        for index, row in enumerate(reader, 1):

            row = {
                k.strip(): v
                for k, v in row.items()
                if k is not None
            }

            step = int(float(
                row.get("epoch", index)
            ))

            for key, value in row.items():

                if key == "epoch":
                    continue

                try:

                    number = float(value)

                    metric_name = (
                        key.replace("(", "_")
                        .replace(")", "")
                        .replace(":", "_")
                    )

                    client.log_metric(
                        run_id,
                        f"history/{metric_name}",
                        number,
                        step=step
                    )

                except (ValueError, TypeError):
                    continue


# ==========================================
# 5. REGISTRAR BASELINE CLASICO
# ==========================================

def register_baseline():

    folder = (
        ROOT / "figures"
        / "baseline_hog_svm_v2"
    )

    metrics_path = folder / "metrics_valid.json"

    if not metrics_path.exists():

        print("Baseline no encontrado")

        return None

    result = json.loads(
        metrics_path.read_text(
            encoding="utf-8"
        )
    )

    with mlflow.start_run(
        run_name="HOG-SVM-V2"
    ):

        mlflow.log_params({
            "architecture": "HOG + LinearSVC",
            "dataset": "V3",
            "C": result["C"],
            "seed": 42,
            "hog_dimensions": 324,
            "window_size": 32,
            "negative_samples": 40,
            "score_threshold": result[
                "score_threshold"
            ]
        })

        for key, value in result.items():

            if isinstance(value, (int, float)):

                mlflow.log_metric(
                    f"val_{key}",
                    float(value)
                )

        mlflow.set_tag(
            "model_type",
            "classical_baseline"
        )

        mlflow.log_artifacts(
            str(folder),
            artifact_path="baseline"
        )

    result["model"] = "HOG + SVM"
    result["split"] = "val"

    return result


# ==========================================
# 6. REGISTRAR ESCALABILIDAD
# ==========================================

def register_scalability():

    folder = ROOT / "figures" / "scalability"

    summary = folder / "scalability_summary.csv"

    if not summary.exists():
        return

    with mlflow.start_run(
        run_name="Pipeline-Scalability"
    ):

        mlflow.log_params({
            "broker": "Apache Kafka 3.9.1",
            "spark": "3.5.5",
            "spark_master": "local[2]",
            "partitions": 2,
            "trigger_seconds": 2,
            "inference": "FastAPI CPU",
            "model": "E05"
        })

        total_sent = 0
        total_persisted = 0

        with summary.open(
            encoding="utf-8-sig"
        ) as file:

            for row in csv.DictReader(file):

                fps = int(
                    row["configured_fps"]
                )

                total_sent += int(
                    row["frames_sent"]
                )

                total_persisted += int(
                    row["frames_persisted"]
                )

                for key in (
                    "observed_throughput_fps",
                    "pipeline_mean_ms",
                    "pipeline_p95_ms",
                    "service_p95_ms",
                    "delivery_pct"
                ):

                    mlflow.log_metric(
                        key,
                        float(row[key]),
                        step=fps
                    )

        mlflow.log_metrics({
            "total_frames_sent": total_sent,
            "total_frames_persisted": total_persisted,
            "delivery_total_pct": (
                100 * total_persisted
                / max(1, total_sent)
            )
        })

        mlflow.log_artifacts(
            str(folder),
            artifact_path="scalability"
        )


# ==========================================
# 7. GENERAR TABLA Y GRAFICAS
# ==========================================

def save_comparison(results):

    keys = [
        "model",
        "split",
        "precision",
        "recall",
        "f1",
        "mAP50",
        "mAP50_95"
    ]

    with (
        OUTPUT / "model_comparison.csv"
    ).open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=keys,
            extrasaction="ignore"
        )

        writer.writeheader()
        writer.writerows(results)

    for split in ("val", "test"):

        selected = [
            row for row in results
            if row["split"] == split
        ]

        if not selected:
            continue

        metric_names = [
            "precision",
            "recall",
            "f1",
            "mAP50",
            "mAP50_95"
        ]

        fig, ax = plt.subplots(
            figsize=(12, 6)
        )

        width = 0.8 / len(selected)

        for index, row in enumerate(selected):

            positions = [
                i + index * width
                for i in range(len(metric_names))
            ]

            values = [
                row[key] * 100
                for key in metric_names
            ]

            bars = ax.bar(
                positions,
                values,
                width,
                label=row["model"]
            )

            ax.bar_label(
                bars,
                fmt="%.2f",
                fontsize=8
            )

        ax.set_xticks([
            i + width * (len(selected) - 1) / 2
            for i in range(len(metric_names))
        ])

        ax.set_xticklabels(metric_names)

        ax.set_ylim(0, 110)

        ax.set_ylabel("Porcentaje (%)")

        ax.set_title(
            f"Aula-Alert | Comparacion {split.upper()}"
        )

        ax.legend()
        ax.grid(axis="y", alpha=0.2)

        plt.tight_layout()

        plt.savefig(
            OUTPUT / f"comparison_{split}.png",
            dpi=180
        )

        plt.close(fig)


# ==========================================
# 8. PROGRAMA PRINCIPAL
# ==========================================

def main():

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)

    client = MlflowClient()

    results = []

    # Verificar modelo desplegado E05

    e05_run = client.get_run(E05_RUN_ID)

    actual_hash = hashlib.sha256(
        MODELS["E05"].read_bytes()
    ).hexdigest()

    expected_hash = e05_run.data.params.get(
        "checkpoint_sha256"
    )

    if actual_hash != expected_hash:

        raise RuntimeError(
            "El checkpoint E05 no coincide "
            "con el registrado en MLflow"
        )

    print("Checkpoint E05 verificado")

    # --------------------------------------
    # Evaluacion E03
    # --------------------------------------

    with mlflow.start_run(
        run_name="YOLO-E03"
    ) as run:

        run_id = run.info.run_id

        mlflow.log_params({
            "architecture": "YOLO26n",
            "dataset": "V2",
            "imgsz": 640,
            "seed": 42
        })

        for split in ("val", "test"):

            result, folder = evaluate_model(
                "E03",
                MODELS["E03"],
                split
            )

            results.append(result)

            log_evaluation(
                client,
                run_id,
                result,
                folder
            )

        mlflow.log_artifact(
            str(MODELS["E03"]),
            artifact_path="weights"
        )

        log_history(client, run_id, "E03")

    # --------------------------------------
    # Evaluacion E05
    # --------------------------------------

    for split in ("val", "test"):

        result, folder = evaluate_model(
            "E05",
            MODELS["E05"],
            split
        )

        results.append(result)

        log_evaluation(
            client,
            E05_RUN_ID,
            result,
            folder
        )

    log_history(client, E05_RUN_ID, "E05")

    # --------------------------------------
    # Baseline y escalabilidad
    # --------------------------------------

    baseline = register_baseline()

    if baseline is not None:
        results.append(baseline)

    register_scalability()

    # --------------------------------------
    # Resultados finales
    # --------------------------------------

    save_comparison(results)

    print("\n" + "=" * 50)
    print("EVALUACION FINAL COMPLETADA")
    print("=" * 50)

    print(json.dumps(results, indent=2))

    print("\nResultados:", OUTPUT)

    print("MLflow:", MLFLOW_URI)


if __name__ == "__main__":
    main()
