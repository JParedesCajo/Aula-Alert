
import hashlib
import json
from pathlib import Path

import mlflow
import torch

from mlflow.tracking import MlflowClient
from ultralytics import YOLO


# ==========================================
# CONFIGURACION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

TRACKING_URI = "http://localhost:5050"

RUN_ID = "eb624b52480342cb9ef5fdad8aed7e58"

MODEL_PATH = ROOT / "e05_backup.pt"

DATASET = ROOT / "dataset_v3" / "data.yaml"

OUTPUT = ROOT / "figures" / "mlflow_validation_e05"

OUTPUT.mkdir(parents=True, exist_ok=True)


def main():

    mlflow.set_tracking_uri(TRACKING_URI)

    client = MlflowClient()

    run = client.get_run(RUN_ID)

    print("Ejecucion:", run.info.run_id)

    # ======================================
    # 1. VERIFICAR CHECKPOINT
    # ======================================

    sha256 = hashlib.sha256(
        MODEL_PATH.read_bytes()
    ).hexdigest()

    registered_hash = run.data.params.get(
        "checkpoint_sha256"
    )

    if sha256 != registered_hash:
        raise RuntimeError(
            "El checkpoint no coincide con "
            "el modelo registrado en MLflow"
        )

    print("SHA-256 verificado correctamente")

    # ======================================
    # 2. VALIDAR MODELO RECUPERADO
    # ======================================

    device = (
        0 if torch.cuda.is_available()
        else "cpu"
    )

    print("Dispositivo:", device)

    model = YOLO(str(MODEL_PATH))

    validation = model.val(
        data=str(DATASET),
        split="val",
        imgsz=640,
        batch=4,
        workers=0,
        device=device,
        plots=True,
        project=str(OUTPUT),
        name="validation",
        exist_ok=True
    )

    # ======================================
    # 3. CALCULAR METRICAS
    # ======================================

    precision = float(validation.box.mp)
    recall = float(validation.box.mr)

    f1 = (
        2 * precision * recall
        / max(1e-12, precision + recall)
    )

    metrics = {
        "val_precision": precision,
        "val_recall": recall,
        "val_f1": f1,
        "val_mAP50": float(validation.box.map50),
        "val_mAP50_95": float(validation.box.map)
    }

    # Latencias reportadas por Ultralytics
    for key, value in validation.speed.items():

        if value is not None:

            metrics[f"val_{key}_ms"] = float(value)

    # ======================================
    # 4. REGISTRAR METRICAS EN MLFLOW
    # ======================================

    for key, value in metrics.items():

        client.log_metric(
            RUN_ID,
            key,
            value
        )

        print(f"{key}: {value:.6f}")

    client.set_tag(
        RUN_ID,
        "evaluation_split",
        "validation"
    )

    client.set_tag(
        RUN_ID,
        "checkpoint_verified",
        "true"
    )

    client.set_tag(
        RUN_ID,
        "validation_device",
        str(device)
    )

    # ======================================
    # 5. GUARDAR RESULTADOS JSON
    # ======================================

    metrics_path = OUTPUT / "e05_metrics.json"

    metrics_path.write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8"
    )

    client.log_artifact(
        RUN_ID,
        str(metrics_path),
        artifact_path="checkpoint_validation"
    )

    # ======================================
    # 6. REGISTRAR GRAFICAS
    # ======================================

    validation_dir = Path(validation.save_dir)

    for path in validation_dir.glob("*.png"):

        client.log_artifact(
            RUN_ID,
            str(path),
            artifact_path="checkpoint_validation"
        )

        print("Grafica registrada:", path.name)

    # ======================================
    # 7. BENCHMARK REST
    # ======================================

    benchmark_path = (
        ROOT
        / "figures"
        / "api_benchmark"
        / "summary.json"
    )

    if benchmark_path.exists():

        benchmark = json.loads(
            benchmark_path.read_text(
                encoding="utf-8"
            )
        )

        for key in (
            "requests",
            "p50_ms",
            "p95_ms",
            "mean_ms"
        ):

            if key in benchmark:

                client.log_metric(
                    RUN_ID,
                    f"api_{key}",
                    float(benchmark[key])
                )

        client.log_artifact(
            RUN_ID,
            str(benchmark_path),
            artifact_path="api_benchmark"
        )

        print("Benchmark REST registrado")

    else:

        print("Benchmark REST no encontrado")

    # ======================================
    # 8. VERIFICACION FINAL
    # ======================================

    updated_run = client.get_run(RUN_ID)

    print("\nMETRICAS REGISTRADAS EN MLFLOW")

    print(
        json.dumps(
            updated_run.data.metrics,
            indent=2
        )
    )

    print("\nRegistro actualizado correctamente")


if __name__ == "__main__":
    main()
