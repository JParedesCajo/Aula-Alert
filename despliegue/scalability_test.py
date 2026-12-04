
"""
Aula-Alert | Pruebas de escalabilidad
Kafka + Spark + FastAPI + YOLO E05
"""

import sys
import re
import json
import time
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ==========================================
# 1. CONFIGURACION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

VIDEO = ROOT / "demo.mp4"

PRODUCER = ROOT / "despliegue" / "producer.py"

PARQUET = ROOT / "stream_output" / "predictions"

OUTPUT = ROOT / "figures" / "scalability"

OUTPUT.mkdir(parents=True, exist_ok=True)

FPS_VALUES = [2, 5, 10, 15]

LIMIT = 100

TIMEOUT = 180

EXPECTED_HASH = (
    "34563f56bf7e10118cecd521edb463a56675"
    "efaeed0635a6ba520b166f563708"
)


# ==========================================
# 2. LEER RESULTADOS PARQUET
# ==========================================

def read_predictions():

    frames = []

    for path in sorted(PARQUET.rglob("*.parquet")):

        try:

            df = pd.read_parquet(path)

            batch = next(
                (
                    part for part in path.parts
                    if part.startswith("batch_")
                ),
                "unknown"
            )

            df["source_batch"] = batch

            frames.append(df)

        except Exception as exc:

            # Puede existir un archivo en escritura.
            print(
                f"Lectura pendiente: {path.name}: {exc}",
                flush=True
            )

    if not frames:

        return pd.DataFrame()

    return pd.concat(
        frames,
        ignore_index=True
    )


# ==========================================
# 3. VALIDAR RESPUESTA DE INFERENCIA
# ==========================================

def valid_prediction(value):

    try:

        obj = (
            json.loads(value)
            if isinstance(value, str)
            else value
        )

        return (
            isinstance(obj, dict)
            and obj.get("model") == "E05"
            and obj.get("sha256") == EXPECTED_HASH
            and isinstance(
                obj.get("detections"),
                list
            )
            and "error" not in obj
        )

    except Exception:

        return False


# ==========================================
# 4. CAPTURAR RECURSOS DOCKER
# ==========================================

def save_resources(experiment, stage):

    try:

        result = subprocess.run(
            [
                "docker",
                "stats",
                "--no-stream",
                "--format",
                "{{json .}}"
            ],
            capture_output=True,
            text=True,
            timeout=20
        )

        rows = []

        for line in result.stdout.splitlines():

            if not line.strip():
                continue

            obj = json.loads(line)

            if obj.get("Name", "").startswith(
                "aula-alert-"
            ):

                rows.append(obj)

        if rows:

            pd.DataFrame(rows).to_csv(
                OUTPUT / (
                    f"{experiment}_resources_"
                    f"{stage}.csv"
                ),
                index=False
            )

    except Exception as exc:

        print("Error midiendo recursos:", exc)


# ==========================================
# 5. EJECUTAR EXPERIMENTO
# ==========================================

def run_experiment(number, fps):

    experiment = f"S{number:02d}"

    print("\n" + "=" * 55)
    print(f"{experiment} | ENTRADA: {fps} FPS")
    print("=" * 55)

    before = read_predictions()

    known_ids = (
        set(before["frame_id"].astype(str))
        if not before.empty
        else set()
    )

    save_resources(experiment, "before")

    command = [
        sys.executable,
        "-u",
        str(PRODUCER),
        "--video",
        str(VIDEO),
        "--fps",
        str(fps),
        "--limit",
        str(LIMIT)
    ]

    start = time.time()

    process = subprocess.Popen(
        command,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )

    producer_logs = []

    for line in process.stdout:

        print(line.rstrip(), flush=True)

        producer_logs.append(line)

    process.wait()

    producer_end = time.time()

    logs = "".join(producer_logs)

    (OUTPUT / f"{experiment}_producer.log").write_text(
        logs,
        encoding="utf-8"
    )

    if process.returncode != 0:

        raise RuntimeError(
            f"Fallo el productor en {experiment}"
        )

    match = re.search(
        r"Total:\s*(\d+)",
        logs
    )

    if match is None:

        raise RuntimeError(
            "No se encontro el total de fotogramas"
        )

    sent = int(match.group(1))

    if sent <= 0:

        raise RuntimeError(
            "No se enviaron fotogramas"
        )

    print("Enviados:", sent)

    # ======================================
    # 6. ESPERAR PERSISTENCIA
    # ======================================

    deadline = time.monotonic() + TIMEOUT

    data = pd.DataFrame()

    while time.monotonic() < deadline:

        current = read_predictions()

        if not current.empty:

            data = current[
                ~current["frame_id"].astype(str).isin(
                    known_ids
                )
            ].copy()

        unique = (
            data["frame_id"].nunique()
            if not data.empty
            else 0
        )

        print(
            f"Persistidos: {unique}/{sent}",
            flush=True
        )

        if unique >= sent:

            break

        time.sleep(2)

    finish = time.time()

    if data.empty:

        raise RuntimeError(
            f"No hay resultados para {experiment}"
        )

    # Comprobar que los datos corresponden
    # a una sola ejecucion del productor.
    prefixes = (
        data["frame_id"]
        .astype(str)
        .str.rsplit(":", n=1)
        .str[0]
        .unique()
    )

    if len(prefixes) != 1:

        raise RuntimeError(
            "Se mezclaron diferentes ejecuciones. "
            "No utilices otros productores en paralelo."
        )

    duplicate_count = int(
        data["frame_id"].duplicated().sum()
    )

    data = data.drop_duplicates(
        subset="frame_id"
    ).copy()

    # ======================================
    # 7. CALCULAR METRICAS
    # ======================================

    data["captured_at"] = pd.to_datetime(
        data["captured_at"],
        utc=True
    )

    data["processed_at"] = pd.to_numeric(
        data["processed_at"],
        errors="coerce"
    )

    data["processed_datetime"] = pd.to_datetime(
        data["processed_at"],
        unit="s",
        utc=True,
        errors="coerce"
    )

    data["pipeline_latency_ms"] = (
        data["processed_datetime"]
        - data["captured_at"]
    ).dt.total_seconds() * 1000

    data["valid_prediction"] = (
        data["predictions"].apply(
            valid_prediction
        )
    )

    data["experiment"] = experiment

    data["input_fps"] = fps

    received = len(data)

    valid = int(
        data["valid_prediction"].sum()
    )

    service = pd.to_numeric(
        data.loc[
            data["valid_prediction"],
            "latency_ms"
        ],
        errors="coerce"
    ).dropna()

    delays = data.loc[
        data["valid_prediction"]
        & (data["pipeline_latency_ms"] >= 0),
        "pipeline_latency_ms"
    ].dropna()

    producer_duration = producer_end - start

    total_duration = finish - start

    result = {
        "experiment": experiment,

        "configured_fps": fps,

        "frames_sent": sent,

        "frames_persisted": received,

        "valid_predictions": valid,

        "duplicates": duplicate_count,

        "missing_frames": max(
            0,
            sent - received
        ),

        "invalid_predictions": received - valid,

        "delivery_pct": (
            100 * received / sent
        ),

        "producer_duration_s": (
            producer_duration
        ),

        "total_duration_s": total_duration,

        "actual_input_fps": (
            sent / max(
                producer_duration, 1e-9
            )
        ),

        "observed_throughput_fps": (
            received / max(
                total_duration, 1e-9
            )
        ),

        "service_mean_ms": (
            float(service.mean())
            if len(service)
            else None
        ),

        "service_p95_ms": (
            float(np.percentile(service, 95))
            if len(service)
            else None
        ),

        "pipeline_mean_ms": (
            float(delays.mean())
            if len(delays)
            else None
        ),

        "pipeline_p50_ms": (
            float(np.percentile(delays, 50))
            if len(delays)
            else None
        ),

        "pipeline_p95_ms": (
            float(np.percentile(delays, 95))
            if len(delays)
            else None
        ),

        "drain_observed_s": max(
            0,
            finish - producer_end
        ),

        "frames_with_detections": int(
            (
                (data["count"] > 0)
                & data["valid_prediction"]
            ).sum()
        ),

        "complete": received == sent
    }

    data.to_csv(
        OUTPUT / f"{experiment}_frames.csv",
        index=False
    )

    (OUTPUT / f"{experiment}_summary.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8"
    )

    save_resources(experiment, "after")

    print("\nRESULTADO")

    print(
        json.dumps(result, indent=2)
    )

    # No iniciar otra prueba si quedaron
    # fotogramas pendientes.
    if received != sent:

        raise RuntimeError(
            f"Experimento incompleto: {experiment}. "
            "Revisar Spark antes de continuar."
        )

    return result


# ==========================================
# 8. GENERAR GRAFICAS
# ==========================================

def generate_plots(df):

    x = df["configured_fps"]

    # Throughput
    plt.figure(figsize=(10, 6))

    plt.plot(
        x,
        df["actual_input_fps"],
        marker="o",
        label="Entrada efectiva"
    )

    plt.plot(
        x,
        df["observed_throughput_fps"],
        marker="s",
        label="Throughput observado"
    )

    plt.xlabel("FPS configurados")

    plt.ylabel("Fotogramas por segundo")

    plt.title(
        "Aula-Alert | Curva de escalabilidad"
    )

    plt.xticks(x)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "throughput.png",
        dpi=150
    )

    plt.close()

    # Latencia de procesamiento
    plt.figure(figsize=(10, 6))

    plt.plot(
        x,
        df["pipeline_mean_ms"],
        marker="o",
        label="Promedio"
    )

    plt.plot(
        x,
        df["pipeline_p95_ms"],
        marker="s",
        label="p95"
    )

    plt.xlabel("FPS configurados")
    plt.ylabel("Latencia (ms)")

    plt.title(
        "Aula-Alert | Latencia del pipeline"
    )

    plt.xticks(x)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "pipeline_latency.png",
        dpi=150
    )

    plt.close()

    # Latencia de FastAPI
    plt.figure(figsize=(10, 6))

    plt.plot(
        x,
        df["service_mean_ms"],
        marker="o",
        label="Promedio"
    )

    plt.plot(
        x,
        df["service_p95_ms"],
        marker="s",
        label="p95"
    )

    plt.xlabel("FPS configurados")
    plt.ylabel("Latencia de inferencia (ms)")

    plt.title(
        "Aula-Alert | Rendimiento FastAPI"
    )

    plt.xticks(x)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "service_latency.png",
        dpi=150
    )

    plt.close()

    # Entrega de mensajes
    plt.figure(figsize=(10, 6))

    plt.bar(
        x.astype(str),
        df["delivery_pct"]
    )

    plt.ylim(0, 105)

    plt.xlabel("FPS configurados")

    plt.ylabel("Fotogramas persistidos (%)")

    plt.title(
        "Aula-Alert | Integridad de entrega"
    )

    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        OUTPUT / "delivery_rate.png",
        dpi=150
    )

    plt.close()


# ==========================================
# 9. PROGRAMA PRINCIPAL
# ==========================================

def main():

    if not VIDEO.exists():

        raise FileNotFoundError(VIDEO)

    if not PRODUCER.exists():

        raise FileNotFoundError(PRODUCER)

    results = []

    for number, fps in enumerate(
        FPS_VALUES, 1
    ):

        result = run_experiment(
            number,
            fps
        )

        results.append(result)

        df = pd.DataFrame(results)

        df.to_csv(
            OUTPUT / "scalability_summary.csv",
            index=False
        )

        generate_plots(df)

        time.sleep(3)

    print("\n" + "=" * 55)

    print("ESCALABILIDAD FINALIZADA")

    print("=" * 55)

    print(
        pd.DataFrame(results).to_string(
            index=False
        )
    )

    print("\nResultados:", OUTPUT)


if __name__ == "__main__":
    main()
