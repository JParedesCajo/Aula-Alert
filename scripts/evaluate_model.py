
from pathlib import Path
import argparse
import csv
import yaml
from datetime import datetime
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(
        description="Evaluación del modelo Aula-Alert."
    )

    parser.add_argument(
        "--model",
        type=str,
        default=str(
            ROOT / "runs" / "aula_alert" /
            "phone_detector" / "weights" / "best.pt"
        )
    )

    parser.add_argument(
        "--data",
        type=str,
        default=str(ROOT / "dataset" / "data.yaml")
    )

    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--device", type=str, default=None)

    args = parser.parse_args()

    model_path = Path(args.model).resolve()
    data_path = Path(args.data).resolve()

    if not model_path.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo: {model_path}"
        )

    if not data_path.exists():
        raise FileNotFoundError(
            f"No se encontró el dataset: {data_path}"
        )

    with open(data_path, "r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    if not isinstance(data, dict) or "test" not in data:
        raise ValueError(
            "El YAML no contiene una partición test válida."
        )

    names = data["names"]

    if isinstance(names, list):
        class_names = names
    else:
        class_names = [
            names[key] for key in sorted(names, key=lambda x: int(x))
        ]

    print("=" * 60)
    print("EVALUACIÓN DEL MODELO AULA-ALERT")
    print("=" * 60)

    print(f"Modelo: {model_path}")
    print(f"Dataset: {data_path}")
    print("Partición: TEST")
    print("GPU:", args.device if args.device else "Automática")

    model = YOLO(str(model_path))

    options = {
        "data": str(data_path),
        "split": "test",
        "imgsz": args.imgsz,
        "batch": args.batch,
        "project": str(ROOT / "runs" / "aula_alert"),
        "name": "evaluation_test",
        "exist_ok": True,
        "plots": True,
        "verbose": True
    }

    if args.device:
        options["device"] = args.device

    print("\nEjecutando evaluación...\n")

    metrics = model.val(**options)

    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0
    )

    print("\n" + "=" * 60)
    print("RESULTADOS GENERALES")
    print("=" * 60)

    print(f"Precision:    {precision:.4f}")
    print(f"Recall:       {recall:.4f}")
    print(f"F1-score:     {f1:.4f}")
    print(f"mAP@50:       {float(metrics.box.map50):.4f}")
    print(f"mAP@50-95:    {float(metrics.box.map):.4f}")

    print("\nRESULTADOS POR CLASE")

    rows = []

    for index, class_name in enumerate(class_names):
        if index >= len(metrics.box.p) or index >= len(metrics.box.r):
            continue

        p = float(metrics.box.p[index])
        r = float(metrics.box.r[index])
        class_f1 = (
            2 * p * r / (p + r) if p + r > 0 else 0
        )

        map50 = float(metrics.box.ap50[index])
        map5095 = float(metrics.box.ap[index].mean())

        print(f"\nClase: {class_name}")
        print(f"  Precision: {p:.4f}")
        print(f"  Recall:    {r:.4f}")
        print(f"  F1-score:  {class_f1:.4f}")
        print(f"  mAP@50:    {map50:.4f}")
        print(f"  mAP@50-95: {map5095:.4f}")

        rows.append({
            "class": class_name,
            "precision": p,
            "recall": r,
            "f1_score": class_f1,
            "mAP50": map50,
            "mAP50_95": map5095
        })

    output_dir = ROOT / "runs" / "aula_alert" / "evaluation_test"
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "class_metrics.csv"

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "class", "precision", "recall",
                "f1_score", "mAP50", "mAP50_95"
            ]
        )
        writer.writeheader()
        writer.writerows(rows)

    summary_path = output_dir / "evaluation_summary.csv"

    with open(summary_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["metric", "value"])
        writer.writerow(["precision", precision])
        writer.writerow(["recall", recall])
        writer.writerow(["f1_score", f1])
        writer.writerow(["mAP50", float(metrics.box.map50)])
        writer.writerow(["mAP50_95", float(metrics.box.map)])
        writer.writerow(["model", str(model_path)])
        writer.writerow(["date", datetime.now().isoformat(timespec="seconds")])

    print("\n" + "=" * 60)
    print("EVALUACIÓN FINALIZADA")
    print("=" * 60)
    print(f"Métricas por clase: {csv_path}")
    print(f"Resumen general: {summary_path}")
    print(f"Gráficas: {output_dir}")


if __name__ == "__main__":
    main()
