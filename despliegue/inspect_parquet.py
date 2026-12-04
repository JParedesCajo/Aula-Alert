
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "stream_output" / "predictions"

OUTPUT = ROOT / "figures" / "streaming"

OUTPUT.mkdir(parents=True, exist_ok=True)

files = sorted(SOURCE.rglob("*.parquet"))

if not files:
    raise RuntimeError("No se encontraron archivos Parquet")

print("Archivos Parquet:", len(files))

frames = []

for path in files:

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

    print(
        f"{batch}: {len(df)} registros"
    )

data = pd.concat(
    frames,
    ignore_index=True
)

print("\n" + "=" * 50)
print("RESULTADOS DEL PIPELINE")
print("=" * 50)

print("Total de registros:", len(data))

print("\nColumnas disponibles:")
print(data.columns.tolist())

print("\nPrimeros registros:")
print(data.head(10).to_string(index=False))

print("\nTipos de datos:")
print(data.dtypes)

print("\nRegistros por batch:")
print(data.groupby("source_batch").size())

print("\nValores nulos:")
print(data.isna().sum())

# Exportar resultados para el informe
data.to_csv(
    OUTPUT / "stream_predictions.csv",
    index=False,
    encoding="utf-8"
)

data.groupby("source_batch").size().rename(
    "records"
).to_csv(
    OUTPUT / "batch_summary.csv"
)

print("\nResultados exportados en:", OUTPUT)
