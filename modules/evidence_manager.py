
import csv

from datetime import datetime
from uuid import uuid4

import cv2

from config.settings import EVIDENCE_DIR, EVENT_LOG


def save_event(d, frame):

    stamp = datetime.now().astimezone()

    name = (
        f"celular_{d['track_id']}_"
        f"{stamp:%Y%m%d_%H%M%S}_"
        f"{uuid4().hex[:8]}.jpg"
    )

    path = EVIDENCE_DIR / name

    EVIDENCE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    EVENT_LOG.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Copiar imagen con bounding boxes
    evidence = frame.copy()

    height, width = evidence.shape[:2]

    # Informacion del evento
    line1 = (
        f"Fecha: {stamp:%d/%m/%Y} | "
        f"Hora: {stamp:%H:%M:%S}"
    )

    line2 = (
        f"ID: {d['track_id']} | "
        f"Visible: {d['visible_seconds']:.2f}s | "
        f"Conf: {d['confidence']:.2f}"
    )

    # Fondo negro para los metadatos
    overlay = evidence.copy()

    cv2.rectangle(
        overlay,
        (0, height - 60),
        (width, height),
        (0, 0, 0),
        -1
    )

    evidence = cv2.addWeighted(
        overlay,
        0.85,
        evidence,
        0.15,
        0
    )

    # Fecha y hora
    cv2.putText(
        evidence,
        line1,
        (10, height - 37),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    # Informacion de deteccion
    cv2.putText(
        evidence,
        line2,
        (10, height - 13),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255),
        1,
        cv2.LINE_AA
    )

    # Guardar evidencia JPG
    if not cv2.imwrite(str(path), evidence):

        raise IOError(
            f"No se pudo guardar {path}"
        )

    # Mantener estructura original del CSV
    new = (
        not EVENT_LOG.exists()
        or EVENT_LOG.stat().st_size == 0
    )

    with EVENT_LOG.open(
        "a",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        if new:

            writer.writerow([
                "fecha",
                "hora",
                "track_id",
                "tiempo_visible",
                "evidencia"
            ])

        writer.writerow([
            stamp.strftime("%Y-%m-%d"),
            stamp.strftime("%H:%M:%S"),
            d["track_id"],
            round(d["visible_seconds"], 2),
            name
        ])

    return path
