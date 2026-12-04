
from pathlib import Path

# Directorio raíz del proyecto
ROOT_DIR = Path(__file__).resolve().parent.parent

# Modelo YOLO26n entrenado
MODEL_PATH = ROOT_DIR / "e05_backup.pt"

# Cámara
CAMERA_SOURCE = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Detector
CONFIDENCE_THRESHOLD = 0.40
IMAGE_SIZE = 640
DEVICE = 0

# Seguimiento
TRACKER_CONFIG = ROOT_DIR / "config" / "bytetrack.yaml"
TRACKER_LOST_SECONDS = 0.5

# Analizador temporal
PHONE_VISIBLE_SECONDS = 8.0

# Alertas
ALERT_MESSAGE = "Alerta, celular detectado"
ALERT_ONCE_PER_TRACK = True

# Directorios
EVIDENCE_DIR = ROOT_DIR / "evidence"
LOGS_DIR = ROOT_DIR / "logs"

# Archivos
EVENT_LOG = LOGS_DIR / "events.csv"

# Crear directorios automáticamente
EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# Set to 1.0 to disable the area filter for close-up tests.
MAX_BOX_AREA_RATIO = 0.20
