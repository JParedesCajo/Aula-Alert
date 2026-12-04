
# Aula-Alert

Sistema de percepción computacional para la detección
de dispositivos móviles en entornos académicos.

## 1. Descripción

Aula-Alert es un sistema de visión computacional diseñado
para detectar la presencia prolongada de dispositivos móviles
en entornos académicos mediante cámaras de video.

El sistema utiliza YOLO26n y ByteTrack para detectar y
realizar el seguimiento individual de cada celular.

Cuando un dispositivo permanece visible durante ocho
segundos, considerando una breve tolerancia ante pérdidas
de detección, se activa una alerta sonora y se almacena
una evidencia fotográfica con fecha y hora.

## 2. Objetivos

- Detectar celulares en tiempo real.
- Realizar seguimiento individual de los dispositivos.
- Contabilizar el tiempo de visibilidad.
- Activar alertas después de ocho segundos.
- Almacenar evidencias fotográficas.
- Registrar los eventos para su posterior revisión.
- Integrar un pipeline de procesamiento de datos.
- Versionar el modelo mediante MLflow.

## 3. Características principales

- Detección mediante YOLO26n E05.
- Transfer Learning.
- Seguimiento multiobjeto mediante ByteTrack.
- Aceleración GPU mediante CUDA.
- Interfaz gráfica de monitoreo.
- Alertas habladas mediante pyttsx3.
- Registro de eventos en CSV.
- Servicio REST mediante FastAPI.
- Contenerización mediante Docker.
- Streaming mediante Apache Kafka y Apache Spark.
- Persistencia mediante Apache Parquet.
- Gestión experimental mediante MLflow.

## 4. Arquitectura

### Aplicación de monitoreo

Cámara → OpenCV → YOLO E05 → ByteTrack →
Analizador temporal → Dashboard → Alertas y evidencias.

### Pipeline experimental de streaming

Productor Python → Kafka → Spark Structured Streaming →
FastAPI → YOLO E05 → Parquet.

### MLOps

MLflow Tracking y Model Registry permiten registrar
experimentos, métricas, parámetros, artefactos y versiones.

La aplicación de monitoreo funciona independientemente
del pipeline contenerizado de inferencia.

## 5. Tecnologías

| Tecnología | Versión |
|---|---|
| Python | 3.11 |
| PyTorch | 2.15.0+cu132 |
| TorchVision | 0.29.2+cu132 |
| Ultralytics | 8.4.226 |
| OpenCV | 4.12.0.88 |
| Apache Kafka | 3.9.1 |
| Apache Spark | 3.5.5 |
| MLflow | 2.22.0 |
| Docker | 29.7.2 |

## 6. Hardware de experimentación

- GPU: NVIDIA GeForce RTX 2060, 6 GB VRAM.
- Procesamiento local en Windows.
- Cámara: DroidCam o cámara compatible con OpenCV.
- Infraestructura Docker Desktop.

## 7. Dataset

Se construyó un dataset híbrido de imágenes de celulares
y escenarios académicos, incorporando ejemplos negativos
para reducir falsas detecciones.

| Partición | Imágenes |
|---|---:|
| Entrenamiento | 836 |
| Validación | 115 |
| Prueba | 140 |
| Total | 1091 |

Las anotaciones utilizan el formato YOLO.

Los datasets no se incluyen directamente en el repositorio.
Se deben obtener de sus fuentes originales y reconstruir
las particiones correspondientes.

## 8. Resultados experimentales

### Validación

| Modelo | Precision | Recall | F1 | mAP50 |
|---|---:|---:|---:|---:|
| HOG + SVM | 0.58% | 1.70% | 0.86% | 0.154% |
| YOLO E03 | 73.08% | 68.09% | 70.49% | 74.78% |
| YOLO E05 | 82.45% | 66.38% | 73.55% | 76.76% |

### Prueba

| Modelo | Precision | Recall | F1 | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|
| YOLO E03 | 68.72% | 66.97% | 67.84% | 67.28% | 38.18% |
| YOLO E05 | 79.23% | 70.48% | 74.60% | 73.53% | 41.15% |

E05 fue seleccionado mediante los resultados de validación.

El baseline clásico utiliza un evaluador propio, por lo
que la comparación presenta diferencias metodológicas
respecto al evaluador de Ultralytics.

### Benchmark REST

Se realizaron 100 solicitudes HTTP al servicio contenerizado.

| Métrica | Resultado |
|---|---:|
| Solicitudes | 100 |
| Latencia promedio | 144.10 ms |
| Latencia p50 | 119.78 ms |
| Latencia p95 | 139.45 ms |

### Escalabilidad

| FPS nominales | Frames procesados | Throughput | p95 pipeline |
|---:|---:|---:|---:|
| 2 | 42 | 1.70 FPS | 2.78 s |
| 5 | 100 | 3.73 FPS | 2.68 s |
| 10 | 100 | 4.70 FPS | 7.57 s |
| 15 | 100 | 5.06 FPS | 8.90 s |

Durante los cuatro experimentos se procesaron 342
fotogramas sin pérdidas, duplicados ni respuestas
de inferencia inválidas.

## 9. Instalación

Requisitos:

- Python 3.11.
- Git.
- Docker Desktop.
- Cámara compatible con OpenCV.
- Controladores NVIDIA compatibles, si se utiliza CUDA.

Crear un entorno virtual:

    python -m venv .venv

Activarlo en Windows:

    .\.venv\Scripts\Activate.ps1

Instalar PyTorch y TorchVision desde una fuente oficial
compatible con las versiones CUDA indicadas en
requirements-gpu.txt.

Instalar las dependencias restantes:

    python -m pip install -r requirements.txt

Verificar CUDA:

    python -c "import torch; print(torch.cuda.is_available())"

## 10. Ejecutar la aplicación

Verificar que el modelo e05_backup.pt se encuentre en
la raíz del proyecto.

Configurar la cámara y los parámetros de detección
en config/settings.py.

Ejecutar:

    python main.py

Para cerrar la aplicación, presionar Q o ESC.

Las evidencias se almacenan en evidence/ y los eventos
en logs/events.csv.

## 11. Despliegue mediante Docker

Construir e iniciar la infraestructura:

    docker compose -f compose.aula.yml up -d --build

Verificar los servicios:

    docker compose -f compose.aula.yml ps

Consultar los registros:

    docker compose -f compose.aula.yml logs -f spark

Servicios:

- FastAPI: http://localhost:8010/docs
- MLflow: http://localhost:5050
- Kafka externo: 127.0.0.1:29092

Endpoints:

- GET /health
- GET /model/info
- POST /predict

## 12. Procesamiento streaming

Crear el tópico aula.frames si no existe:

    docker compose -f compose.aula.yml exec kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server kafka:9092 --create --if-not-exists --topic aula.frames --partitions 2 --replication-factor 1

Colocar un video de prueba llamado demo.mp4 en la raíz.

Ejecutar:

    python despliegue/producer.py --video demo.mp4 --fps 2 --limit 100

Inspeccionar los resultados:

    python despliegue/inspect_parquet.py

Ejecutar las pruebas de escalabilidad:

    python despliegue/scalability_test.py

## 13. Evaluación y experimentación

Análisis de señales:

    python experiments/signal_analysis.py

Baseline clásico:

    python experiments/baseline_hog_svm.py

Evaluación final:

    python experiments/final_evaluation.py

Estos experimentos requieren el dataset V3 y los
checkpoints correspondientes.

La evaluación final también requiere MLflow activo y
la configuración del identificador de ejecución E05.

Semilla experimental: 42.

## 14. Versionamiento del modelo

Modelo registrado: aula-alert-phone-detector.

Versión experimental: V1.

Checkpoint: e05_backup.pt.

SHA-256:

    34563f56bf7e10118cecd521edb463a56675efaeed0635a6ba520b166f563708

El identificador SHA-256 permite comprobar la
correspondencia entre el modelo registrado y el desplegado.

## 15. Estructura del repositorio

    Aula-Alert/
    ├── config/
    ├── modules/
    ├── experiments/
    ├── despliegue/
    ├── figures/
    ├── main.py
    ├── e05_backup.pt
    ├── compose.aula.yml
    ├── requirements.txt
    ├── requirements-gpu.txt
    └── README.md

## 16. Limitaciones

- Sensibilidad a las condiciones de iluminación.
- Dificultades ante oclusiones y objetos pequeños.
- Posibles falsos positivos con objetos rectangulares.
- Bajo rendimiento del baseline HOG + SVM.
- Saturación del pipeline bajo cargas elevadas.
- Comparación espectral controlada de la Ruta B pendiente.
- Necesidad de pruebas más extensas en salones reales.
- El conjunto TEST fue consultado en experimentos previos.

## 17. Ética y privacidad

Aula-Alert es un prototipo académico.

La detección de un celular no demuestra necesariamente
su uso indebido ni debe generar sanciones automáticas.

Las capturas deben utilizarse únicamente con autorización,
mantenerse protegidas y ser revisadas por una persona.

## 18. Información académica

Universidad Privada Antenor Orrego (UPAO).

Escuela Profesional de Ingeniería de Sistemas e
Inteligencia Artificial.

Asignatura: Percepción Computacional.

Proyecto académico: Aula-Alert.

Alumnos:

    - Ruiz Ulloa Josue
    - Paredes Cajo Jeffry

Semestre: 2026-20.
