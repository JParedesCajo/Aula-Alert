from pathlib import Path
import hashlib,json
import mlflow
from mlflow import MlflowClient
root=Path(__file__).resolve().parents[1]
weights=root/'e05_backup.pt'
mlflow.set_tracking_uri('http://localhost:5050'); mlflow.set_experiment('Aula-Alert')
with mlflow.start_run(run_name='E05-recuperado') as run:
    mlflow.log_params({'architecture':'YOLO26n','dataset':'V3','imgsz':640,'seed':42,'checkpoint_sha256':hashlib.sha256(weights.read_bytes()).hexdigest(),'status':'training_interrupted_checkpoint_recovered'})
    mlflow.log_artifact(str(weights),'weights')
    for path in [root/'runs/aula_alert/phone_detector_e05/results.csv',root/'runs/aula_alert/phone_detector_e05/args.yaml',root/'figures/baseline_hog_svm_v2/metrics_valid.json',root/'figures/signal_analysis/signal_metrics.csv']:
        if path.is_file(): mlflow.log_artifact(str(path),'experiment_evidence')
    client=MlflowClient();name='aula-alert-phone-detector'
    try: client.get_registered_model(name)
    except mlflow.exceptions.MlflowException as exc:
        if exc.error_code!='RESOURCE_DOES_NOT_EXIST': raise
        client.create_registered_model(name)
    v=client.create_model_version(name=name,source=f'runs:/{run.info.run_id}/weights/e05_backup.pt',run_id=run.info.run_id,description='Checkpoint PyTorch Ultralytics; cargar con YOLO, no con pyfunc')
    print('Version registrada:',v.version,'Run:',run.info.run_id)
