import os, time, hashlib, threading
from pathlib import Path
from contextlib import asynccontextmanager
import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from ultralytics import YOLO
import torch

PATH = Path(os.getenv('MODEL_PATH', '/models/e05_backup.pt'))
lock = threading.Lock()
@asynccontextmanager
async def lifespan(app):
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    app.state.model = YOLO(str(PATH))
    app.state.sha = hashlib.sha256(PATH.read_bytes()).hexdigest()
    app.state.model.predict(np.zeros((640,640,3),dtype=np.uint8),device='cpu',verbose=False)
    yield
app = FastAPI(title='Aula-Alert API',version='1.0',lifespan=lifespan)
@app.get('/health')
def health():
    return {'status':'ok','model':'E05','device':'cpu','sha256':app.state.sha}
@app.get('/model/info')
def info():
    return {'model':'E05','sha256':app.state.sha,'classes':app.state.model.names,'imgsz':640,'confidence':0.4}
@app.post('/predict')
def predict(file: UploadFile = File(...)):
    data = file.file.read(5*1024*1024+1)
    if len(data)>5*1024*1024: raise HTTPException(413,'Imagen demasiado grande')
    start=time.perf_counter()
    im=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
    if im is None: raise HTTPException(400,'Imagen invalida')
    h,w=im.shape[:2]
    with lock:
        r=app.state.model.predict(im,classes=[0],conf=.4,imgsz=640,device='cpu',verbose=False)[0]
    detections=[]
    for b in r.boxes:
        x,y,X,Y=map(float,b.xyxy[0].tolist())
        if 0 < (X-x)*(Y-y)/(w*h) <= .2:
            detections.append({'class':'cell-phone','confidence':float(b.conf.item()),'bbox':[x,y,X,Y]})
    return {'model':'E05','sha256':app.state.sha,'detections':detections,'inference_ms':round((time.perf_counter()-start)*1000,3)}
