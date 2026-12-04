import argparse,time,uuid
from datetime import datetime,timezone
import cv2
from kafka import KafkaProducer
p=argparse.ArgumentParser(); p.add_argument('--video',required=True); p.add_argument('--fps',type=float,default=2); p.add_argument('--limit',type=int,default=100); a=p.parse_args()
if a.fps<=0 or a.limit<=0: p.error('fps y limit deben ser positivos')
cap=cv2.VideoCapture(a.video)
if not cap.isOpened(): raise RuntimeError('No se pudo abrir video')
producer = KafkaProducer(
    bootstrap_servers=["127.0.0.1:29092"],
    acks="all",
    api_version=(3, 9, 0),
    request_timeout_ms=30000,
    max_block_ms=60000
)
session=uuid.uuid4().hex; n=0
source_fps=cap.get(cv2.CAP_PROP_FPS) or 30
step=max(1,round(source_fps/a.fps))
try:
    while n<a.limit:
        ret,frame=cap.read()
        if not ret: break
        h,w=frame.shape[:2]; ratio=min(1,640/max(h,w)); frame=cv2.resize(frame,(max(1,round(w*ratio)),max(1,round(h*ratio))))
        ok,buf=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,85])
        if not ok: continue
        producer.send('aula.frames',key=f'{session}:{n}'.encode(),value=buf.tobytes()).get(timeout=15)
        n+=1
        print('Frame enviado:',n,flush=True)
        for _ in range(step-1):
            if not cap.grab(): break
        time.sleep(1/a.fps)
finally:
    cap.release(); producer.close()
print('Total:',n)
