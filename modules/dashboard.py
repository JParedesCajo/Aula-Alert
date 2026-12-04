from datetime import datetime
import cv2
import numpy as np

BG=(24,19,15); PANEL=(40,32,25); WHITE=(245,240,232); MUTED=(168,155,140); GREEN=(158,218,75); RED=(90,105,250); AMBER=(65,190,250)
FONT=cv2.FONT_HERSHEY_SIMPLEX

def text(img, value, x,y, scale=.55, color=WHITE, thickness=1):
    cv2.putText(img,str(value),(x,y),FONT,scale,color,thickness,cv2.LINE_AA)

def render(view, states, count, fps, duration=8):
    canvas=np.full((720,1200,3),BG,np.uint8)
    text(canvas,'AULA / ALERT',24,43,1.05,WHITE,2)
    text(canvas,'PERCEPCION COMPUTACIONAL  /  MONITOREO EN VIVO',25,68,.48,MUTED)
    cv2.circle(canvas,(960,35),5,GREEN,-1,cv2.LINE_AA)
    text(canvas,'CAMARA ACTIVA',975,40,.5,GREEN)
    text(canvas,datetime.now().strftime('%d/%m/%Y  %H:%M:%S'),958,65,.47,MUTED)
    # Video retains aspect ratio; evidence remains separate.
    cv2.rectangle(canvas,(24,100),(824,646),PANEL,-1)
    h,w=view.shape[:2]; scale=min(800/w,546/h)
    rw,rh=max(1,int(w*scale)),max(1,int(h*scale)); x=24+(800-rw)//2; y=100+(546-rh)//2
    canvas[y:y+rh,x:x+rw]=cv2.resize(view,(rw,rh),interpolation=cv2.INTER_LINEAR)
    cv2.rectangle(canvas,(24,100),(824,646),(75,65,54),1)
    text(canvas,'01 / CAMARA PRINCIPAL',25,673,.47,MUTED)
    text(canvas,'Q / ESC  Salir',675,673,.47,MUTED)
    for x,label,value in [(848,'CELULARES',len(states)),(1018,'ALERTAS SESION',count)]:
        cv2.rectangle(canvas,(x,100),(x+158,198),PANEL,-1)
        text(canvas,label,x+12,125,.45,MUTED)
        text(canvas,value,x+12,177,1.3,WHITE,2)
    cv2.rectangle(canvas,(848,211),(1176,275),PANEL,-1)
    text(canvas,'FPS PROCESO',860,236,.45,MUTED)
    text(canvas,f'{fps:.1f}',1080,248,.85,GREEN,2)
    active=any(d['alerted'] for d in states)
    color=RED if active else AMBER if states else GREEN
    cv2.rectangle(canvas,(848,289),(1176,345),PANEL,-1)
    cv2.rectangle(canvas,(848,289),(852,345),color,-1)
    text(canvas,'ALERTA ACTIVA' if active else 'CONTABILIZANDO' if states else 'SIN DETECCIONES',865,323,.65,color,2)
    text(canvas,'SEGUIMIENTO POR DISPOSITIVO',848,375,.49,MUTED)
    ordered=sorted(states,key=lambda d:(not d['alerted'],-d['visible_seconds']))
    for i,d in enumerate(ordered[:3]):
        y=389+i*83; c=RED if d['alerted'] else GREEN
        cv2.rectangle(canvas,(848,y),(1176,y+74),PANEL,-1)
        text(canvas,f"ID {d['track_id']}   |   {d['confidence']:.0%}",860,y+23,.54,WHITE)
        text(canvas,f"{d['visible_seconds']:.1f} s",1082,y+23,.55,c)
        cv2.rectangle(canvas,(860,y+39),(1164,y+47),(65,54,43),-1)
        length=int(304*min(1,max(0,d['visible_seconds']/duration)))
        if length: cv2.rectangle(canvas,(860,y+39),(860+length,y+47),c,-1)
        text(canvas,'ALERTA' if d['alerted'] else f'Umbral: {duration:g} s',860,y+65,.43,c)
    if not ordered: text(canvas,'Esperando celulares...',860,420,.55,MUTED)
    if len(ordered)>3: text(canvas,f'+ {len(ordered)-3} dispositivos',860,660,.48,MUTED)
    text(canvas,'YOLO26n E05  /  ByteTrack  /  UPAO',848,695,.46,MUTED)
    return canvas
