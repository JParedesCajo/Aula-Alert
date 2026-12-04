import time
import cv2
from modules.dashboard import render
from config.settings import PHONE_VISIBLE_SECONDS, TRACKER_LOST_SECONDS
from modules.camera import Camera
from modules.detector import PhoneDetector
from modules.tracker import PhoneTracker
from modules.temporal_analyzer import TemporalAnalyzer
from modules.evidence_manager import save_event
from modules.audio_alert import play_alert


def main():
    camera = Camera()
    tracker = PhoneTracker(PhoneDetector())
    timer = TemporalAnalyzer(PHONE_VISIBLE_SECONDS, TRACKER_LOST_SECONDS)
    pending = []
    count = 0
    try:
        camera.open()
        cv2.namedWindow("Aula-Alert", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Aula-Alert", 1200, 720)
        while True:
            ok, frame = camera.read()
            if not ok:
                print('No se pudo leer la camara')
                break
            now = time.monotonic()
            detections, view = tracker.process_frame(frame)
            states = timer.update(detections, now)
            for d in states:
                x1,y1,x2,y2 = map(int,d['bbox'])
                color = (0,0,255) if d['alerted'] else (0,255,0)
                cv2.rectangle(view,(x1,y1),(x2,y2),color,2)
                label = f"ID {d['track_id']} | {d['visible_seconds']:.1f}s | {d['confidence']:.2f}"
                if d['alerted']:
                    label += ' ALERTA'
                cv2.putText(view,label,(max(0,x1),max(20,y1-8)),cv2.FONT_HERSHEY_SIMPLEX,.5,color,2)
            for d in states:
                if d['event']:
                    count += 1
                    play_alert()
                    pending.append((d,view.copy()))
                    print(f"ALERTA: celular visible ID {d['track_id']} durante {d['visible_seconds']:.2f}s")
            # Retry failed persistence independently of sound; retain the original event image.
            if pending:
                d, evidence = pending[0]
                try:
                    print('Evidencia:',save_event(d,evidence))
                    pending.pop(0)
                except Exception as exc:
                    print('Error guardando evidencia:',exc)
            fps = 1/max(time.monotonic()-now,1e-6)
            dashboard = render(view, states, count, fps, PHONE_VISIBLE_SECONDS)
            cv2.imshow('Aula-Alert', dashboard)
            if (cv2.waitKey(1) & 255) in (ord('q'), 27):
                break
            if cv2.getWindowProperty('Aula-Alert', cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        print('Aula-Alert detenido por el usuario')
    finally:
        if pending:
            print('AVISO: evidencias pendientes sin guardar:',len(pending))
        camera.release()

if __name__ == '__main__':
    main()
