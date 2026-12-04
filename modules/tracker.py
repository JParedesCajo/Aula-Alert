from config.settings import TRACKER_CONFIG, MAX_BOX_AREA_RATIO, CONFIDENCE_THRESHOLD


class PhoneTracker:
    def __init__(self, detector):
        self.model = detector.get_model()
        self.settings = detector.get_prediction_settings()
        self.raw_detection_count = 0

    def process_frame(self, frame):
        result = self.model.track(source=frame, persist=True, tracker=str(TRACKER_CONFIG), classes=[0], verbose=False, **self.settings)[0]
        boxes = result.boxes
        self.raw_detection_count = len(boxes) if boxes is not None else 0
        detections = []
        if boxes is None or boxes.id is None:
            return detections, frame.copy()
        h, w = frame.shape[:2]
        for tid, bbox, conf in zip(boxes.id.int().cpu().tolist(), boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist()):
            x1,y1,x2,y2 = bbox
            area = max(0,x2-x1)*max(0,y2-y1)/(w*h)
            if 0 < area <= MAX_BOX_AREA_RATIO and conf >= CONFIDENCE_THRESHOLD:
                detections.append(dict(track_id=tid, bbox=bbox, confidence=conf, class_id=0))
        return detections, frame.copy()
