class TemporalAnalyzer:
    def __init__(self, duration=8.0, gap=0.5):
        self.duration, self.gap = duration, gap
        self.states = {}

    def update(self, detections, now):
        for tid in list(self.states):
            if now - self.states[tid]['last'] > self.gap:
                del self.states[tid]
        output = []
        for d in detections:
            tid = d['track_id']
            state = self.states.setdefault(tid, {'start': now, 'last': now, 'alerted': False})
            state['last'] = now
            elapsed = now - state['start']
            event = elapsed >= self.duration and not state['alerted']
            if event:
                state['alerted'] = True
            output.append(dict(d, visible_seconds=elapsed, event=event, alerted=state['alerted']))
        return output
