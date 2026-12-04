import threading
import pyttsx3


class AlertSpeaker:
    def __init__(self, text="Celular detectado"):
        self.text = text
        self._lock = threading.Lock()
        self._speaking = False

    def _speak_worker(self):
        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", 165)
            engine.setProperty("volume", 1.0)
            engine.say(self.text)
            engine.runAndWait()
        except Exception as e:
            print(f"[ALERTA VOZ] Error: {e}")
        finally:
            with self._lock:
                self._speaking = False

    def speak(self):
        with self._lock:
            if self._speaking:
                return
            self._speaking = True

        thread = threading.Thread(
            target=self._speak_worker,
            daemon=True
        )
        thread.start()