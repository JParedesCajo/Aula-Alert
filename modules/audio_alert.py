
import threading
import queue
import pyttsx3
import winsound

from config.settings import ALERT_MESSAGE


_alert_queue = queue.Queue()
_worker_lock = threading.Lock()
_worker_thread = None


def _voice_worker():

    engine = None

    while True:

        message = _alert_queue.get()

        try:

            if engine is None:

                engine = pyttsx3.init("sapi5")

                engine.setProperty("rate", 165)
                engine.setProperty("volume", 1.0)

                # Buscar una voz en español
                for voice in engine.getProperty("voices"):

                    description = (
                        str(voice.name) + " " +
                        str(voice.id) + " " +
                        str(voice.languages)
                    ).lower()

                    if any(lang in description for lang in (
                        "spanish",
                        "español",
                        "es-es",
                        "es-mx",
                        "es-pe",
                        "es_es",
                        "es_mx"
                    )):
                        engine.setProperty("voice", voice.id)
                        break

            engine.say(message)
            engine.runAndWait()

        except Exception as exc:

            print(f"Error de alerta por voz: {exc}")

            engine = None

            # Sonido de respaldo
            try:
                winsound.Beep(1200, 500)
            except RuntimeError:
                winsound.MessageBeep()

        finally:

            _alert_queue.task_done()


def play_alert():

    global _worker_thread

    with _worker_lock:

        if (
            _worker_thread is None
            or not _worker_thread.is_alive()
        ):

            _worker_thread = threading.Thread(
                target=_voice_worker,
                daemon=True
            )

            _worker_thread.start()

    _alert_queue.put(ALERT_MESSAGE)
