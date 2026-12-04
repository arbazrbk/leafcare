import threading

from django.apps import AppConfig
from django.conf import settings


class DetectionConfig(AppConfig):
    """
    The app keeps ONE pipeline and ONE advisor for the whole server.
    They are created on first use (not at start-up), so commands like
    'manage.py check' stay fast even when TensorFlow models are present.
    """

    name = "detection"
    verbose_name = "Plant disease detection"
    default_auto_field = "django.db.models.BigAutoField"

    _lock = threading.Lock()
    _pipeline = None
    _advisor = None

    @property
    def pipeline(self):
        if self._pipeline is None:
            with self._lock:
                if self._pipeline is None:
                    from .services.pipeline import DetectionPipeline
                    type(self)._pipeline = DetectionPipeline(settings.LEAFCARE)
        return self._pipeline

    @property
    def advisor(self):
        if self._advisor is None:
            with self._lock:
                if self._advisor is None:
                    from .services.advisor import OllamaAdvisor
                    cfg = settings.LEAFCARE
                    type(self)._advisor = OllamaAdvisor(
                        cfg["OLLAMA_URL"], cfg["OLLAMA_MODEL"], cfg["LLM_TIMEOUT_SECONDS"]
                    )
        return self._advisor
