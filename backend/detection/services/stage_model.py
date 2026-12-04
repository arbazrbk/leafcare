import json
import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


class StageModel:
    """
    One trained Keras CNN (leaf detector, health classifier or disease classifier).

    TensorFlow is imported only when the model file exists, so the site can run
    in demo mode on a computer without TensorFlow.
    """

    _tensorflow = None

    def __init__(self, name: str, models_dir: Path, file: str, classes: str,
                 default_classes: list, positive: str | None = None):
        self.name = name
        self.path = Path(models_dir) / file
        self.classes_path = Path(models_dir) / classes
        self.class_names = list(default_classes)
        self.positive = positive
        self.model = None
        self.error = None
        self._grad_cam = None
        self._load()

    # ---------- Loading ----------
    @classmethod
    def tensorflow(cls):
        if cls._tensorflow is None:
            import tensorflow as tf  # heavy import, only when a model exists
            cls._tensorflow = tf
        return cls._tensorflow

    def _load(self):
        if self.classes_path.exists():
            self.class_names = json.loads(self.classes_path.read_text(encoding="utf-8"))

        if not self.path.exists():
            return  # no model yet -> demo mode
        try:
            self.model = self.tensorflow().keras.models.load_model(self.path)
            logger.info("Loaded %s model from %s", self.name, self.path.name)
        except Exception as exc:  # TensorFlow missing, broken file, ...
            self.error = f"{type(exc).__name__}: {exc}"
            logger.warning("Could not load %s model: %s", self.name, self.error)

    # ---------- Info ----------
    @property
    def ready(self) -> bool:
        return self.model is not None

    def info(self) -> dict:
        return {
            "file": self.path.name,
            "loaded": self.ready,
            "classes": len(self.class_names),
            "error": self.error,
        }

    # ---------- Prediction ----------
    def predict(self, batch: np.ndarray) -> list[tuple[str, float]]:
        """
        [(class_name, probability), ...] from most to least likely.
        With several photos in the batch, the model's answers are averaged.
        """
        out = np.asarray(self.model.predict(batch, verbose=0), dtype=float)
        out = out.reshape(len(batch), -1).mean(axis=0)

        if out.size == 1:                  # one sigmoid output = p(second class)
            probs = [1.0 - out[0], out[0]]
        else:                              # softmax output
            probs = out.tolist()

        if len(probs) != len(self.class_names):
            raise ValueError(
                f"{self.name} model gives {len(probs)} outputs but has "
                f"{len(self.class_names)} class names in {self.classes_path.name}"
            )
        return sorted(zip(self.class_names, map(float, probs)), key=lambda p: p[1], reverse=True)

    def grad_cam(self, batch: np.ndarray, label: str) -> np.ndarray:
        """Heatmap (0..1) of where the model looked to choose `label`, for the first photo."""
        if self._grad_cam is None:
            from .gradcam import GradCam
            self._grad_cam = GradCam(self.model, self.tensorflow())
        return self._grad_cam(batch, self.class_names.index(label))

    def probability_of_positive(self, batch: np.ndarray) -> float:
        for name, prob in self.predict(batch):
            if name.lower() == self.positive.lower():
                return prob
        raise ValueError(f"Class '{self.positive}' not found in {self.class_names}")
