"""
The 3-step check, one class per step:

    LeafCheckStep     is this a plant leaf?   no  -> stop with "not_leaf"
    HealthCheckStep   is the leaf healthy?    yes -> stop with "healthy"
    DiseaseCheckStep  which disease is it?         -> "diseased"

A step whose model file is missing uses DemoPredictor instead.

heatmap() shows where the disease model looked (Grad-CAM; a colour-based
spot map in demo mode).

More than one photo of the same plant can be checked together: every model
looks at all photos and the answers are averaged (used when the first photo
gave a low-confidence result and the user adds a second one).
"""
import random
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field

import numpy as np

from .demo import DemoPredictor
from .images import LeafImage
from .stage_model import StageModel


@dataclass
class DetectionContext:
    """Everything a step needs to know about the current photo(s)."""
    images: list[LeafImage]
    batch: np.ndarray          # (number of photos, height, width, 3)
    crop: str
    rng: random.Random


@dataclass
class Heatmap:
    values: np.ndarray         # (height, width), 0..1
    image: LeafImage           # the photo it belongs to
    demo: bool                 # True: colour rule, not the trained model


@dataclass
class DetectionResult:
    """The answer sent to the website as JSON."""
    status: str | None = None              # "not_leaf" | "healthy" | "diseased"
    steps: dict = field(default_factory=dict)
    predictions: list = field(default_factory=list)
    demo: bool = False
    photos: int = 1                        # how many photos the answer is based on

    def add_step(self, name: str, data: dict, demo: bool):
        self.steps[name] = {**data, "demo": demo}
        self.demo = self.demo or demo

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------
class PipelineStep(ABC):
    name = ""

    def __init__(self, model: StageModel, demo: DemoPredictor):
        self.model = model
        self.demo = demo

    @property
    def uses_demo(self) -> bool:
        return not self.model.ready

    @abstractmethod
    def run(self, ctx: DetectionContext, result: DetectionResult) -> bool:
        """Do the check and write it into result. Return False to stop the pipeline."""


class YesNoStep(PipelineStep):
    """
    A yes/no check: the pipeline goes on only when p(positive class) >= threshold.
    Sub-classes say what the demo returns, how the answer looks in the JSON,
    and which status the result gets when the pipeline stops here.
    """

    stop_status = ""

    def __init__(self, model, demo, threshold: float):
        super().__init__(model, demo)
        self.threshold = threshold

    @abstractmethod
    def demo_probability(self, ctx: DetectionContext) -> float:
        """p(positive class) while the real model is not trained."""

    @abstractmethod
    def answer(self, passed: bool) -> dict:
        """What this step adds to the JSON, e.g. {"is_leaf": True}."""

    def run(self, ctx, result):
        if self.uses_demo:
            p = self.demo_probability(ctx)
        else:
            p = self.model.probability_of_positive(ctx.batch)

        passed = p >= self.threshold
        confidence = p if passed else 1 - p
        result.add_step(self.name, {**self.answer(passed), "confidence": round(confidence, 4)}, self.uses_demo)

        if not passed:
            result.status = self.stop_status
        return passed


class LeafCheckStep(YesNoStep):
    """Is this a plant leaf? (positive class: "leaf")"""

    name = "leaf"
    stop_status = "not_leaf"

    def demo_probability(self, ctx):
        return float(np.mean([self.demo.leaf_probability(img) for img in ctx.images]))

    def answer(self, passed):
        return {"is_leaf": passed}


class HealthCheckStep(YesNoStep):
    """Is the leaf sick? (positive class: "diseased")"""

    name = "health"
    stop_status = "healthy"

    def demo_probability(self, ctx):
        return float(np.mean([self.demo.unhealthy_probability(img) for img in ctx.images]))

    def answer(self, passed):
        return {"healthy": not passed}


class DiseaseCheckStep(PipelineStep):
    name = "disease"

    def __init__(self, model, demo, top_k: int):
        super().__init__(model, demo)
        self.top_k = top_k

    def run(self, ctx, result):
        if self.uses_demo:
            ranked = self.demo.rank_diseases(self.model.class_names, ctx.rng)
        else:
            ranked = self.model.predict(ctx.batch)

        ranked = self.filter_by_crop(ranked, ctx.crop)
        result.predictions = [
            {"label": label, "confidence": round(float(p), 4)} for label, p in ranked[: self.top_k]
        ]
        best_label, best_p = ranked[0]
        result.add_step(self.name, {"label": best_label, "confidence": round(float(best_p), 4)}, self.uses_demo)
        result.status = "diseased"
        return True

    @staticmethod
    def filter_by_crop(ranked, crop: str):
        """If the user picked a crop, keep only that crop's diseases and rescale to 100%."""
        if not crop:
            return ranked
        prefix = crop.lower() + "___"
        kept = [(n, p) for n, p in ranked if n.lower().startswith(prefix)]
        total = sum(p for _, p in kept)
        if not kept or total <= 0:
            return ranked  # crop not known by the model: ignore the filter
        return [(n, p / total) for n, p in kept]


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
class DetectionPipeline:
    def __init__(self, config: dict):
        self.img_size = tuple(config["IMG_SIZE"])
        self.models = {
            name: StageModel(name=name, models_dir=config["MODELS_DIR"], **spec)
            for name, spec in config["STAGES"].items()
        }
        demo = self.demo = DemoPredictor()
        self.steps: list[PipelineStep] = [
            LeafCheckStep(self.models["leaf"], demo, config["LEAF_THRESHOLD"]),
            HealthCheckStep(self.models["health"], demo, config["UNHEALTHY_THRESHOLD"]),
            DiseaseCheckStep(self.models["disease"], demo, config["TOP_K"]),
        ]

    def run(self, images: LeafImage | list[LeafImage], crop: str = "") -> DetectionResult:
        """Check one photo, or several photos of the same plant together."""
        images = [images] if isinstance(images, LeafImage) else list(images)
        ctx = DetectionContext(
            images=images,
            batch=np.concatenate([img.to_batch(self.img_size) for img in images]),
            crop=crop,
            rng=random.Random(sum(img.fingerprint for img in images)),
        )
        result = DetectionResult(photos=len(images))
        for step in self.steps:
            if not step.run(ctx, result):
                break
        return result

    def heatmap(self, images: LeafImage | list[LeafImage], result: DetectionResult) -> Heatmap | None:
        """Where the disease model looked, for the newest photo. Only for a disease result."""
        if result.status != "diseased":
            return None
        image = images if isinstance(images, LeafImage) else images[-1]
        model = self.models["disease"]
        if not model.ready:
            return Heatmap(self.demo.spot_map(image), image, demo=True)
        label = result.steps["disease"]["label"]
        return Heatmap(model.grad_cam(image.to_batch(self.img_size), label), image, demo=False)

    def status(self) -> dict:
        return {name: model.info() for name, model in self.models.items()}

    def knows_disease(self, label: str) -> bool:
        return label in self.models["disease"].class_names
