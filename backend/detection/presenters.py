"""
ScanResult: turns a saved Scan into what the result pages show
(title, badge, the 3 checks, other possibilities, disease information).

The history list shows many scans at once, so ScanResult.wrap() looks up the
diseases of all of them with ONE database query.
"""
from functools import cached_property

from .models import Disease, Scan

LOW_CONFIDENCE = 0.6     # same limit as the detect page


def pretty_label(label: str) -> tuple[str, str]:
    """'Tomato___Early_blight' -> ('Early blight', 'Tomato') when the label is not in the database."""
    crop, _, disease = label.partition("___")
    return (disease or crop).replace("_", " "), crop.replace("_", " ")


class ScanResult:
    def __init__(self, scan: Scan, diseases: dict[str, Disease] | None = None):
        self.scan = scan
        self.steps = scan.result.get("steps", {})
        self.predictions = scan.result.get("predictions", [])
        self._diseases = diseases if diseases is not None else self.load_diseases([scan])

    # ---------- Loading ----------
    @staticmethod
    def labels_needed(scan: Scan) -> set[str]:
        labels = {p["label"] for p in scan.result.get("predictions", [])[:3]}
        if scan.crop:
            labels.add(f"{scan.crop}___healthy")
        return labels

    @classmethod
    def load_diseases(cls, scans) -> dict[str, Disease]:
        labels = set().union(*(cls.labels_needed(s) for s in scans)) if scans else set()
        return {d.label: d for d in Disease.objects.filter(label__in=labels)}

    @classmethod
    def wrap(cls, scans) -> list["ScanResult"]:
        scans = list(scans)
        diseases = cls.load_diseases(scans)
        return [cls(scan, diseases) for scan in scans]

    # ---------- What the page shows ----------
    def name_and_crop(self, label: str) -> tuple[str, str]:
        disease = self._diseases.get(label)
        return (disease.name, disease.crop) if disease else pretty_label(label)

    @cached_property
    def disease(self) -> Disease | None:
        """Information for the tabs: the disease found, or the crop's 'healthy' entry."""
        if self.scan.status == Scan.Status.DISEASED:
            return self._diseases.get(self.scan.label)
        if self.scan.status == Scan.Status.HEALTHY and self.scan.crop:
            return self._diseases.get(f"{self.scan.crop}___healthy")
        return None

    @cached_property
    def crop_name(self) -> str:
        if self.scan.status == Scan.Status.DISEASED:
            return self.name_and_crop(self.scan.label)[1]
        if not self.scan.crop:
            return ""
        healthy = self._diseases.get(f"{self.scan.crop}___healthy")
        return healthy.crop if healthy else Disease.objects.crop_name_for(self.scan.crop)

    @property
    def is_leaf(self) -> bool:
        return self.scan.status != Scan.Status.NOT_LEAF

    @property
    def title(self) -> str:
        status = self.scan.status
        if status == Scan.Status.NOT_LEAF:
            return "No leaf found"
        if status == Scan.Status.HEALTHY:
            return f"Healthy {self.crop_name} leaf" if self.crop_name else "Healthy leaf"
        return self.name_and_crop(self.scan.label)[0]

    @property
    def subtitle(self) -> str:
        status = self.scan.status
        if status == Scan.Status.NOT_LEAF:
            return "Please upload a clear photo of one plant leaf."
        if status == Scan.Status.HEALTHY:
            return "No disease was found. Keep looking after your plants."
        return self.crop_name

    @property
    def low_confidence(self) -> bool:
        return self.is_leaf and self.scan.confidence < LOW_CONFIDENCE

    @property
    def can_add_second_photo(self) -> bool:
        """Low confidence on a single photo: offer to check a second photo of the same plant."""
        return self.low_confidence and not self.scan.previous_id

    @property
    def badge(self) -> tuple[str, str]:
        """(css class, text)"""
        status = self.scan.status
        if status == Scan.Status.NOT_LEAF:
            return "badge-warn", "No leaf found"
        if status == Scan.Status.HEALTHY:
            return "badge-healthy", "Healthy"
        if self.low_confidence:
            return "badge-warn", "Possible disease"
        return "badge-danger", "Disease found"

    @property
    def bar_class(self) -> str:
        if self.low_confidence:
            return "low"
        return "mid" if self.scan.confidence < 0.8 else ""

    @property
    def confidence_pct(self) -> int:
        return round(self.scan.confidence * 100)

    @property
    def checks(self) -> list[dict]:
        """The 3 CNN checks, for the step indicator."""
        leaf, health, disease = (self.steps.get(k) for k in ("leaf", "health", "disease"))
        sure = lambda step: f"{round(step.get('confidence', 0) * 100)}% sure"
        items = [
            {"cls": "pass", "title": "Leaf check", "text": f"Leaf found · {sure(leaf)}"}
            if leaf and leaf.get("is_leaf") else
            {"cls": "stop", "title": "Leaf check", "text": f"Not a leaf · {sure(leaf or {})}"}
        ]
        if not health:
            items.append({"cls": "skip", "title": "Health check", "text": "Not checked"})
        elif health.get("healthy"):
            items.append({"cls": "done-healthy", "title": "Health check", "text": f"Healthy · {sure(health)}"})
        else:
            items.append({"cls": "sick", "title": "Health check", "text": f"Sick · {sure(health)}"})
        if not disease:
            text = "Not needed (healthy)" if health else "Not checked"
            items.append({"cls": "skip", "title": "Disease check", "text": text})
        else:
            items.append({"cls": "pass", "title": "Disease check", "text": self.name_and_crop(disease["label"])[0]})
        return items

    @property
    def others(self) -> list[dict]:
        """2nd and 3rd guesses of the disease model."""
        result = []
        for p in self.predictions[1:3]:
            name, crop = self.name_and_crop(p["label"])
            result.append({"name": name, "crop": crop, "pct": round(p["confidence"] * 100)})
        return result
