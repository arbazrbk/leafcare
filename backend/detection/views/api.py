"""
JSON used by the detect page (static/js/detect.js)

    PredictView  POST /predict      leaf photo -> 3-step CNN result, saved as a Scan   (login)
                                    with second_of=<scan id>: both photos are checked together
    AdviceView   POST /api/advice   disease label -> explanation and cure from the LLM (login)
    StatusView   GET  /api/status   which models are loaded, is the LLM running
"""
import logging
import uuid

from django.core.files.base import ContentFile
from django.http import JsonResponse
from django.views import View

from ..forms import PredictForm
from ..models import Scan
from ..services.advisor import AdviceError
from ..services.gradcam import HeatmapRenderer
from ..services.images import LeafImage
from .mixins import DetectionServicesMixin, JsonBodyMixin, LoginRequiredJsonMixin

logger = logging.getLogger(__name__)


class StatusView(DetectionServicesMixin, View):
    http_method_names = ["get"]

    def get(self, request):
        return JsonResponse({
            "models": self.pipeline.status(),
            "llm": {"model": self.advisor.model, "available": self.advisor.is_available()},
        })


class PredictView(LoginRequiredJsonMixin, DetectionServicesMixin, View):
    http_method_names = ["post"]
    form_class = PredictForm
    renderer = HeatmapRenderer()
    login_message = "Please log in to check a photo."

    def post(self, request):
        form = self.form_class(request.POST, request.FILES)
        if not form.is_valid():
            return self.json_error(form.first_error(), 400)

        image, crop = form.cleaned_data["image"], form.cleaned_data["crop"]
        previous = None
        if form.cleaned_data["second_of"]:
            previous = self.request.user.scans.filter(pk=form.cleaned_data["second_of"]).first()
            if previous is None:
                return self.json_error("The first check was not found.", 404)
            if previous.previous_id:
                return self.json_error("This result already uses 2 photos. Please start a new check.", 400)
            crop = crop or previous.crop

        try:
            images = [LeafImage.from_saved(previous.image), image] if previous else [image]
            answer = self.pipeline.run(images, crop)
        except Exception:
            logger.exception("Prediction failed")
            return self.json_error("Something went wrong while checking the photo.", 500)

        result = answer.to_dict()
        scan = self.save_scan(image, crop, result, previous, self.heatmap_jpeg(images, answer))
        return JsonResponse({
            **result, "crop": crop, "scan_id": scan.pk, "scan_url": scan.get_absolute_url(),
            "heatmap_url": scan.heatmap.url if scan.heatmap else None,
        })

    def heatmap_jpeg(self, images, answer) -> bytes | None:
        """The heatmap is extra information: if it fails, the result is still shown."""
        try:
            heatmap = self.pipeline.heatmap(images, answer)
            return self.renderer.to_jpeg(heatmap.image.pil, heatmap.values) if heatmap else None
        except Exception:
            logger.exception("Heatmap failed")
            return None

    def save_scan(self, image, crop: str, result: dict, previous: Scan | None = None,
                  heatmap: bytes | None = None) -> Scan:
        scan = Scan(user=self.request.user, crop=crop, result=result, previous=previous,
                    demo=result.get("demo", False), **Scan.summary_of(result))
        name = f"{uuid.uuid4().hex[:16]}.jpg"
        scan.image.save(name, ContentFile(image.to_jpeg()), save=False)
        if heatmap:
            scan.heatmap.save(name, ContentFile(heatmap), save=False)
        scan.save()
        return scan


class AdviceView(LoginRequiredJsonMixin, JsonBodyMixin, DetectionServicesMixin, View):
    http_method_names = ["post"]

    def post(self, request):
        try:
            label = self.json_body().get("label", "")
        except ValueError:
            return self.json_error("Send JSON like {\"label\": \"Tomato___Early_blight\"}.", 400)

        # Only disease names our model knows can reach the LLM
        if not isinstance(label, str) or not self.pipeline.knows_disease(label):
            return self.json_error("Unknown disease.", 400)

        try:
            return JsonResponse(self.advisor.get_advice(label))
        except AdviceError as exc:
            logger.warning("LLM advice failed: %s", exc)
            return self.json_error("AI advice is not available right now.", 503)
