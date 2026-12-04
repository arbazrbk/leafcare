"""
HomeView        /                 public
HowItWorksView  /how-it-works/    public
DetectView      /detect/          upload a photo (login); /detect/?second_of=<id> adds a 2nd photo
"""
from django.contrib.auth.mixins import LoginRequiredMixin
from django.utils.decorators import method_decorator
from django.views.decorators.csrf import ensure_csrf_cookie
from django.views.generic import TemplateView

from ..models import Disease


class DiseaseStatsMixin:
    """Numbers shown on the home page."""

    def disease_stats(self) -> dict:
        diseases = Disease.objects.diseases()
        return {
            "disease_count": diseases.count(),
            "crop_count": len([c for c in diseases.crop_names() if c != "Many crops"]),
        }


class HomeView(DiseaseStatsMixin, TemplateView):
    template_name = "pages/home.html"

    def get_context_data(self, **kwargs):
        return {
            **super().get_context_data(**kwargs),
            **self.disease_stats(),
            "crops": Disease.objects.diseases().crop_names(),
        }


class HowItWorksView(TemplateView):
    template_name = "pages/how_it_works.html"


@method_decorator(ensure_csrf_cookie, name="dispatch")
class DetectView(LoginRequiredMixin, TemplateView):
    template_name = "detection/detect.html"

    def get_context_data(self, **kwargs):
        return {
            **super().get_context_data(**kwargs),
            "diseases": Disease.website_data(),     # names and information used by static/js/detect.js
            "second_of": self.second_of_scan(),
        }

    def second_of_scan(self):
        """/detect/?second_of=12 -> the user's scan #12, if a second photo can still be added to it."""
        scan_id = self.request.GET.get("second_of", "")
        if not scan_id.isdigit():
            return None
        return self.request.user.scans.visible().filter(pk=scan_id, previous__isnull=True).first()
