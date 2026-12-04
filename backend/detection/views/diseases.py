"""
DiseaseListView    /diseases/?crop=Tomato&q=blight   public
DiseaseDetailView  /diseases/<label>/                public
"""
from django.db.models import Q
from django.views.generic import DetailView, ListView

from ..models import Disease


class DiseaseListView(ListView):
    template_name = "diseases/list.html"
    context_object_name = "diseases"

    def get_queryset(self):
        qs = Disease.objects.diseases()
        if crop := self.request.GET.get("crop", "").strip():
            qs = qs.filter(crop=crop)
        if q := self.request.GET.get("q", "").strip():
            qs = qs.filter(Q(name__icontains=q) | Q(crop__icontains=q) | Q(short__icontains=q))
        return qs

    def get_context_data(self, **kwargs):
        return {
            **super().get_context_data(**kwargs),
            "crops": Disease.objects.diseases().crop_names(),
            "active_crop": self.request.GET.get("crop", ""),
            "q": self.request.GET.get("q", ""),
        }


class DiseaseDetailView(DetailView):
    template_name = "diseases/detail.html"
    context_object_name = "disease"
    slug_field = "label"
    slug_url_kwarg = "label"

    def get_queryset(self):
        return Disease.objects.diseases()

    def get_context_data(self, **kwargs):
        disease = self.object
        related = Disease.objects.diseases().filter(crop=disease.crop).exclude(pk=disease.pk)
        return {**super().get_context_data(**kwargs), "related": related}
