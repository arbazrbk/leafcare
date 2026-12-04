"""
HistoryView       /history/             the user's saved scans (login)
ScanDetailView    /history/<id>/        full result of one scan + "Result looks wrong?" form (login)
ClearHistoryView  /history/clear/       POST: hide all scans from the user (admin still sees them)
"""
from django.contrib import messages
from django.contrib.auth.mixins import LoginRequiredMixin
from django.shortcuts import redirect
from django.views import View
from django.views.generic import DetailView, ListView
from django.views.generic.edit import FormMixin

from ..forms import ReportForm
from ..models import WrongResultReport
from ..presenters import ScanResult


class UserScansMixin(LoginRequiredMixin):
    """Only the logged-in user's own scans."""

    def get_queryset(self):
        return self.request.user.scans.visible().select_related("report", "previous")


class HistoryView(UserScansMixin, ListView):
    template_name = "history/list.html"
    paginate_by = 12

    def get_context_data(self, **kwargs):
        ctx = super().get_context_data(**kwargs)
        ctx["results"] = ScanResult.wrap(ctx["object_list"])
        return ctx


class ScanDetailView(UserScansMixin, FormMixin, DetailView):
    template_name = "history/detail.html"
    context_object_name = "scan"
    form_class = ReportForm

    def get_form_kwargs(self):
        kwargs = super().get_form_kwargs()
        kwargs["instance"] = getattr(self.object, "report", None)
        return kwargs

    def get_context_data(self, **kwargs):
        return {**super().get_context_data(**kwargs), "result": ScanResult(self.object)}

    def post(self, request, *args, **kwargs):
        self.object = self.get_object()
        form = self.get_form()
        return self.form_valid(form) if form.is_valid() else self.form_invalid(form)

    def form_valid(self, form):
        report = form.save(commit=False)
        report.scan, report.user = self.object, self.request.user
        report.status = WrongResultReport.Status.NEW
        report.save()
        messages.success(self.request, "Thank you! Our group will check this result.")
        return redirect(self.object)


class ClearHistoryView(LoginRequiredMixin, View):
    http_method_names = ["post"]

    def post(self, request):
        hidden = request.user.scans.visible().update(hidden_by_user=True)
        messages.info(request, f"{hidden} check(s) removed from your history.")
        return redirect("detection:history")
