"""
FeedbackView   /feedback/   form to send feedback + the user's earlier feedback and admin replies (login)
"""
from django.contrib import messages
from django.contrib.auth.mixins import LoginRequiredMixin
from django.urls import reverse_lazy
from django.views.generic import CreateView

from .forms import FeedbackForm


class FeedbackView(LoginRequiredMixin, CreateView):
    form_class = FeedbackForm
    template_name = "feedback/feedback.html"
    success_url = reverse_lazy("feedback:index")

    def form_valid(self, form):
        form.instance.user = self.request.user
        messages.success(self.request, "Thank you for your feedback!")
        return super().form_valid(form)

    def get_context_data(self, **kwargs):
        return {**super().get_context_data(**kwargs), "my_feedback": self.request.user.feedback.all()[:10]}
