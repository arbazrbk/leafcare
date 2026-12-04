import json

from django.apps import apps
from django.http import JsonResponse
from django.shortcuts import resolve_url


class DetectionServicesMixin:
    """Gives views access to the shared pipeline and LLM advisor."""

    @property
    def services(self):
        return apps.get_app_config("detection")

    @property
    def pipeline(self):
        return self.services.pipeline

    @property
    def advisor(self):
        return self.services.advisor


class JsonErrorMixin:
    @staticmethod
    def json_error(message: str, status: int, **extra) -> JsonResponse:
        return JsonResponse({"error": message, **extra}, status=status)


class LoginRequiredJsonMixin(JsonErrorMixin):
    """Like LoginRequiredMixin, but answers the JavaScript with JSON 401 instead of a redirect."""

    login_message = "Please log in first."

    def dispatch(self, request, *args, **kwargs):
        if not request.user.is_authenticated:
            return self.json_error(self.login_message, 401, login_url=resolve_url("accounts:login"))
        return super().dispatch(request, *args, **kwargs)


class JsonBodyMixin:
    def json_body(self) -> dict:
        """The request's JSON object, or ValueError."""
        data = json.loads(self.request.body or b"{}")
        if not isinstance(data, dict):
            raise ValueError("JSON object expected")
        return data
