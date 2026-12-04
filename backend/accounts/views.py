"""
Class-based views for accounts

    SignUpView   /accounts/signup/   make an account, then log in straight away
    LogInView    /accounts/login/
    LogOutView   /accounts/logout/   POST only (Django rule)

    ProfileView          /accounts/profile/          see your numbers, change username and email
    PasswordChangeView   /accounts/password/         change your password (knows the old one)
    DeleteAccountView    /accounts/delete/           delete the account and everything in it

    Forgot password (Django sends an email with a one-time link):
    PasswordResetView         /accounts/password-reset/              ask for the link
    PasswordResetDoneView     /accounts/password-reset/sent/         "check your email"
    PasswordResetConfirmView  /accounts/reset/<uidb64>/<token>/      choose a new password
    PasswordResetCompleteView /accounts/reset/done/                  "you can log in now"
"""
from django.conf import settings
from django.contrib import messages
from django.contrib.auth import login, logout
from django.contrib.auth import views as auth_views
from django.contrib.auth.mixins import LoginRequiredMixin
from django.contrib.messages.views import SuccessMessageMixin
from django.shortcuts import redirect, resolve_url
from django.urls import reverse_lazy
from django.utils.http import url_has_allowed_host_and_scheme
from django.views.generic import CreateView, FormView, UpdateView

from .forms import (
    DeleteAccountForm, LoginForm, ProfileForm, SignUpForm, StyledPasswordChangeForm,
    StyledPasswordResetForm, StyledSetPasswordForm,
)


class SafeNextMixin:
    """Sends the user back to ?next=... if it points to our own site."""

    def next_url(self) -> str:
        nxt = self.request.POST.get("next") or self.request.GET.get("next")
        if nxt and url_has_allowed_host_and_scheme(nxt, {self.request.get_host()}, self.request.is_secure()):
            return nxt
        return resolve_url(settings.LOGIN_REDIRECT_URL)


class SignUpView(SafeNextMixin, CreateView):
    form_class = SignUpForm
    template_name = "accounts/signup.html"

    def dispatch(self, request, *args, **kwargs):
        if request.user.is_authenticated:
            return redirect(self.next_url())
        return super().dispatch(request, *args, **kwargs)

    def form_valid(self, form):
        user = form.save()
        login(self.request, user, backend="accounts.backends.UsernameOrEmailBackend")
        messages.success(self.request, f"Welcome to LeafCare, {user.username}!")
        return redirect(self.next_url())

    def get_context_data(self, **kwargs):
        return {**super().get_context_data(**kwargs), "next": self.request.GET.get("next", "")}


class LogInView(auth_views.LoginView):
    form_class = LoginForm
    template_name = "accounts/login.html"
    redirect_authenticated_user = True

    def form_valid(self, form):
        messages.success(self.request, f"Welcome back, {form.get_user().username}!")
        return super().form_valid(form)


class LogOutView(auth_views.LogoutView):
    def post(self, request, *args, **kwargs):
        messages.info(request, "You are logged out.")
        return super().post(request, *args, **kwargs)


# ---------- Profile ----------
class ProfileView(LoginRequiredMixin, SuccessMessageMixin, UpdateView):
    form_class = ProfileForm
    template_name = "accounts/profile.html"
    success_url = reverse_lazy("accounts:profile")
    success_message = "Your profile is saved."

    def get_object(self, queryset=None):
        return self.request.user

    def get_context_data(self, **kwargs):
        user = self.request.user
        return {
            **super().get_context_data(**kwargs),
            "stats": {
                "scans": user.scans.count(),
                "reports": user.reports.count(),
                "feedback": user.feedback.count(),
            },
        }


class PasswordChangeView(SuccessMessageMixin, auth_views.PasswordChangeView):
    form_class = StyledPasswordChangeForm
    template_name = "accounts/password_change.html"
    success_url = reverse_lazy("accounts:profile")
    success_message = "Your password is changed."


class DeleteAccountView(LoginRequiredMixin, FormView):
    form_class = DeleteAccountForm
    template_name = "accounts/delete_account.html"

    def get_form_kwargs(self):
        return {**super().get_form_kwargs(), "user": self.request.user}

    def form_valid(self, form):
        user = self.request.user
        logout(self.request)
        user.delete()            # scans, reports and feedback are deleted with it
        messages.info(self.request, "Your account is deleted.")
        return redirect("detection:home")


# ---------- Forgot password ----------
class PasswordResetView(auth_views.PasswordResetView):
    form_class = StyledPasswordResetForm
    template_name = "accounts/password_reset.html"
    email_template_name = "accounts/emails/password_reset.txt"        # plain text version
    html_email_template_name = "accounts/emails/password_reset.html"  # designed version with a button
    subject_template_name = "accounts/emails/password_reset_subject.txt"
    success_url = reverse_lazy("accounts:password_reset_done")


class PasswordResetDoneView(auth_views.PasswordResetDoneView):
    template_name = "accounts/password_reset_done.html"

    def get_context_data(self, **kwargs):
        # No email account set up yet: the email is only printed in the server terminal
        printed = settings.EMAIL_BACKEND.endswith("ReadableConsoleEmailBackend")
        return {**super().get_context_data(**kwargs), "email_only_printed": printed and settings.DEBUG}


class PasswordResetConfirmView(auth_views.PasswordResetConfirmView):
    form_class = StyledSetPasswordForm
    template_name = "accounts/password_reset_confirm.html"
    success_url = reverse_lazy("accounts:password_reset_complete")


class PasswordResetCompleteView(auth_views.PasswordResetCompleteView):
    template_name = "accounts/password_reset_complete.html"
