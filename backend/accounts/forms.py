import logging

from django import forms
from django.contrib.auth import get_user_model
from django.contrib.auth.forms import (
    AuthenticationForm, PasswordChangeForm, PasswordResetForm, SetPasswordForm, UserCreationForm,
)
from django.core.mail import EmailMultiAlternatives
from django.template.loader import render_to_string

User = get_user_model()
logger = logging.getLogger(__name__)


class StyledFormMixin:
    """Adds the LeafCare input style to every field."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for field in self.fields.values():
            field.widget.attrs.setdefault("class", "input")


class UniqueEmailMixin:
    """One account per email address (not counting the user's own account)."""

    def clean_email(self) -> str:
        email = self.cleaned_data["email"].strip().lower()
        others = User.objects.filter(email__iexact=email)
        if self.instance.pk:
            others = others.exclude(pk=self.instance.pk)
        if others.exists():
            raise forms.ValidationError(self.email_taken_message)
        return email


class SignUpForm(UniqueEmailMixin, StyledFormMixin, UserCreationForm):
    """Sign up with a username, an email address and a password."""

    email = forms.EmailField(
        help_text="We only use it if you forget your password.",
        widget=forms.EmailInput(attrs={"autocomplete": "email"}),
    )

    email_taken_message = "An account with this email already exists. Please log in."

    class Meta(UserCreationForm.Meta):
        model = User
        fields = ("username", "email")


class LoginForm(StyledFormMixin, AuthenticationForm):
    """Log in with the username or the email address."""

    username = forms.CharField(
        label="Username or email",
        widget=forms.TextInput(attrs={"autofocus": True, "autocomplete": "username"}),
    )


class ProfileForm(UniqueEmailMixin, StyledFormMixin, forms.ModelForm):
    """Change the username and the email address."""

    email_taken_message = "Another account already uses this email."

    class Meta:
        model = User
        fields = ("username", "email")
        help_texts = {"username": "Letters, digits and @/./+/-/_ only."}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields["email"].required = True


class StyledPasswordChangeForm(StyledFormMixin, PasswordChangeForm):
    pass


class StyledPasswordResetForm(StyledFormMixin, PasswordResetForm):
    """Forgot password form. Every email it sends is written into the EmailLog table."""

    kind = "password_reset"     # the admin action sets "admin_reset"
    sent_by = None              # admin who sent it
    failed = False              # True if an email could not be sent

    def send_mail(self, subject_template_name, email_template_name, context, from_email, to_email,
                  html_email_template_name=None):
        """Same email as Django's (text + designed HTML version), but the result goes into EmailLog.

        Like Django, a failure is not shown to the person on the website (that would tell
        strangers which emails have an account); the admin sees it in the email log.
        """
        from .mailer import SEND_ERRORS, LoggedSend

        subject = "".join(render_to_string(subject_template_name, context).splitlines())
        message = EmailMultiAlternatives(subject, render_to_string(email_template_name, context),
                                         from_email, [to_email])
        if html_email_template_name:
            message.attach_alternative(render_to_string(html_email_template_name, context), "text/html")
        try:
            with LoggedSend(self.kind, to_email, subject, user=context.get("user"), sent_by=self.sent_by):
                message.send()
        except SEND_ERRORS:
            self.failed = True
            logger.exception("Password reset email to user %s could not be sent", context["user"].pk)


class StyledSetPasswordForm(StyledFormMixin, SetPasswordForm):
    pass


class DeleteAccountForm(StyledFormMixin, forms.Form):
    """Asks for the password again before the account is deleted."""

    password = forms.CharField(
        label="Your password", strip=False,
        widget=forms.PasswordInput(attrs={"autocomplete": "current-password"}),
    )

    def __init__(self, user, *args, **kwargs):
        self.user = user
        super().__init__(*args, **kwargs)

    def clean_password(self) -> str:
        password = self.cleaned_data["password"]
        if not self.user.check_password(password):
            raise forms.ValidationError("This password is not correct.")
        return password
