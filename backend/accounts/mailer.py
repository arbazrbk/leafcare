"""
Sending emails and writing them into the EmailLog table.

    email_status()      is a real email account set up, or are emails only printed?
    LoggedSend          sends one email; records it as sent / printed / failed
    send_reset_email()  the "forgot password" email for one user (used by the admin action)
    send_test_email()   a short test email (admin panel button); raises SEND_ERRORS if it fails
"""
import smtplib
import socket

from django.conf import settings
from django.core.mail import send_mail

from .models import EmailLog

# Errors that mean "the email could not be sent" (wrong app password, no internet, Gmail refused ...)
SEND_ERRORS = (smtplib.SMTPException, socket.error, OSError)


def email_status() -> dict:
    """What the admin panel shows about the email setup."""
    real = settings.EMAIL_BACKEND.endswith("smtp.EmailBackend")
    return {
        "real": real,
        "host": getattr(settings, "EMAIL_HOST", "") if real else "",
        "sender": settings.DEFAULT_FROM_EMAIL,
    }


class LoggedSend:
    """with LoggedSend(kind, to, subject, user, sent_by): <send the email>  -> one EmailLog row."""

    def __init__(self, kind, to, subject, user=None, sent_by=None):
        self.row = dict(kind=kind, to=to, subject=subject[:200], user=user, sent_by=sent_by)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            status = EmailLog.Status.SENT if email_status()["real"] else EmailLog.Status.PRINTED
            EmailLog.objects.create(status=status, **self.row)
        elif issubclass(exc_type, SEND_ERRORS):
            EmailLog.objects.create(status=EmailLog.Status.FAILED, error=f"{exc_type.__name__}: {exc}", **self.row)
        return False        # the error still goes to the caller


def can_get_reset_email(user) -> bool:
    """Django only sends the link to active accounts that have an email and a normal password."""
    return bool(user.email) and user.is_active and user.has_usable_password()


def send_reset_email(user, request, sent_by=None) -> bool:
    """The same email as "Forgot password", for one user. True if it went out (or was printed)."""
    from .forms import StyledPasswordResetForm
    from .views import PasswordResetView

    if not can_get_reset_email(user):
        return False
    form = StyledPasswordResetForm({"email": user.email})
    form.is_valid()
    form.kind = EmailLog.Kind.ADMIN_RESET
    form.sent_by = sent_by
    form.save(
        request=request,
        domain_override=request.get_host(),
        use_https=request.is_secure(),
        subject_template_name=PasswordResetView.subject_template_name,
        email_template_name=PasswordResetView.email_template_name,
        html_email_template_name=PasswordResetView.html_email_template_name,
    )
    return not form.failed


def send_test_email(to: str, sent_by=None) -> None:
    subject = "LeafCare test email"
    with LoggedSend(EmailLog.Kind.TEST, to, subject, sent_by=sent_by):
        send_mail(
            subject,
            "This is a test email from the LeafCare admin panel.\n"
            "If you can read it, password reset emails will reach your users too.\n\n- LeafCare",
            None, [to],
        )
