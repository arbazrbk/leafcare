"""
Database tables of the accounts app

    EmailLog   one row for every email the site tried to send (password reset, test email),
               so the admin can see whether it went out, and why it failed if it did not
"""
from django.conf import settings
from django.db import models


class EmailLog(models.Model):
    class Kind(models.TextChoices):
        PASSWORD_RESET = "password_reset", "Forgot password (by user)"
        ADMIN_RESET = "admin_reset", "Reset link (by admin)"
        TEST = "test", "Test email"

    class Status(models.TextChoices):
        SENT = "sent", "Sent"
        PRINTED = "printed", "Terminal only"
        FAILED = "failed", "Failed"

    kind = models.CharField(max_length=20, choices=Kind.choices)
    to = models.EmailField("sent to")
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL, null=True, blank=True, on_delete=models.SET_NULL,
        related_name="email_logs", help_text="Account the email is about",
    )
    subject = models.CharField(max_length=200)
    status = models.CharField(max_length=10, choices=Status.choices)
    error = models.TextField(blank=True, help_text="What went wrong (only for failed emails)")
    sent_by = models.ForeignKey(
        settings.AUTH_USER_MODEL, null=True, blank=True, on_delete=models.SET_NULL,
        related_name="+", help_text="Admin who sent it (empty when the user asked)",
    )
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)

    class Meta:
        ordering = ["-created_at"]
        verbose_name = "email log"

    def __str__(self):
        return f"{self.get_kind_display()} to {self.to} - {self.get_status_display()}"
