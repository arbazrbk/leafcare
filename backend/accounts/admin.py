"""
Admin panel for accounts

    LeafCareUserAdmin  users, their number of scans, and the action "Send password reset email"
    EmailLogAdmin      every email the site sent: to whom, sent / failed / only printed, and why it failed;
                       at the top: is Gmail set up, and a form to send a test email
"""
from django import forms
from django.contrib import admin, messages
from django.contrib.auth import get_user_model
from django.contrib.auth.admin import UserAdmin
from django.core.exceptions import PermissionDenied
from django.db.models import Count
from django.shortcuts import redirect
from django.urls import path, reverse
from django.utils.html import format_html

from .mailer import SEND_ERRORS, can_get_reset_email, email_status, send_reset_email, send_test_email
from .models import EmailLog

User = get_user_model()

# django.contrib.auth already registered the default User admin: replace it with ours
if admin.site.is_registered(User):
    admin.site.unregister(User)


@admin.register(User)
class LeafCareUserAdmin(UserAdmin):
    """The normal Django user admin, plus scans, last reset email and a "send reset email" action."""

    list_display = ("username", "email", "scan_count", "last_reset_email", "is_staff", "is_active",
                    "date_joined", "last_login")
    list_filter = ("is_staff", "is_active", "date_joined")
    ordering = ("-date_joined",)
    actions = ["send_password_reset"]

    def get_queryset(self, request):
        return super().get_queryset(request).annotate(_scan_count=Count("scans", distinct=True))

    @admin.display(description="Scans", ordering="_scan_count")
    def scan_count(self, user):
        return user._scan_count

    @admin.display(description="Last reset email")
    def last_reset_email(self, user):
        log = (EmailLog.objects.filter(user=user)
               .exclude(kind=EmailLog.Kind.TEST).order_by("-created_at").first())
        if log is None:
            return "–"
        return format_html("{} {}", status_badge(log.status), log.created_at.strftime("%d %b %Y, %H:%M"))

    @admin.action(description="Send password reset email to the selected users")
    def send_password_reset(self, request, queryset):
        sent, failed, skipped = [], [], []
        for user in queryset:
            if not can_get_reset_email(user):
                skipped.append(user.username)
            elif send_reset_email(user, request, sent_by=request.user):
                sent.append(user.username)
            else:
                failed.append(user.username)

        printed = not email_status()["real"]
        if sent:
            where = "printed in the server terminal (no email account set up)" if printed else "sent"
            self.message_user(request, f"Reset email {where}: {', '.join(sent)}.", messages.SUCCESS)
        if failed:
            self.message_user(request, f"Could not send to: {', '.join(failed)}. See the email log for the reason.",
                              messages.ERROR)
        if skipped:
            self.message_user(request, f"Skipped (no email, inactive, or no password): {', '.join(skipped)}.",
                              messages.WARNING)


# ---------- Email log ----------
BADGE_COLOURS = {
    EmailLog.Status.SENT: ("#e3f4e6", "#1f6b35", "✔ Sent"),
    EmailLog.Status.PRINTED: ("#fff4d6", "#7a5a00", "🖥 Terminal only"),
    EmailLog.Status.FAILED: ("#fde5e3", "#a1271b", "✖ Failed"),
}


def status_badge(status: str):
    bg, fg, text = BADGE_COLOURS[status]
    return format_html('<span style="background:{};color:{};padding:2px 9px;border-radius:10px;'
                       'font-weight:600;white-space:nowrap">{}</span>', bg, fg, text)


class TestEmailForm(forms.Form):
    to = forms.EmailField(label="Send a test email to")


@admin.register(EmailLog)
class EmailLogAdmin(admin.ModelAdmin):
    """Read-only list of sent emails. Rows are added by the site itself, never by hand."""

    change_list_template = "admin/accounts/emaillog/change_list.html"
    list_display = ("created_at", "badge", "kind", "to", "user_link", "sent_by")
    list_filter = ("status", "kind", "created_at")
    search_fields = ("to", "user__username", "subject")
    date_hierarchy = "created_at"
    list_select_related = ("user", "sent_by")
    readonly_fields = ("created_at", "badge", "kind", "to", "user", "subject", "error", "sent_by")
    fields = readonly_fields

    @admin.display(description="Status", ordering="status")
    def badge(self, log):
        return status_badge(log.status)

    @admin.display(description="User", ordering="user__username")
    def user_link(self, log):
        if log.user is None:
            return "–"
        url = reverse("admin:auth_user_change", args=[log.user.pk])
        return format_html('<a href="{}">{}</a>', url, log.user.username)

    def has_add_permission(self, request):
        return False

    def has_change_permission(self, request, obj=None):
        return False        # a record of what happened: it can be viewed or deleted, not edited

    # ----- Email status box + test email (top of the list) -----
    def get_urls(self):
        own = [path("send-test/", self.admin_site.admin_view(self.send_test_view), name="accounts_emaillog_send_test")]
        return own + super().get_urls()

    def changelist_view(self, request, extra_context=None):
        extra_context = {
            **(extra_context or {}),
            "email_status": email_status(),
            "test_form": TestEmailForm(initial={"to": request.user.email}),
            "counts": [(status, label, EmailLog.objects.filter(status=status).count())
                       for status, label in (("sent", "Sent"), ("printed", "Terminal only"), ("failed", "Failed"))],
            "last_failed": EmailLog.objects.filter(status=EmailLog.Status.FAILED).first(),
        }
        return super().changelist_view(request, extra_context)

    def send_test_view(self, request):
        back = reverse("admin:accounts_emaillog_changelist")
        if request.method != "POST":
            return redirect(back)
        if not self.has_view_permission(request):
            raise PermissionDenied
        form = TestEmailForm(request.POST)
        if not form.is_valid():
            self.message_user(request, "Please write a valid email address.", messages.ERROR)
            return redirect(back)

        to = form.cleaned_data["to"]
        try:
            send_test_email(to, sent_by=request.user)
        except SEND_ERRORS as exc:
            self.message_user(request, f"Test email failed: {exc}", messages.ERROR)
        else:
            if email_status()["real"]:
                self.message_user(request, f"Test email sent to {to}. Check the inbox (and Spam).", messages.SUCCESS)
            else:
                self.message_user(request, "No email account set up: the test email was only printed "
                                           "in the server terminal.", messages.WARNING)
        return redirect(back)
