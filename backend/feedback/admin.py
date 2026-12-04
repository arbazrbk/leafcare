from django.contrib import admin
from django.utils import timezone

from .models import Feedback


@admin.register(Feedback)
class FeedbackAdmin(admin.ModelAdmin):
    list_display = ("id", "user", "stars", "category", "short_message", "status", "replied", "created_at")
    list_display_links = ("id", "short_message")
    list_editable = ("status",)
    list_filter = ("status", "category", "rating", "created_at")
    search_fields = ("user__username", "user__email", "message", "admin_reply")
    list_select_related = ("user",)
    date_hierarchy = "created_at"
    readonly_fields = ("user", "stars", "category", "message", "created_at", "replied_at")
    fields = ("user", "stars", "category", "message", "created_at", "status", "admin_reply", "replied_at")
    actions = ["mark_read", "mark_done"]

    def has_add_permission(self, request):
        return False  # feedback comes from users on the website

    def save_model(self, request, obj, form, change):
        if "admin_reply" in form.changed_data:
            obj.replied_at = timezone.now() if obj.admin_reply.strip() else None
            if obj.admin_reply.strip() and obj.status == Feedback.Status.NEW:
                obj.status = Feedback.Status.READ
        super().save_model(request, obj, form, change)

    @admin.display(description="Rating", ordering="rating")
    def stars(self, obj):
        return obj.stars

    @admin.display(description="Message")
    def short_message(self, obj):
        return (obj.message[:70] + "…") if len(obj.message) > 70 else obj.message

    @admin.display(description="Replied", boolean=True)
    def replied(self, obj):
        return bool(obj.admin_reply.strip())

    @admin.action(description="Mark selected as read")
    def mark_read(self, request, queryset):
        queryset.update(status=Feedback.Status.READ)

    @admin.action(description="Mark selected as done")
    def mark_done(self, request, queryset):
        queryset.update(status=Feedback.Status.DONE)
