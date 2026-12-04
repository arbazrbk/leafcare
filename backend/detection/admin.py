from django.contrib import admin
from django.utils.html import format_html

from .models import Disease, Scan, WrongResultReport


class ThumbnailMixin:
    """Small picture of the scanned leaf in the admin lists."""

    @staticmethod
    def thumb_html(scan, size=56):
        if not scan or not scan.image:
            return "–"
        return format_html(
            '<img src="{}" style="width:{}px;height:{}px;object-fit:cover;border-radius:6px">',
            scan.image.url, size, size,
        )


@admin.register(Disease)
class DiseaseAdmin(admin.ModelAdmin):
    list_display = ("name", "crop", "label", "healthy", "is_active", "updated_at")
    list_filter = ("crop", "healthy", "is_active")
    list_editable = ("is_active",)
    search_fields = ("name", "crop", "label", "scientific_name")
    fieldsets = (
        (None, {"fields": ("label", "name", "crop", "scientific_name", "healthy", "is_active")}),
        ("Shown on the result card", {
            "description": "Write one item per line in the list boxes.",
            "fields": ("short", "cause", "symptoms", "organic_treatment", "chemical_treatment", "prevention"),
        }),
    )


class ReportInline(admin.StackedInline):
    model = WrongResultReport
    extra = 0
    fields = ("correct_label", "comment", "status", "admin_note", "created_at")
    readonly_fields = ("correct_label", "comment", "created_at")


@admin.register(Scan)
class ScanAdmin(ThumbnailMixin, admin.ModelAdmin):
    list_display = ("id", "thumbnail", "user", "disease_name", "confidence_pct", "has_report", "created_at")
    list_display_links = ("id", "thumbnail")
    list_filter = ("status", "demo", "crop", "hidden_by_user", "created_at")
    search_fields = ("user__username", "user__email", "label", "crop")
    date_hierarchy = "created_at"
    list_select_related = ("user", "report")
    readonly_fields = ("photo", "heatmap_picture", "user", "crop", "status", "label", "confidence", "demo",
                       "previous", "result", "created_at")
    fields = ("photo", "heatmap_picture", "user", "crop", "status", "label", "confidence", "demo",
              "previous", "hidden_by_user", "result", "created_at")
    inlines = [ReportInline]

    def has_add_permission(self, request):
        return False  # scans are made by the website

    @admin.display(description="Photo")
    def thumbnail(self, scan):
        return self.thumb_html(scan)

    @admin.display(description="Photo")
    def photo(self, scan):
        return self.thumb_html(scan, size=280)

    @admin.display(description="Where the model looked")
    def heatmap_picture(self, scan):
        if not scan.heatmap:
            return "–"
        note = " (demo: colour rule)" if scan.heatmap_is_demo else ""
        return format_html('<img src="{}" style="width:280px;border-radius:6px"><br><small>Grad-CAM{}</small>',
                           scan.heatmap.url, note)

    @admin.display(description="Result", ordering="label")
    def disease_name(self, scan):
        if scan.status != Scan.Status.DISEASED:
            return scan.get_status_display()
        return scan.label.replace("___", " – ").replace("_", " ")

    @admin.display(description="Confidence", ordering="confidence")
    def confidence_pct(self, scan):
        return f"{scan.confidence:.0%}"

    @admin.display(description="Reported", boolean=True)
    def has_report(self, scan):
        return hasattr(scan, "report")


@admin.register(WrongResultReport)
class WrongResultReportAdmin(ThumbnailMixin, admin.ModelAdmin):
    list_display = ("id", "thumbnail", "user", "model_said", "correct_label", "short_comment",
                    "status", "created_at")
    list_display_links = ("id", "thumbnail")
    list_editable = ("status",)
    list_filter = ("status", "created_at")
    search_fields = ("user__username", "comment", "correct_label", "scan__label")
    list_select_related = ("user", "scan")
    readonly_fields = ("photo", "scan", "user", "model_said", "correct_label", "comment", "created_at")
    fields = ("photo", "scan", "user", "model_said", "correct_label", "comment", "status",
              "admin_note", "created_at")
    actions = ["mark_confirmed", "mark_rejected"]

    def has_add_permission(self, request):
        return False  # reports come from users on the website

    @admin.display(description="Photo")
    def thumbnail(self, report):
        return self.thumb_html(report.scan)

    @admin.display(description="Photo")
    def photo(self, report):
        return self.thumb_html(report.scan, size=280)

    @admin.display(description="Model said")
    def model_said(self, report):
        scan = report.scan
        if scan.status != Scan.Status.DISEASED:
            return scan.get_status_display()
        return f"{scan.label} ({scan.confidence:.0%})"

    @admin.display(description="Comment")
    def short_comment(self, report):
        return (report.comment[:60] + "…") if len(report.comment) > 60 else report.comment

    @admin.action(description="Mark selected: model was wrong")
    def mark_confirmed(self, request, queryset):
        queryset.update(status=WrongResultReport.Status.CONFIRMED)

    @admin.action(description="Mark selected: model was right")
    def mark_rejected(self, request, queryset):
        queryset.update(status=WrongResultReport.Status.REJECTED)
