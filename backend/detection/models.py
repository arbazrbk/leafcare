"""
Database tables

    Disease            information shown for each class (editable in the admin panel)
    Scan               one checked photo: who, the photo, and what the 3 CNNs said
    WrongResultReport  "Result looks wrong?" from a user, for the group to review
"""
from django.conf import settings
from django.db import models
from django.urls import reverse


def lines(text: str) -> list[str]:
    """Admin writes one item per line; the website gets a list."""
    return [line.strip() for line in (text or "").splitlines() if line.strip()]


class DiseaseQuerySet(models.QuerySet):
    def shown(self):
        """Entries the admin has not hidden."""
        return self.filter(is_active=True)

    def diseases(self):
        """Shown entries that are real diseases (not the 'healthy' ones)."""
        return self.shown().filter(healthy=False)

    def crop_names(self) -> list[str]:
        return sorted(set(self.values_list("crop", flat=True)))

    def crop_name_for(self, crop_key: str) -> str:
        """'Pepper_bell' -> 'Pepper (bell)'"""
        name = self.filter(label__startswith=f"{crop_key}___").values_list("crop", flat=True).first()
        return name or crop_key.replace("_", " ")


class Disease(models.Model):
    label = models.CharField(
        max_length=100, unique=True,
        help_text="Class name exactly as the CNN outputs it, e.g. Tomato___Early_blight",
    )
    name = models.CharField(max_length=100)
    crop = models.CharField(max_length=50)
    scientific_name = models.CharField(max_length=150, blank=True)
    healthy = models.BooleanField(default=False, help_text="Tick for 'healthy' entries (not a disease)")
    short = models.CharField("short description", max_length=255, blank=True)
    cause = models.TextField(blank=True)
    symptoms = models.TextField(blank=True, help_text="One item per line")
    organic_treatment = models.TextField(blank=True, help_text="One item per line")
    chemical_treatment = models.TextField(blank=True, help_text="One item per line")
    prevention = models.TextField(blank=True, help_text="One item per line")
    is_active = models.BooleanField("show on website", default=True)
    updated_at = models.DateTimeField(auto_now=True)

    objects = DiseaseQuerySet.as_manager()

    class Meta:
        ordering = ["crop", "name"]

    def __str__(self):
        return f"{self.name} ({self.crop})"

    def get_absolute_url(self) -> str:
        return reverse("detection:disease_detail", args=[self.label])

    # Lists for the templates (admin writes one item per line)
    @property
    def symptom_list(self):
        return lines(self.symptoms)

    @property
    def organic_list(self):
        return lines(self.organic_treatment)

    @property
    def chemical_list(self):
        return lines(self.chemical_treatment)

    @property
    def prevention_list(self):
        return lines(self.prevention)

    @property
    def crop_key(self) -> str:
        """First part of the label ("Pepper_bell"), used by the model's crop filter."""
        return self.label.split("___")[0]

    def to_dict(self) -> dict:
        """Same shape the website's JavaScript uses."""
        return {
            "label": self.label,
            "name": self.name,
            "crop": self.crop,
            "crop_key": self.crop_key,
            "scientific": self.scientific_name,
            "healthy": self.healthy,
            "short": self.short,
            "cause": self.cause,
            "symptoms": self.symptom_list,
            "treatment": {"organic": self.organic_list, "chemical": self.chemical_list},
            "prevention": self.prevention_list,
        }

    @classmethod
    def website_data(cls) -> dict:
        return {d.label: d.to_dict() for d in cls.objects.shown()}


class ScanQuerySet(models.QuerySet):
    def visible(self):
        return self.filter(hidden_by_user=False)


class Scan(models.Model):
    class Status(models.TextChoices):
        NOT_LEAF = "not_leaf", "Not a leaf"
        HEALTHY = "healthy", "Healthy"
        DISEASED = "diseased", "Diseased"

    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="scans")
    image = models.ImageField(upload_to="scans/%Y/%m/")
    crop = models.CharField(max_length=50, blank=True, help_text="Crop the user picked (optional)")
    status = models.CharField(max_length=10, choices=Status.choices)
    label = models.CharField(max_length=100, blank=True, help_text="Top disease the model found")
    confidence = models.FloatField(help_text="Confidence of the final answer, 0 to 1")
    result = models.JSONField(help_text="Full answer of the 3 CNNs")
    heatmap = models.ImageField(
        upload_to="heatmaps/%Y/%m/", blank=True,
        help_text="Where the disease model looked (Grad-CAM), drawn over the photo",
    )
    demo = models.BooleanField(default=False, help_text="Answer came from demo mode (model not trained yet)")
    hidden_by_user = models.BooleanField(default=False, help_text="User cleared it from their history")
    previous = models.ForeignKey(
        "self", null=True, blank=True, on_delete=models.SET_NULL, related_name="followups",
        help_text="Second photo of the same plant: the result is based on this scan's photo and the earlier one",
    )
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)

    objects = ScanQuerySet.as_manager()

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"Scan #{self.pk} by {self.user} – {self.get_status_display()}"

    def get_absolute_url(self) -> str:
        return reverse("detection:scan_detail", args=[self.pk])

    @property
    def heatmap_is_demo(self) -> bool:
        """The heatmap came from the demo colour rule, not from the trained disease model."""
        return self.result.get("steps", {}).get("disease", {}).get("demo", False)

    @property
    def photo_count(self) -> int:
        return 2 if self.previous_id else 1

    @classmethod
    def summary_of(cls, result: dict) -> dict:
        """status, label and confidence from the pipeline's answer."""
        status = result["status"]
        steps = result.get("steps", {})
        if status == cls.Status.DISEASED and result.get("predictions"):
            best = result["predictions"][0]
            return {"status": status, "label": best["label"], "confidence": best["confidence"]}
        if status == cls.Status.HEALTHY:
            return {"status": status, "label": "", "confidence": steps["health"]["confidence"]}
        return {"status": status, "label": "", "confidence": steps.get("leaf", {}).get("confidence", 0.0)}


class WrongResultReport(models.Model):
    class Status(models.TextChoices):
        NEW = "new", "New"
        CONFIRMED = "confirmed", "Model was wrong"
        REJECTED = "rejected", "Model was right"

    scan = models.OneToOneField(Scan, on_delete=models.CASCADE, related_name="report")
    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="reports")
    correct_label = models.CharField(
        max_length=100, blank=True,
        help_text="What the user thinks it really is (optional)",
    )
    comment = models.TextField(blank=True, max_length=1000)
    status = models.CharField(max_length=10, choices=Status.choices, default=Status.NEW)
    admin_note = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
        verbose_name = "wrong result report"

    def __str__(self):
        return f"Report on scan #{self.scan_id}"
