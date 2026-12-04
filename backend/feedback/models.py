from django.conf import settings
from django.core.validators import MaxValueValidator, MinValueValidator
from django.db import models


class Feedback(models.Model):
    """What a user thinks about LeafCare (the website, the results, ideas)."""

    class Category(models.TextChoices):
        SUGGESTION = "suggestion", "Idea / suggestion"
        PROBLEM = "problem", "Something is not working"
        RESULTS = "results", "About the results"
        PRAISE = "praise", "I like it"
        OTHER = "other", "Other"

    class Status(models.TextChoices):
        NEW = "new", "New"
        READ = "read", "Read"
        DONE = "done", "Done"

    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="feedback")
    rating = models.PositiveSmallIntegerField(validators=[MinValueValidator(1), MaxValueValidator(5)])
    category = models.CharField(max_length=12, choices=Category.choices, default=Category.SUGGESTION)
    message = models.TextField(max_length=2000)
    status = models.CharField(max_length=6, choices=Status.choices, default=Status.NEW)
    admin_reply = models.TextField(blank=True, help_text="The user sees this reply on their feedback page")
    created_at = models.DateTimeField(auto_now_add=True)
    replied_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-created_at"]
        verbose_name_plural = "feedback"

    def __str__(self):
        return f"{self.get_category_display()} from {self.user} ({self.rating}/5)"

    @property
    def stars(self) -> str:
        return "★" * self.rating + "☆" * (5 - self.rating)
