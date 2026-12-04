from django import forms
from django.conf import settings

from .models import Disease, WrongResultReport
from .services.images import LeafImage


class FirstErrorMixin:
    def first_error(self) -> str:
        for errors in self.errors.values():
            return errors[0]
        return "Invalid request."


class PredictForm(FirstErrorMixin, forms.Form):
    """Checks the uploaded leaf photo before it reaches the models."""

    image = forms.ImageField(
        error_messages={
            "required": "Please send a leaf photo in the 'image' field.",
            "invalid_image": "This file is not a photo we can open. Please use JPG or PNG.",
        }
    )
    crop = forms.CharField(required=False, max_length=50)
    # id of the user's earlier scan when this is a second photo of the same plant
    second_of = forms.IntegerField(required=False, min_value=1)

    def clean_image(self) -> LeafImage:
        upload = self.cleaned_data["image"]
        max_mb = settings.LEAFCARE["MAX_UPLOAD_MB"]
        if upload.size > max_mb * 1024 * 1024:
            raise forms.ValidationError(f"Photo is too big. Please use a photo under {max_mb} MB.")
        try:
            return LeafImage.from_upload(upload)
        except OSError:
            raise forms.ValidationError(self.fields["image"].error_messages["invalid_image"])

    def clean_crop(self) -> str:
        return self.cleaned_data["crop"].strip()


class ReportForm(forms.ModelForm):
    """'Result looks wrong?' on the scan's result page."""

    OTHER_ANSWERS = [
        ("", "I don't know"),
        ("healthy", "The leaf is healthy"),
        ("not_leaf", "It is not a leaf"),
        ("other", "A disease that is not in the list"),
    ]

    correct_label = forms.ChoiceField(label="What is it really?", required=False)

    class Meta:
        model = WrongResultReport
        fields = ("correct_label", "comment")
        labels = {"comment": "Comment"}
        widgets = {
            "comment": forms.Textarea(attrs={
                "class": "input", "rows": 3, "maxlength": 1000,
                "placeholder": "For example: my agriculture officer said it is leaf mold",
            }),
        }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        by_crop: dict[str, list] = {}
        for d in Disease.objects.diseases().order_by("crop", "name"):
            by_crop.setdefault(d.crop, []).append((d.label, d.name))
        self.fields["correct_label"].choices = self.OTHER_ANSWERS + list(by_crop.items())
        self.fields["correct_label"].widget.attrs["class"] = "select"

    def clean_comment(self) -> str:
        return self.cleaned_data["comment"].strip()
