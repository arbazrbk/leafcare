from django import forms

from .models import Feedback


class FeedbackForm(forms.ModelForm):
    rating = forms.TypedChoiceField(
        choices=[(i, str(i)) for i in range(5, 0, -1)],   # 5 first: CSS shows the stars right-to-left
        coerce=int, widget=forms.RadioSelect,
        error_messages={"required": "Please choose 1 to 5 stars."},
    )

    class Meta:
        model = Feedback
        fields = ("rating", "category", "message")
        labels = {"category": "What is it about?", "message": "Your feedback"}
        widgets = {
            "category": forms.Select(attrs={"class": "select"}),
            "message": forms.Textarea(attrs={
                "class": "input", "rows": 5, "maxlength": 2000,
                "placeholder": "Tell us what you liked, what was hard, or what we should add…",
            }),
        }
        error_messages = {"message": {"required": "Please write a few words."}}

    def clean_message(self) -> str:
        message = self.cleaned_data["message"].strip()
        if len(message) < 5:
            raise forms.ValidationError("Please write a little more (at least 5 letters).")
        return message
