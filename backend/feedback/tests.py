"""Run with:  python manage.py test feedback"""
from django.contrib.auth import get_user_model
from django.test import TestCase
from django.urls import reverse

from .models import Feedback

User = get_user_model()
URL = reverse("feedback:index")


class FeedbackTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user("ali", "ali@example.com", "green-leaf-2024")
        self.client.force_login(self.user)

    def test_needs_login(self):
        self.client.logout()
        resp = self.client.get(URL)
        self.assertRedirects(resp, f"{reverse('accounts:login')}?next={URL}")

    def test_page_opens(self):
        resp = self.client.get(URL)
        self.assertContains(resp, "Send us feedback")
        self.assertContains(resp, 'class="star-rating"')
        self.assertContains(resp, "You have not sent any feedback yet.")

    def test_send_feedback(self):
        resp = self.client.post(URL, {"rating": "4", "category": "suggestion", "message": "  Please add mango  "},
                                follow=True)
        self.assertContains(resp, "Thank you for your feedback!")
        fb = Feedback.objects.get()
        self.assertEqual((fb.user, fb.rating, fb.message, fb.status), (self.user, 4, "Please add mango", "new"))
        self.assertContains(resp, "Please add mango")
        self.assertContains(resp, "★★★★☆")

    def test_rating_and_message_are_required(self):
        resp = self.client.post(URL, {"category": "other", "message": "hi"})
        self.assertContains(resp, "Please choose 1 to 5 stars.")
        self.assertContains(resp, "at least 5 letters")
        self.assertFalse(Feedback.objects.exists())

    def test_rating_must_be_1_to_5(self):
        self.client.post(URL, {"rating": "9", "category": "other", "message": "Nice app"})
        self.assertFalse(Feedback.objects.exists())

    def test_user_sees_only_own_feedback_and_admin_reply(self):
        other = User.objects.create_user("sara", "sara@example.com", "green-leaf-2024")
        Feedback.objects.create(user=other, rating=1, message="Secret from sara")
        Feedback.objects.create(user=self.user, rating=5, message="Great", admin_reply="Thanks Ali!")
        resp = self.client.get(URL)
        self.assertNotContains(resp, "Secret from sara")
        self.assertContains(resp, "Thanks Ali!")

    def test_admin_reply_sets_time_and_status(self):
        fb = Feedback.objects.create(user=self.user, rating=3, message="Slow on my phone")
        boss = User.objects.create_superuser("boss", "boss@example.com", "green-leaf-2024")
        self.client.force_login(boss)
        self.assertEqual(self.client.get(reverse("admin:feedback_feedback_changelist")).status_code, 200)
        resp = self.client.post(reverse("admin:feedback_feedback_change", args=[fb.pk]),
                                {"status": "new", "admin_reply": "We are working on it"})
        self.assertEqual(resp.status_code, 302)
        fb.refresh_from_db()
        self.assertEqual(fb.status, "read")
        self.assertIsNotNone(fb.replied_at)
