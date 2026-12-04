"""Run with:  python manage.py test accounts"""
from django.contrib.auth import get_user_model
from django.test import TestCase
from django.urls import reverse

User = get_user_model()
PASSWORD = "green-leaf-2024"


class SignUpTests(TestCase):
    def signup(self, **overrides):
        data = {"username": "ali", "email": "Ali@Example.com", "password1": PASSWORD, "password2": PASSWORD}
        return self.client.post(reverse("accounts:signup"), {**data, **overrides})

    def test_signup_page_opens(self):
        resp = self.client.get(reverse("accounts:signup"))
        self.assertContains(resp, "Create your account")
        self.assertContains(resp, 'name="email"')

    def test_signup_makes_account_and_logs_in(self):
        resp = self.signup()
        self.assertRedirects(resp, reverse("detection:detect"))
        user = User.objects.get(username="ali")
        self.assertEqual(user.email, "ali@example.com")
        self.assertEqual(int(self.client.session["_auth_user_id"]), user.pk)
        # still logged in on the next page
        self.assertContains(self.client.get(reverse("detection:home")), "Log out")

    def test_signup_goes_back_to_next(self):
        resp = self.signup(next="/history/")
        self.assertRedirects(resp, "/history/")

    def test_signup_ignores_next_to_other_sites(self):
        resp = self.signup(next="https://evil.example.com/")
        self.assertRedirects(resp, reverse("detection:detect"))

    def test_email_is_required_and_unique(self):
        self.assertContains(self.signup(email=""), "This field is required")
        self.signup()
        self.client.logout()
        resp = self.signup(username="ali2", email="ALI@example.com")
        self.assertContains(resp, "already exists")
        self.assertEqual(User.objects.count(), 1)

    def test_passwords_must_match(self):
        self.assertContains(self.signup(password2="something-else-1"), "didn")
        self.assertFalse(User.objects.exists())


class LoginTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user("sara", "sara@example.com", PASSWORD)

    def test_login_with_username(self):
        resp = self.client.post(reverse("accounts:login"), {"username": "sara", "password": PASSWORD})
        self.assertRedirects(resp, reverse("detection:detect"))

    def test_login_with_email(self):
        resp = self.client.post(reverse("accounts:login"), {"username": "SARA@example.com", "password": PASSWORD})
        self.assertRedirects(resp, reverse("detection:detect"))

    def test_wrong_password(self):
        resp = self.client.post(reverse("accounts:login"), {"username": "sara", "password": "nope"})
        self.assertContains(resp, "not correct")
        self.assertNotIn("_auth_user_id", self.client.session)

    def test_logout_needs_post(self):
        self.client.force_login(self.user)
        self.assertEqual(self.client.get(reverse("accounts:logout")).status_code, 405)
        resp = self.client.post(reverse("accounts:logout"))
        self.assertRedirects(resp, reverse("detection:home"))
        self.assertNotIn("_auth_user_id", self.client.session)

    def test_logged_in_user_skips_login_page(self):
        self.client.force_login(self.user)
        self.assertRedirects(self.client.get(reverse("accounts:login")), reverse("detection:detect"))


class ProfileTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user("sara", "sara@example.com", PASSWORD)
        self.client.force_login(self.user)

    def test_profile_needs_login(self):
        self.client.logout()
        url = reverse("accounts:profile")
        self.assertRedirects(self.client.get(url), f"{reverse('accounts:login')}?next={url}")

    def test_profile_page_and_update(self):
        resp = self.client.get(reverse("accounts:profile"))
        self.assertContains(resp, "photos checked")
        resp = self.client.post(reverse("accounts:profile"), {"username": "sara_k", "email": "New@Example.com"},
                                follow=True)
        self.assertContains(resp, "Your profile is saved.")
        self.user.refresh_from_db()
        self.assertEqual((self.user.username, self.user.email), ("sara_k", "new@example.com"))

    def test_cannot_take_someone_elses_email(self):
        User.objects.create_user("ali", "ali@example.com", PASSWORD)
        resp = self.client.post(reverse("accounts:profile"), {"username": "sara", "email": "ALI@example.com"})
        self.assertContains(resp, "Another account already uses this email.")
        # keeping your own email is fine
        resp = self.client.post(reverse("accounts:profile"), {"username": "sara", "email": "sara@example.com"})
        self.assertRedirects(resp, reverse("accounts:profile"))

    def test_change_password(self):
        resp = self.client.post(reverse("accounts:password_change"), {
            "old_password": PASSWORD, "new_password1": "brown-spot-777", "new_password2": "brown-spot-777"})
        self.assertRedirects(resp, reverse("accounts:profile"))
        self.user.refresh_from_db()
        self.assertTrue(self.user.check_password("brown-spot-777"))
        # still logged in after changing it
        self.assertEqual(self.client.get(reverse("accounts:profile")).status_code, 200)

    def test_delete_account_needs_the_password(self):
        resp = self.client.post(reverse("accounts:delete_account"), {"password": "wrong"})
        self.assertContains(resp, "This password is not correct.")
        self.assertTrue(User.objects.filter(pk=self.user.pk).exists())

        resp = self.client.post(reverse("accounts:delete_account"), {"password": PASSWORD})
        self.assertRedirects(resp, reverse("detection:home"))
        self.assertFalse(User.objects.filter(pk=self.user.pk).exists())
        self.assertNotIn("_auth_user_id", self.client.session)


class PasswordResetTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user("sara", "sara@example.com", PASSWORD)

    def test_login_page_links_to_reset(self):
        self.assertContains(self.client.get(reverse("accounts:login")), reverse("accounts:password_reset"))

    def test_full_reset_flow(self):
        from django.core import mail

        resp = self.client.post(reverse("accounts:password_reset"), {"email": "SARA@example.com"})
        self.assertRedirects(resp, reverse("accounts:password_reset_done"))
        self.assertEqual(len(mail.outbox), 1)
        email = mail.outbox[0]
        self.assertEqual(email.to, ["sara@example.com"])
        self.assertIn("LeafCare", email.subject)

        link = next(line for line in email.body.splitlines() if "/accounts/reset/" in line)
        path = link.split("testserver", 1)[1]
        resp = self.client.get(path, follow=True)          # Django swaps the token for a session key
        self.assertContains(resp, "Choose a new password")
        resp = self.client.post(resp.redirect_chain[-1][0],
                                {"new_password1": "brown-spot-777", "new_password2": "brown-spot-777"})
        self.assertRedirects(resp, reverse("accounts:password_reset_complete"))
        self.user.refresh_from_db()
        self.assertTrue(self.user.check_password("brown-spot-777"))

        # the link works only once
        self.assertContains(self.client.get(path, follow=True), "This link does not work")

    def test_email_has_a_designed_html_version_with_the_link(self):
        from django.core import mail

        self.client.post(reverse("accounts:password_reset"), {"email": "sara@example.com"})
        email = mail.outbox[0]
        link = next(line for line in email.body.splitlines() if "/accounts/reset/" in line).strip()
        html, mimetype = email.alternatives[0]
        self.assertEqual(mimetype, "text/html")
        self.assertIn(f'href="{link}"', html)           # the button opens the same link
        self.assertIn("Reset password", html)
        self.assertIn("sara", html)

    def test_unknown_email_sends_nothing_but_looks_the_same(self):
        from django.core import mail

        resp = self.client.post(reverse("accounts:password_reset"), {"email": "nobody@example.com"})
        self.assertRedirects(resp, reverse("accounts:password_reset_done"))
        self.assertEqual(len(mail.outbox), 0)


class EmailSetupTests(TestCase):
    """Without an email account the reset email is printed, with the link in one piece."""

    def test_console_email_keeps_the_link_whole(self):
        import io
        from django.core.mail import send_mail
        from .email import ReadableConsoleEmailBackend

        link = "http://127.0.0.1:8000/accounts/reset/MQ/" + "x" * 90 + "/"
        stream = io.StringIO()
        send_mail("Choose a new LeafCare password", f"Open this link:\n\n{link}\n", None, ["sara@example.com"],
                  connection=ReadableConsoleEmailBackend(stream=stream))
        printed = stream.getvalue()
        self.assertIn(link, printed.splitlines())
        self.assertIn("To:      sara@example.com", printed)
        self.assertNotIn("quoted-printable", printed)

    def test_env_file_is_read(self):
        import os
        import tempfile
        from pathlib import Path
        from leafcare.settings import load_env_file

        with tempfile.TemporaryDirectory() as folder:
            env = Path(folder) / ".env"
            env.write_text("# comment\nLEAFCARE_TEST_A=one\nLEAFCARE_TEST_B = 'two words'\nnot a setting\n",
                           encoding="utf-8")
            try:
                load_env_file(env)
                self.assertEqual((os.environ["LEAFCARE_TEST_A"], os.environ["LEAFCARE_TEST_B"]), ("one", "two words"))
            finally:
                os.environ.pop("LEAFCARE_TEST_A", None)
                os.environ.pop("LEAFCARE_TEST_B", None)
        load_env_file(Path(folder) / "missing.env")      # no file: nothing happens

    def test_sent_page_explains_where_the_email_is(self):
        from django.test import override_settings

        url = reverse("accounts:password_reset_done")
        self.assertNotContains(self.client.get(url), "Developer note")       # real email account
        with override_settings(DEBUG=True, EMAIL_BACKEND="accounts.email.ReadableConsoleEmailBackend"):
            self.assertContains(self.client.get(url), "Developer note")


class FailingEmailBackend:
    """Stands in for Gmail refusing the app password."""

    def __init__(self, *args, **kwargs):
        pass

    def send_messages(self, messages):
        import smtplib
        raise smtplib.SMTPAuthenticationError(535, b"Username and Password not accepted")


class EmailLogTests(TestCase):
    """Every email is written into the EmailLog table, and the admin can see and send them."""

    def setUp(self):
        from .models import EmailLog
        self.EmailLog = EmailLog
        self.user = User.objects.create_user("sara", "sara@example.com", PASSWORD)
        self.admin = User.objects.create_superuser("boss", "boss@example.com", PASSWORD)

    def test_forgot_password_is_logged(self):
        self.client.post(reverse("accounts:password_reset"), {"email": "sara@example.com"})
        log = self.EmailLog.objects.get()
        self.assertEqual((log.kind, log.to, log.user, log.sent_by), ("password_reset", "sara@example.com", self.user, None))
        self.assertEqual(log.subject, "Reset your LeafCare password")

    def test_unknown_email_is_not_logged(self):
        self.client.post(reverse("accounts:password_reset"), {"email": "nobody@example.com"})
        self.assertFalse(self.EmailLog.objects.exists())

    def test_failed_email_is_logged_but_the_page_looks_the_same(self):
        from django.test import override_settings

        with override_settings(EMAIL_BACKEND="accounts.tests.FailingEmailBackend"):
            resp = self.client.post(reverse("accounts:password_reset"), {"email": "sara@example.com"})
        self.assertRedirects(resp, reverse("accounts:password_reset_done"))
        log = self.EmailLog.objects.get()
        self.assertEqual(log.status, "failed")
        self.assertIn("Username and Password not accepted", log.error)

    def test_admin_action_sends_reset_email(self):
        from django.core import mail

        self.client.force_login(self.admin)
        resp = self.client.post(reverse("admin:auth_user_changelist"),
                                {"action": "send_password_reset", "_selected_action": [self.user.pk]}, follow=True)
        self.assertContains(resp, "sara")
        self.assertEqual(mail.outbox[0].to, ["sara@example.com"])
        self.assertIn("/accounts/reset/", mail.outbox[0].body)
        log = self.EmailLog.objects.get()
        self.assertEqual((log.kind, log.user, log.sent_by), ("admin_reset", self.user, self.admin))

    def test_admin_action_skips_users_without_email(self):
        from django.core import mail

        nomail = User.objects.create_user("ali", "", PASSWORD)
        self.client.force_login(self.admin)
        resp = self.client.post(reverse("admin:auth_user_changelist"),
                                {"action": "send_password_reset", "_selected_action": [nomail.pk]}, follow=True)
        self.assertContains(resp, "Skipped")
        self.assertEqual(len(mail.outbox), 0)

    def test_email_log_page_and_test_email(self):
        from django.core import mail

        self.client.force_login(self.admin)
        page = self.client.get(reverse("admin:accounts_emaillog_changelist"))
        self.assertContains(page, "Email setup")
        self.assertContains(page, "Send test")

        resp = self.client.post(reverse("admin:accounts_emaillog_send_test"), {"to": "boss@example.com"}, follow=True)
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(mail.outbox[0].subject, "LeafCare test email")
        log = self.EmailLog.objects.get()
        self.assertEqual((log.kind, log.sent_by), ("test", self.admin))
        self.assertContains(self.client.get(reverse("admin:accounts_emaillog_change", args=[log.pk])), "boss@example.com")

    def test_only_staff_can_send_test_email(self):
        self.client.force_login(self.user)
        self.client.post(reverse("admin:accounts_emaillog_send_test"), {"to": "x@example.com"})
        self.assertFalse(self.EmailLog.objects.exists())
