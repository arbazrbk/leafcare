"""
Email backend used while developing (no email account set up).

Django's own console backend prints the raw email, where long lines are cut with "="
(quoted-printable), so the password reset link cannot be copied. This one prints the
text as it is, so the link can be opened straight from the runserver terminal.
"""
from django.core.mail.backends.console import EmailBackend


class ReadableConsoleEmailBackend(EmailBackend):
    LINE = "-" * 72

    def write_message(self, message):
        self.stream.write(
            f"{self.LINE}\n"
            f"EMAIL (not sent - put the Gmail address + app password in backend/.env and restart)\n"
            f"To:      {', '.join(message.recipients())}\n"
            f"Subject: {message.subject}\n\n"
            f"{message.body}\n"
            f"{self.LINE}\n"
        )
