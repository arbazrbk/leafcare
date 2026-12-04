"""
Django settings for the LeafCare project.
"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent          # backend/


def load_env_file(path: Path):
    """
    Read KEY=value lines from backend/.env into the environment (values already set win).
    Keeps passwords (for example the Gmail app password) out of the code. See .env.example.
    """
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_env_file(BASE_DIR / ".env")

# Development defaults. Set these environment variables before putting the site online.
SECRET_KEY = os.getenv("DJANGO_SECRET_KEY", "dev-only-insecure-key-change-before-deploying")
DEBUG = os.getenv("DJANGO_DEBUG", "1") == "1"
ALLOWED_HOSTS = os.getenv("DJANGO_ALLOWED_HOSTS", "127.0.0.1,localhost").split(",")

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "accounts.apps.AccountsConfig",
    "detection.apps.DetectionConfig",
    "feedback.apps.FeedbackConfig",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "leafcare.urls"
WSGI_APPLICATION = "leafcare.wsgi.application"
ASGI_APPLICATION = "leafcare.asgi.application"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [BASE_DIR / "templates"],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

# Users, scans, disease information and wrong-result reports
DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": os.getenv("DJANGO_DB_PATH", BASE_DIR / "db.sqlite3"),
    }
}
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

LANGUAGE_CODE = "en-us"
TIME_ZONE = "Asia/Karachi"     # times on the site and in the admin are Pakistan time (saved as UTC)
USE_I18N = True
USE_TZ = True

# Static files (CSS, JavaScript) live in backend/static
STATIC_URL = "static/"
STATICFILES_DIRS = [BASE_DIR / "static"]
STATIC_ROOT = BASE_DIR / "staticfiles"

# Leaf photos uploaded by users (saved with each scan)
MEDIA_URL = "media/"
MEDIA_ROOT = Path(os.getenv("DJANGO_MEDIA_ROOT", BASE_DIR / "media"))

# Accounts: the home page is public, checking a photo needs an account
LOGIN_URL = "accounts:login"
LOGIN_REDIRECT_URL = "detection:detect"     # after login: straight to checking a photo
LOGOUT_REDIRECT_URL = "detection:home"
AUTHENTICATION_BACKENDS = ["accounts.backends.UsernameOrEmailBackend"]

# Emails (password reset).
# Without settings they are only printed in the runserver terminal (nothing reaches the inbox).
# To send real emails put DJANGO_EMAIL_HOST, DJANGO_EMAIL_USER and DJANGO_EMAIL_PASSWORD in
# backend/.env (see .env.example; for Gmail use an "app password").
EXAMPLE_EMAIL_PASSWORD = "abcdefghijklmnop"      # the placeholder in .env.example
_email_password = os.getenv("DJANGO_EMAIL_PASSWORD", "").replace(" ", "")  # Gmail shows it in 4 groups
if (os.getenv("DJANGO_EMAIL_HOST") and os.getenv("DJANGO_EMAIL_USER")
        and _email_password and _email_password != EXAMPLE_EMAIL_PASSWORD):
    EMAIL_BACKEND = "django.core.mail.backends.smtp.EmailBackend"
    EMAIL_HOST = os.getenv("DJANGO_EMAIL_HOST")
    EMAIL_PORT = int(os.getenv("DJANGO_EMAIL_PORT", "587"))
    EMAIL_HOST_USER = os.getenv("DJANGO_EMAIL_USER")
    EMAIL_HOST_PASSWORD = _email_password
    EMAIL_USE_TLS = True
    EMAIL_TIMEOUT = 20
    DEFAULT_FROM_EMAIL = os.getenv("DJANGO_EMAIL_FROM", f"LeafCare <{EMAIL_HOST_USER}>")
else:   # no email account (or no app password yet): print the email in the terminal
    EMAIL_BACKEND = "accounts.email.ReadableConsoleEmailBackend"
    DEFAULT_FROM_EMAIL = os.getenv("DJANGO_EMAIL_FROM", "LeafCare <no-reply@leafcare.local>")
PASSWORD_RESET_TIMEOUT = 60 * 60 * 24      # reset link works for 1 day
AUTH_PASSWORD_VALIDATORS = [
    {"NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator"},
    {"NAME": "django.contrib.auth.password_validation.MinimumLengthValidator", "OPTIONS": {"min_length": 8}},
    {"NAME": "django.contrib.auth.password_validation.CommonPasswordValidator"},
    {"NAME": "django.contrib.auth.password_validation.NumericPasswordValidator"},
]

LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "handlers": {"console": {"class": "logging.StreamHandler"}},
    "loggers": {"detection": {"handlers": ["console"], "level": "INFO"}},
}

# ---------------------------------------------------------------------------
# LeafCare settings: the 3 CNN models and the LLM
# ---------------------------------------------------------------------------
LEAFCARE = {
    # Trained Keras models from Colab go here (see ml_models/README.md)
    "MODELS_DIR": BASE_DIR / "ml_models",

    # Every model gets a 224x224 RGB image with values 0-255.
    # Rescaling / preprocess_input must be INSIDE the model.
    "IMG_SIZE": (224, 224),
    "MAX_UPLOAD_MB": 10,

    # Decision limits
    "LEAF_THRESHOLD": 0.5,        # p(leaf) at or above this -> it is a leaf
    "UNHEALTHY_THRESHOLD": 0.5,   # p(diseased) at or above this -> check the disease
    "TOP_K": 3,                   # disease guesses sent to the page

    # file      : saved Keras model in MODELS_DIR
    # classes   : JSON list of class names in the order the model outputs them
    # positive  : the class the yes/no models are asked about
    "STAGES": {
        "leaf": {
            "file": "leaf_detector.keras",
            "classes": "leaf_detector_classes.json",
            "default_classes": ["leaf", "not_leaf"],
            "positive": "leaf",
        },
        "health": {
            "file": "health_classifier.keras",
            "classes": "health_classifier_classes.json",
            # folder names of the Stage 2 data (Workflow: "healthy" / "diseased")
            "default_classes": ["diseased", "healthy"],
            "positive": "diseased",
        },
        "disease": {
            "file": "disease_classifier.keras",
            "classes": "disease_classifier_classes.json",
            # Used in demo mode until the real class list is saved.
            # Same names as training/prepare_data.py makes (37 classes).
            "default_classes": [
                "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust",
                "Cherry___Powdery_mildew", "Citrus___Canker", "Citrus___Huanglongbing",
                "Corn___Cercospora_leaf_spot", "Corn___Common_rust", "Corn___Northern_Leaf_Blight",
                "General___Anthracnose", "Grape___Black_rot", "Grape___Esca_(Black_Measles)",
                "Grape___Leaf_blight", "Peach___Bacterial_spot", "Pepper_bell___Bacterial_spot",
                "Potato___Early_blight", "Potato___Late_blight", "Rice___Bacterial_blight",
                "Rice___Blast", "Rice___Brown_spot", "Rice___Tungro", "Soybean___Bacterial_blight",
                "Soybean___Cercospora_leaf_blight", "Soybean___Frogeye_leaf_spot",
                "Soybean___Potassium_deficiency", "Soybean___Rust", "Squash___Powdery_mildew",
                "Strawberry___Leaf_scorch", "Tomato___Bacterial_spot", "Tomato___Early_blight",
                "Tomato___Late_blight", "Tomato___Leaf_Mold", "Tomato___Septoria_leaf_spot",
                "Tomato___Spider_mites", "Tomato___Target_Spot",
                "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus",
            ],
            "positive": None,
        },
    },

    # Open-source LLM run locally with Ollama (https://ollama.com)
    #   ollama pull llama3.2:3b
    "OLLAMA_URL": os.getenv("OLLAMA_URL", "http://localhost:11434"),
    "OLLAMA_MODEL": os.getenv("OLLAMA_MODEL", "llama3.2:3b"),
    "LLM_TIMEOUT_SECONDS": 120,
}
