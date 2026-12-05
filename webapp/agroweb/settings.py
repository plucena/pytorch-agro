"""Settings for the pytorch-agro web app (plans/WEBAPP.md).

A local, single-user app: no authentication, no admin. Paths come from environment variables,
with defaults that point into this repository.
"""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent  # webapp/
REPO_DIR = BASE_DIR.parent


def _path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default


# --- project paths (override with environment variables)
DATA_DIR = _path("AGRO_DATA_DIR", REPO_DIR / "data" / "synthetic" / "v0.2" / "reference")
MODEL_DIR = _path("AGRO_MODEL_DIR", REPO_DIR / "models" / "hybrid_v1")
PROCESSOR_CONFIG = _path("AGRO_PROCESSOR_CONFIG", REPO_DIR / "configs" / "processor.yaml")
DATA_CONFIG = _path("AGRO_DATA_CONFIG", REPO_DIR / "configs" / "data.yaml")
FINAL_REPORT_MARKER = _path("AGRO_FINAL_MARKER", REPO_DIR / "runs" / "final" / "v0.2" / "SCORED_ONCE.json")
APP_SPLITS = ("test", "test_ood")  # the app's whole data scope

# --- Django
# Local-only app; the default key is for development. Set DJANGO_SECRET_KEY if it ever leaves this machine.
SECRET_KEY = os.environ.get("DJANGO_SECRET_KEY", "dev-only-pytorch-agro-local-key")
DEBUG = os.environ.get("DJANGO_DEBUG", "1") == "1"
ALLOWED_HOSTS = ["localhost", "127.0.0.1", "[::1]", "testserver"]

INSTALLED_APPS = [
    "django.contrib.staticfiles",
    "django_htmx",
    "django_q",
    "orchards",
    "forecasts",
]

# --- background batch runs (W6): Django-Q2 with the database as broker (no Redis needed).
# Start a worker with `python manage.py qcluster`. AGRO_Q_SYNC=1 runs tasks inline (tests, debugging).
Q_CLUSTER = {
    "name": "agroweb",
    "orm": "default",
    "workers": 1,
    "timeout": 3 * 3600,
    "retry": 3 * 3600 + 600,
    "max_attempts": 1,
    "queue_limit": 4,
    "catch_up": False,
    "sync": os.environ.get("AGRO_Q_SYNC") == "1",
}

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
    "django_htmx.middleware.HtmxMiddleware",
]

ROOT_URLCONF = "agroweb.urls"
WSGI_APPLICATION = "agroweb.wsgi.application"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [BASE_DIR / "templates"],
        "APP_DIRS": True,
        "OPTIONS": {"context_processors": ["django.template.context_processors.request"]},
    }
]

DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": _path("AGRO_DB_PATH", BASE_DIR / "db.sqlite3"),
    }
}

STATIC_URL = "static/"
STATICFILES_DIRS = [BASE_DIR / "static"]

LANGUAGE_CODE = "en-us"
USE_I18N = False
TIME_ZONE = "America/Sao_Paulo"
USE_TZ = True
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
