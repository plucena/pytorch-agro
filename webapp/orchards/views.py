from django.conf import settings
from django.shortcuts import render

from services.model_card import load_data_summary, load_model_card


def home(request):
    card = load_model_card(settings.MODEL_DIR)
    data = load_data_summary(settings.DATA_DIR, settings.APP_SPLITS)
    return render(
        request,
        "home.html",
        {
            "card": card,
            "data": data,
            "final_report_done": settings.FINAL_REPORT_MARKER.exists(),
            "final_report_marker": settings.FINAL_REPORT_MARKER,
        },
    )
