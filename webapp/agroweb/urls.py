from django.urls import path

from orchards import views as orchard_views

urlpatterns = [
    path("", orchard_views.home, name="home"),
]
