from django.urls import path

from orchards import views

urlpatterns = [
    path("", views.home, name="home"),
    path("plots/", views.plot_list, name="plot_list"),
    path("plots/<str:ps_id>/", views.plot_detail, name="plot_detail"),
    path("vendor/plotly.js", views.plotly_js, name="plotly_js"),
]
