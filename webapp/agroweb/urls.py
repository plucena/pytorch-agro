from django.urls import path

from forecasts import api, farms, runs
from forecasts import views as forecast_views
from orchards import views

urlpatterns = [
    path("", views.home, name="home"),
    path("plots/", views.plot_list, name="plot_list"),
    path("plots/<str:ps_id>/", views.plot_detail, name="plot_detail"),
    path("plots/<str:ps_id>/forecast/", forecast_views.forecast_panel, name="forecast_panel"),
    path("vendor/plotly.js", views.plotly_js, name="plotly_js"),
    path("runs/", runs.run_list, name="run_list"),
    path("runs/<int:run_id>/", runs.run_detail, name="run_detail"),
    path("runs/<int:run_id>/predictions.csv", runs.run_csv, name="run_csv"),
    path("farms/", farms.farm_list, name="farm_list"),
    path("farms/<str:farm_id>/", farms.farm_detail, name="farm_detail"),
    path("farms/<str:farm_id>/simulate/", farms.farm_results, name="farm_results"),
    path("api/farms/<str:farm_id>/forecast", farms.api_farm_forecast, name="api_farm_forecast"),
    path("api/forecast", api.forecast, name="api_forecast"),
    path("api/runs", api.runs, name="api_runs"),
    path("api/runs/<int:run_id>", api.run_status, name="api_run_status"),
]
