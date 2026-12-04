from django.urls import path

from . import views

app_name = "detection"

urlpatterns = [
    # Pages
    path("", views.HomeView.as_view(), name="home"),
    path("how-it-works/", views.HowItWorksView.as_view(), name="how_it_works"),
    path("detect/", views.DetectView.as_view(), name="detect"),
    path("diseases/", views.DiseaseListView.as_view(), name="diseases"),
    path("diseases/<str:label>/", views.DiseaseDetailView.as_view(), name="disease_detail"),
    path("history/", views.HistoryView.as_view(), name="history"),
    path("history/clear/", views.ClearHistoryView.as_view(), name="clear_history"),
    path("history/<int:pk>/", views.ScanDetailView.as_view(), name="scan_detail"),
    # JSON for the detect page
    path("predict", views.PredictView.as_view(), name="predict"),
    path("api/advice", views.AdviceView.as_view(), name="advice"),
    path("api/status", views.StatusView.as_view(), name="status"),
]
