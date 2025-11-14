from django.urls import path
from . import views

urlpatterns = [
    path("", views.request_stock, name="request_stock"),
    path("anomalies/", views.anomaly_detection_report, name="anomaly_report"),
    # path("dashboard/", views.manager_dashboard, name="manager_dashboard"),
    # path("approve/<int:pk>/", views.approve_request, name="approve_request"),
    # path("reject/<int:pk>/", views.reject_request, name="reject_request"),
]
