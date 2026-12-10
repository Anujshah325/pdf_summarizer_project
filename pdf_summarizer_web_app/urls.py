from django.contrib import admin
from django.http import JsonResponse
from django.urls import include, path


def index(request):
    """The backend has no pages: the user interface is the separate React frontend."""
    return JsonResponse({"service": "pdf-summarizer-api", "api": "/api/", "health": "/api/health"})


urlpatterns = [
    path("", index),
    path("admin/", admin.site.urls),
    path("api/", include("summarizer_app.urls")),
]
