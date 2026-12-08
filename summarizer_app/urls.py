from django.urls import path

from . import views

urlpatterns = [
    path("", views.upload_pdf, name="upload_pdf"),
    path("summary/<uuid:summary_id>/", views.summary_detail, name="summary_detail"),
    path("summary/<uuid:summary_id>/status/", views.summary_status, name="summary_status"),
    path("summary/<uuid:summary_id>/download/", views.summary_download, name="summary_download"),
    path("summary/<uuid:summary_id>/expand/", views.expand_summary, name="expand_summary"),
    path("summary/<uuid:summary_id>/keywords/", views.generate_keywords, name="generate_keywords"),
    path("summary/<uuid:summary_id>/ask/", views.ask_question, name="ask_question"),
    path("summary/<uuid:summary_id>/page/<int:number>/", views.page_text, name="page_text"),
]
