from django.urls import path

from . import views

urlpatterns = [
    path("health", views.health, name="health"),
    path("config", views.config, name="config"),
    path("summaries", views.summaries, name="summaries"),
    path("summaries/<uuid:summary_id>", views.summary_detail, name="summary_detail"),
    path("summaries/<uuid:summary_id>/download", views.summary_download, name="summary_download"),
    path("summaries/<uuid:summary_id>/pages/<int:number>", views.page_text, name="page_text"),
    path("summaries/<uuid:summary_id>/ask", views.ask_question, name="ask_question"),
    path("summaries/<uuid:summary_id>/expand", views.expand_summary, name="expand_summary"),
    path("summaries/<uuid:summary_id>/keywords", views.generate_keywords, name="generate_keywords"),
    path("research", views.research, name="research"),
]
