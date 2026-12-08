from django.contrib import admin

from .models import Summary


@admin.register(Summary)
class SummaryAdmin(admin.ModelAdmin):
    list_display = ("original_filename", "status", "language", "page_count", "extraction_method", "created_at")
    list_filter = ("status", "language", "extraction_method")
    search_fields = ("original_filename", "summary")
    readonly_fields = ("id", "created_at", "finished_at", "timings", "ocr_pages", "warnings")
