from django.conf import settings
from django.conf.urls.static import static
from django.contrib import admin
from django.urls import include, path

admin.site.site_header = "LeafCare admin"
admin.site.site_title = "LeafCare admin"
admin.site.index_title = "Manage users, scans, diseases, reports and feedback"

urlpatterns = [
    path("admin/", admin.site.urls),
    path("accounts/", include("accounts.urls")),
    path("feedback/", include("feedback.urls")),
    path("", include("detection.urls")),
]

# Uploaded leaf photos (only while developing; a real server serves /media/ itself)
if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
