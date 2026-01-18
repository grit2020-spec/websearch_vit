# search/urls.py
from django.urls import path
from . import views
app_name = 'search'
urlpatterns = [
    path('', views.index, name='index'),
    path('upload/', views.upload_and_search, name='upload'),
    path('gallery/<path:encoded_path>', views.serve_gallery_image, name='serve_gallery'),  # 添加这行
]