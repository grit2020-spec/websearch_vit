import os
import numpy as np
from IPython.testing.tools import full_path
from django.http import JsonResponse, FileResponse  # 添加 FileResponse
from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.core.files.storage import FileSystemStorage
from django.conf import settings
import json
import urllib.parse  # 添加
import mimetypes    # 添加
# 导入你的模型
from dinov2_numpy import Dinov2Numpy
from preprocess_my import resize_short_side


# ==========================================
# 全局加载模型 (启动时只加载一次)
# ==========================================
class ModelManager:
    _instance = None
    _model = None
    _gallery_features = None
    _gallery_paths = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
            cls._instance._load_model()
        return cls._instance

    def _load_model(self):
        """加载模型和特征库"""
        print("正在加载模型...")

        # 加载模型权重
        weights_path = os.path.join(settings.BASE_DIR, "vit-dinov2-base.npz")
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"模型文件不存在: {weights_path}")

        weights = np.load(weights_path)
        self._model = Dinov2Numpy(weights)
        print("模型加载完成")

        # 加载特征库
        feature_file = os.path.join(settings.BASE_DIR, 'gallery_features_v1.npy')
        path_file = os.path.join(settings.BASE_DIR, 'gallery_paths_v1.npy')

        if not os.path.exists(feature_file) or not os.path.exists(path_file):
            raise FileNotFoundError("特征库文件不存在,请先运行批量提取特征.py")

        self._gallery_features = np.load(feature_file)
        self._gallery_paths = np.load(path_file, allow_pickle=True)
        print(f"特征库加载完成,共 {len(self._gallery_features)} 张图片")

    @property
    def model(self):
        return self._model

    @property
    def gallery_features(self):
        return self._gallery_features

    @property
    def gallery_paths(self):
        return self._gallery_paths


def cosine_similarity(query, gallery):
    """计算余弦相似度"""
    eps = 1e-8
    query_norm = query / (np.linalg.norm(query) + eps)
    gallery_norm = gallery / (np.linalg.norm(gallery, axis=1, keepdims=True) + eps)
    similarities = gallery_norm @ query_norm
    return similarities


def index(request):
    """主页视图"""
    return render(request, 'search/index.html')


@csrf_exempt
def upload_and_search(request):
    """处理图片上传和检索"""
    if request.method != 'POST':
        return JsonResponse({'error': '只支持POST请求'}, status=405)

    if 'image' not in request.FILES:
        return JsonResponse({'error': '没有上传图片'}, status=400)

    try:
        # 保存上传的图片
        uploaded_file = request.FILES['image']
        fs = FileSystemStorage(location=settings.MEDIA_ROOT)
        filename = fs.save(uploaded_file.name, uploaded_file)
        file_path = fs.path(filename)

        # 获取模型管理器
        manager = ModelManager.get_instance()

        # 预处理图片
        query_img = resize_short_side(file_path, target_size=224)

        # 提取特征
        query_feature = manager.model(query_img)
        query_feature = query_feature[0]  # (768,)

        # 计算相似度
        similarities = cosine_similarity(query_feature, manager.gallery_features)

        # 获取Top-K
        top_k = int(request.POST.get('top_k', 10))
        top_indices = np.argsort(similarities)[::-1][:top_k]

        # 准备返回结果
        results = []
        for idx in top_indices:
            score = float(similarities[idx])
            img_path = str(manager.gallery_paths[idx])
            # 🔧 修改这里: URL编码
            encoded_path = urllib.parse.quote(img_path, safe='')

            results.append({
                'path': f'/gallery/{encoded_path}',  # 🔧 返回HTTP路径而不是本地路径
                'score': round(score, 4),
                'filename': os.path.basename(img_path)
            })
            # 转换路径为相对路径或URL
            # 这里假设gallery图片在某个可访问的目录
            # results.append({
            #     'path': img_path,
            #     'score': round(score, 4),
            #     'filename': os.path.basename(img_path)
            # })

        # 清理上传的临时文件
        if os.path.exists(file_path):
            os.remove(file_path)

        return JsonResponse({
            'success': True,
            'results': results,
            'total': len(results)
        })

    except Exception as e:
        return JsonResponse({
            'error': f'处理失败: {str(e)}'
        }, status=500)


@csrf_exempt
def search_by_url(request):
    """通过URL检索图片"""
    if request.method != 'POST':
        return JsonResponse({'error': '只支持POST请求'}, status=405)

    try:
        data = json.loads(request.body)
        image_path = data.get('image_path')

        if not image_path or not os.path.exists(image_path):
            return JsonResponse({'error': '图片路径无效'}, status=400)

        manager = ModelManager.get_instance()

        # 预处理和特征提取
        query_img = resize_short_side(image_path, target_size=224)
        query_feature = manager.model(query_img)
        query_feature = query_feature[0]

        # 计算相似度
        similarities = cosine_similarity(query_feature, manager.gallery_features)

        top_k = int(data.get('top_k', 10))
        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = []
        for idx in top_indices:
            results.append({
                'path': str(manager.gallery_paths[idx]),
                'score': round(float(similarities[idx]), 4),
                'filename': os.path.basename(manager.gallery_paths[idx])
            })

        return JsonResponse({
            'success': True,
            'results': results
        })

    except Exception as e:
        return JsonResponse({
            'error': f'处理失败: {str(e)}'
        }, status=500)


@csrf_exempt
def serve_gallery_image(request, encoded_path):
    """
    提供gallery图片的HTTP访问
    将本地文件路径转换为HTTP响应
    """
    try:
        # URL解码得到原始文件路径
        image_path = urllib.parse.unquote(encoded_path)

        # 检查文件是否存在
        if not os.path.exists(image_path):
            return JsonResponse({
                'error': f'图片不存在: {image_path}'
            }, status=404)

        # 获取文件的MIME类型
        content_type, _ = mimetypes.guess_type(image_path)
        if content_type is None:
            content_type = 'image/jpeg'  # 默认类型

        # 返回图片文件
        return FileResponse(
            open(image_path, 'rb'),
            content_type=content_type
        )

    except Exception as e:
        return JsonResponse({
            'error': f'加载图片失败: {str(e)}'
        }, status=500)