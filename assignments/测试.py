import numpy as np
import os
from dinov2_numpy import Dinov2Numpy
from preprocess_my import resize_short_side  # 确保这里导入的是 preprocess_my

# ==========================================
# 1. 初始化模型 (全局加载，避免每次搜索都重载)
# ==========================================
print("正在加载模型权重...")
if not os.path.exists("vit-dinov2-base.npz"):
    raise FileNotFoundError("请确保 'vit-dinov2-base.npz' 在当前目录下")

weights = np.load("vit-dinov2-base.npz")
model = Dinov2Numpy(weights)
print("模型加载完成。")


# ==========================================
# 2. 定义辅助函数
# ==========================================
def cosine_similarity(query, gallery):
    """
    计算余弦相似度
    query: (768,)
    gallery: (N, 768)
    返回: (N,) 相似度分数
    """
    # 避免除以零错误，增加微小值 eps
    eps = 1e-8

    # 归一化
    query_norm = query / (np.linalg.norm(query) + eps)
    # axis=1 表示对每个样本的特征向量求模
    gallery_norm = gallery / (np.linalg.norm(gallery, axis=1, keepdims=True) + eps)

    # 点积计算相似度
    similarities = gallery_norm @ query_norm
    return similarities


def search_similar_images(query_img_path, top_k=10):
    """
    执行搜索主逻辑
    """
    # --- 检查特征库是否存在 ---

    feature_file = 'gallery_features_v1.npy'
    path_file = 'gallery_paths_v1.npy'

    if not os.path.exists(feature_file) or not os.path.exists(path_file):
        print(f"错误: 找不到特征库文件 {feature_file}。请先运行 '批量提取特征.py'")
        return []

    # 1. 加载特征库
    gallery_features = np.load(feature_file)
    gallery_paths = np.load(path_file, allow_pickle=True)

    # 2. 预处理与特征提取
    try:
        # 使用 resize_short_side 进行预处理
        query_img = resize_short_side(query_img_path, target_size=224)

        # 模型推理
        query_feature = model(query_img)  # (1, 768)
        query_feature = query_feature[0]  # Flatten to (768,)

    except Exception as e:
        print(f"处理查询图片时出错: {e}")
        return []

    # 3. 计算相似度 (使用余弦相似度)
    similarities = cosine_similarity(query_feature, gallery_features)

    # 4. 排序并获取 Top-K
    # argsort 返回的是从小到大的索引，[::-1] 反转为从大到小
    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = []
    for idx in top_indices:
        score = similarities[idx]
        path = gallery_paths[idx]
        results.append((path, score))

    return results


# ==========================================
# 3. 主程序入口 (模拟用户上传)
# ==========================================
if __name__ == "__main__":
    # --- 这里修改为你想要测试的查询图片路径 ---
    user_upload_image = "D:\websearch\image\downloads\you can take your dog to this beach.jpg"

    if os.path.exists(user_upload_image):
        print(f"\n正在搜索图片: {user_upload_image}")
        print("-" * 50)

        search_results = search_similar_images(user_upload_image, top_k=10)

        if search_results:
            print(f"搜索成功! 找到 {len(search_results)} 个结果:\n")
            for rank, (img_path, score) in enumerate(search_results, 1):
                print(f"Rank {rank}: 相似度 {score:.4f} | 路径: {img_path}")
        else:
            print("未找到结果或发生错误。")
    else:
        print(f"请先准备一张测试图片，并修改代码中的 user_upload_image 路径。\n当前路径不存在: {user_upload_image}")