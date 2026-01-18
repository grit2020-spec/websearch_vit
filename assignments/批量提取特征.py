from dinov2_numpy import Dinov2Numpy
from preprocess_image import center_crop
from preprocess_my import resize_short_side
import numpy as np

from pathlib import Path
from itertools import chain
# 加载模型
weights = np.load("vit-dinov2-base.npz")
model = Dinov2Numpy(weights)

# 提取所有图片的特征
gallery_features = []
gallery_paths = []
i = 0
# patterns = ['*.jpg', '*.jpeg', '*.png', '*.webp']
# for img_path in chain(*(folder_path.glob(p) for p in patterns)):
# for img_path in Path('D:\websearch\image\downloads').glob('*.jpg'):
folder_path  = r"D:\websearch\image\downloads"
folder_path = Path(folder_path)
patterns = ['*.jpg', '*.jpeg', '*.png', '*.webp']
for img_path in chain(*(folder_path.glob(p) for p in patterns)):
    # 预处理
    # img = center_crop(str(img_path))
    try:
        img = resize_short_side(str(img_path))
    except Exception as e:
        # 捕获其他未知错误 (如显存不足等)，只打印不删除
        print(f"处理图片出错 {img_path.name}: {e}")
        continue
    i = i + 1
    print(i)
    if i > 10001:
        break
    # 提取特征
    feature = model(img)  # (1, 768)

    gallery_features.append(feature[0])  # 去掉batch维度
    gallery_paths.append(str(img_path))

    if len(gallery_features) % 100 == 0:
        print(f"Processed {len(gallery_features)} images...")

# 保存特征库
gallery_features = np.array(gallery_features)  # (N, 768)
np.save('gallery_features_v1.npy', gallery_features)
np.save('gallery_paths_v1.npy', gallery_paths)

print(f"Total images: {len(gallery_features)}")