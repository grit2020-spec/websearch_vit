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
folder_path  = r"D:\websearch\image\downloads"
folder_path = Path(folder_path)
patterns = ['*.jpg', '*.jpeg', '*.png', '*.webp']
for img_path in chain(*(folder_path.glob(p) for p in patterns)):
# for img_path in Path('D:\websearch\image\downloads').glob('*.jpg'):
    # 预处理
    # img = center_crop(str(img_path))
    try:
        img_type = img_path.suffix.lower()
        print (img_type)
    except Exception as e:
        # 捕获其他未知错误 (如显存不足等)，只打印不删除
        print(f"处理图片出错 {img_path.name}: {e}")
        continue

