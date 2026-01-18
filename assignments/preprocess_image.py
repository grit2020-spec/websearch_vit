import numpy as np
from PIL import Image

def center_crop(img_path, crop_size=224):
    # Step 1: load image
    image = Image.open(img_path).convert("RGB")

    # Step 2: center crop
    w, h = image.size
    left = (w - crop_size) // 2
    top = (h - crop_size) // 2
    right = left + crop_size
    bottom = top + crop_size
    image = image.crop((left, top, right, bottom))  # PIL Image, size (224, 224)

    # Step 3: to_numpy
    image = np.array(image).astype(np.float32) / 255.0  # (H, W, C)

    # Step 4: norm
    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])
    image = (image - mean) / std  # (H, W, C)
    image = image.transpose(2, 0, 1) # (C, H, W)
    return image[None] # (1, C, H, W)


def resize_short_side(img_path, target_size=224, patch_size=14):
    """
    调整图像大小,使短边等于target_size,并确保两边都是patch_size的倍数

    参数:
    - img_path: 图像路径
    - target_size: 短边目标尺寸,默认224
    - patch_size: patch大小,默认14(DINOv2使用14x14的patch)

    返回:
    - 预处理后的图像张量,shape (1, 3, H, W)
    """
    # Step 1: load image
    image = Image.open(img_path).convert("RGB")

    # Step 2: resize so that the shorter side == target_size
    # and more, ensure both sides are multiples of patch size, e.g., 14
    w, h = image.size

    # 2.1 计算缩放比例,使短边等于target_size
    shorter_side = min(w, h)
    scale = target_size / shorter_side

    # 2.2 计算新的宽高
    new_w = int(w * scale)
    new_h = int(h * scale)

    # 2.3 调整到patch_size的倍数
    # 使用round确保最接近的倍数,避免过度缩小或放大
    new_w = round(new_w / patch_size) * patch_size
    new_h = round(new_h / patch_size) * patch_size

    # 2.4 确保至少是一个patch的大小
    new_w = max(new_w, patch_size)
    new_h = max(new_h, patch_size)

    # 2.5 执行resize操作
    # 使用BILINEAR插值,平衡质量和速度
    image = image.resize((new_w, new_h), Image.BILINEAR)

    # Step 3: to_numpy
    image = np.array(image).astype(np.float32) / 255.0  # (H, W, C)

    # Step 4: norm
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    image = (image - mean) / std  # (H, W, C)
    image = image.transpose(2, 0, 1)  # (C, H, W)
    return image[None]  # (1, C, H, W)