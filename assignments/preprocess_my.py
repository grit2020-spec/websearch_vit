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


# 使用示例和测试
if __name__ == "__main__":
    print("=== 图像预处理方法对比 ===\n")

    # 模拟不同尺寸的图像
    test_cases = [
        (800, 600, "横向图片"),
        (600, 800, "纵向图片"),
        (224, 224, "正方形图片"),
        (1920, 1080, "高分辨率图片"),
    ]

    print("resize_short_side 方法输出尺寸预测:\n")
    print(f"{'原始尺寸':<15} {'短边':<8} {'缩放比例':<12} {'初步尺寸':<15} {'对齐后尺寸':<15} {'patches':<10}")
    print("-" * 85)

    target_size = 224
    patch_size = 14

    for w, h, desc in test_cases:
        shorter = min(w, h)
        scale = target_size / shorter

        new_w = int(w * scale)
        new_h = int(h * scale)

        aligned_w = round(new_w / patch_size) * patch_size
        aligned_h = round(new_h / patch_size) * patch_size

        num_patches_w = aligned_w // patch_size
        num_patches_h = aligned_h // patch_size

        print(
            f"{w}×{h:<10} {shorter:<8} {scale:.4f}      {new_w}×{new_h:<10} {aligned_w}×{aligned_h:<10} {num_patches_h}×{num_patches_w}")

    print("\n" + "=" * 85)
    print("\n两种方法的主要区别:")
    print("1. center_crop:      固定输出 224×224,裁剪中心区域")
    print("2. resize_short_side: 可变输出,保持纵横比,缩放整个图像")
    print("\n✓ 所有输出尺寸都能被patch_size(14)整除")