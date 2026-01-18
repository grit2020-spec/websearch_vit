import numpy as np
from dinov2_numpy import Dinov2Numpy
from preprocess_my import center_crop,resize_short_side

print("=" * 60)
print("DINOv2 NumPy Implementation Debug Script")
print("=" * 60)

# 1. 加载模型权重
print("\n[1/5] Loading model weights...")
try:
    weights = np.load("vit-dinov2-base.npz")
    print(f"✓ Loaded weights with {len(weights.files)} parameters")
    print(f"  Sample keys: {list(weights.keys())[:3]}...")
except FileNotFoundError:
    print("✗ Error: vit-dinov2-base.npz not found!")
    exit(1)

# 2. 初始化模型
print("\n[2/5] Initializing DINOv2 model...")
try:
    vit = Dinov2Numpy(weights)
    print(f"✓ Model initialized successfully")
    print(f"  Hidden size: {vit.config['hidden_size']}")
    print(f"  Num heads: {vit.config['num_heads']}")
    print(f"  Num layers: {vit.config['num_layers']}")
except Exception as e:
    print(f"✗ Error initializing model: {e}")
    exit(1)

# 3. 处理猫的图片
print("\n[3/5] Processing cat image...")
try:
    cat_pixel_values = center_crop("./demo_data/cat.jpg")
    print(f"✓ Cat image preprocessed, shape: {cat_pixel_values.shape}")

    cat_feat = vit(cat_pixel_values)
    print(f"✓ Cat features extracted, shape: {cat_feat.shape}")
    print(f"  Feature range: [{cat_feat.min():.4f}, {cat_feat.max():.4f}]")
    print(f"  Feature mean: {cat_feat.mean():.4f}, std: {cat_feat.std():.4f}")
except Exception as e:
    print(f"✗ Error processing cat image: {e}")
    import traceback

    traceback.print_exc()
    exit(1)

# 4. 处理狗的图片
print("\n[4/5] Processing dog image...")
try:
    dog_pixel_values = center_crop("./demo_data/dog.jpg")
    print(f"✓ Dog image preprocessed, shape: {dog_pixel_values.shape}")

    dog_feat = vit(dog_pixel_values)
    print(f"✓ Dog features extracted, shape: {dog_feat.shape}")
    print(f"  Feature range: [{dog_feat.min():.4f}, {dog_feat.max():.4f}]")
    print(f"  Feature mean: {dog_feat.mean():.4f}, std: {dog_feat.std():.4f}")
except Exception as e:
    print(f"✗ Error processing dog image: {e}")
    import traceback

    traceback.print_exc()
    exit(1)

# 5. 与参考特征对比
print("\n[5/5] Comparing with reference features...")
try:
    reference = np.load("./demo_data/cat_dog_feature.npy")
    print(f"✓ Reference features loaded, shape: {reference.shape}")

    # 合并你的特征
    # 确保特征是正确的形状 (去掉多余的维度)
    cat_feat_flat = cat_feat.squeeze()  # (768,) or keep original
    dog_feat_flat = dog_feat.squeeze()  # (768,) or keep original

    your_features = np.stack([cat_feat_flat, dog_feat_flat], axis=0)  # (2, 768)
    print(f"✓ Your features shape: {your_features.shape}")

    # 计算差异
    difference = np.abs(your_features - reference)
    max_error = np.max(difference)
    mean_error = np.mean(difference)

    print("\n" + "=" * 60)
    print("RESULTS:")
    print("=" * 60)
    print(f"Max absolute error:  {max_error:.6f}")
    print(f"Mean absolute error: {mean_error:.6f}")

    # 判断是否通过
    tolerance = 1e-1
    if max_error < tolerance:
        print(f"\n✓✓✓ PASS! Error is within tolerance ({tolerance})")
        print("Your implementation is correct! 🎉")
    else:
        print(f"\n✗✗✗ FAIL! Error exceeds tolerance ({tolerance})")
        print("Please check your implementation.")

        # 显示最大误差的位置
        if difference.ndim == 2:
            max_error_idx = np.unravel_index(np.argmax(difference), difference.shape)
            print(f"\nMax error location: image {max_error_idx[0]}, feature {max_error_idx[1]}")
            print(f"  Your value:      {your_features[max_error_idx]:.6f}")
            print(f"  Reference value: {reference[max_error_idx]:.6f}")
        else:
            print(f"\nShape mismatch prevented detailed error analysis.")

    # 计算相似度(额外检查)
    print("\n" + "-" * 60)
    print("Additional checks:")
    print("-" * 60)


    # 特征之间的余弦相似度
    def cosine_sim(a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


    cat_dog_sim_yours = cosine_sim(your_features[0], your_features[1])
    cat_dog_sim_ref = cosine_sim(reference[0], reference[1])

    print(f"Cat-Dog cosine similarity (yours):     {cat_dog_sim_yours:.6f}")
    print(f"Cat-Dog cosine similarity (reference): {cat_dog_sim_ref:.6f}")
    print(f"Similarity difference:                 {abs(cat_dog_sim_yours - cat_dog_sim_ref):.6f}")

except FileNotFoundError:
    print("✗ Reference file './demo_data/cat_dog_feature.npy' not found!")
    print("Skipping comparison with reference.")
except Exception as e:
    print(f"✗ Error during comparison: {e}")
    import traceback

    traceback.print_exc()

print("\n" + "=" * 60)
print("Debug completed!")
print("=" * 60)