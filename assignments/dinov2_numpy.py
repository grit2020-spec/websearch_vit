import numpy as np

from scipy.ndimage import zoom

def gelu(x):#用于全连接层
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * np.power(x, 3))))

class Embeddings:
    def __init__(self, weights):
        """
        NumPy 实现的 Dinov2 Embeddings 层。

        参数：
        - weights: 权重字典，包含：
            - 'cls_token': 形状为 (1, 1, hidden_size)
            - 'position_embeddings': 形状为 (1, num_patches + 1, hidden_size)
        """
        self.hidden_size = 768 # D
        self.patch_size  = 14  # ps

        self.cls_token           = weights["embeddings.cls_token"] # (1, 1, D)
        self.position_embeddings = weights["embeddings.position_embeddings"] # (1, N+1, D)
        self.patch_embed_w       = weights["embeddings.patch_embeddings.projection.weight"].reshape(768, -1).T
        self.patch_embed_b       = weights["embeddings.patch_embeddings.projection.bias"].reshape(768, 1).T

    """
    图像分割
    输入: (B, C, H, W) - B张图像,C通道,H高,W宽
    将图像切分成 (H//14) × (W//14) 个patches
    每个patch: (14, 14, C) → 展平为 (14*14*C,)
    输出: (B, num_patches, patch_dim)
    """
    def pixel2patches(self, pixel_values): 
        B, C, H, W = pixel_values.shape
        assert H % self.patch_size == 0 and W % self.patch_size == 0

        patches = []
        for i in range(0, H, self.patch_size):
            for j in range(0, W, self.patch_size):
                patch = pixel_values[:, :, i:i+self.patch_size, j:j+self.patch_size].reshape(B, -1)
                patches.append(patch)

        patches = np.stack(patches, axis=1)  # shape: (B, num_patches, patch_dim)
        return patches

    # def interpolate_pos_encoding(self, embeddings, height, width):
    #     # ************* ToDo, resize the self.position_embeddings to match input's varying sizes  *************
    #     return self.position_embeddings
    def interpolate_pos_encoding(self, embeddings, height, width):
        """
        插值位置编码以适应不同尺寸的输入图像

        参数:
        - embeddings: 当前的嵌入向量 (B, num_patches+1, hidden_size)
        - height: 输入图像高度
        - width: 输入图像宽度

        返回:
        - 插值后的位置编码 (1, num_patches+1, hidden_size)
        """
        num_patches = embeddings.shape[1] - 1  # 减去CLS token
        N = self.position_embeddings.shape[1] - 1  # 原始位置编码的patch数量(不含CLS)

        # 如果patch数量匹配,直接返回
        if num_patches == N and height == width:
            return self.position_embeddings

        # 分离CLS token的位置编码和patch的位置编码
        class_pos_embed = self.position_embeddings[:, 0:1, :]  # (1, 1, D)
        patch_pos_embed = self.position_embeddings[:, 1:, :]  # (1, N, D)

        # 计算原始和目标的网格尺寸
        h0 = w0 = int(np.sqrt(N))  # 原始位置编码的高和宽
        h = height // self.patch_size
        w = width // self.patch_size

        # 如果尺寸匹配,直接返回
        if h == h0 and w == w0:
            return self.position_embeddings

        # 重塑为2D网格: (1, N, D) -> (1, h0, w0, D)
        patch_pos_embed = patch_pos_embed.reshape(1, h0, w0, self.hidden_size)

        # 转置为 (1, D, h0, w0) 以便使用zoom进行插值
        patch_pos_embed = patch_pos_embed.transpose(0, 3, 1, 2)

        # 使用双线性插值resize
        # zoom的参数: (batch不变, channels不变, height缩放, width缩放)
        zoom_factors = (1, 1, h / h0, w / w0)
        patch_pos_embed_resized = zoom(patch_pos_embed, zoom_factors, order=1)

        # 转回原来的形状: (1, D, h, w) -> (1, h, w, D) -> (1, h*w, D)
        patch_pos_embed_resized = patch_pos_embed_resized.transpose(0, 2, 3, 1)
        patch_pos_embed_resized = patch_pos_embed_resized.reshape(1, h * w, self.hidden_size)

        # 拼接CLS token的位置编码
        pos_embed = np.concatenate([class_pos_embed, patch_pos_embed_resized], axis=1)

        return pos_embed

    def __call__(self, pixel_values):
        B, _, H, W = pixel_values.shape

        patch_values = self.pixel2patches(pixel_values) # (B, C, H, W) -> (B, h*w, C*ps**2), h=H//ps, w=W//ps
        
        # (B, h*w, C*ps**2) @ (C*ps**2, D) + (1, D) -> (B, h*w, D)
        embeddings = patch_values @ self.patch_embed_w + self.patch_embed_b
        
        cls_token  = np.tile(self.cls_token, (B, 1, 1)) # (1, 1, D) -> (B, 1, D)
        embeddings = np.concatenate([cls_token, embeddings], axis=1) # (B, h*w+1, D)

        pos_embed  = self.interpolate_pos_encoding(embeddings, H, W) # (B, N+1, D) -> (B, h*w+1, D)
        
        embeddings = embeddings + pos_embed
        return embeddings

class LayerNorm:
    def __init__(self, weight, bias, eps=1e-6):
        self.weight = weight
        self.bias   = bias
        self.eps    = eps

    def __call__(self, x, ):
        mean = x.mean(-1, keepdims=True)
        var  = x.var(-1, keepdims=True)
        norm = (x - mean) / np.sqrt(var + self.eps)
        return norm * self.weight + self.bias

class LayerScale: 
    def __init__(self, lambda1): 
        self.lambda1 = lambda1

    def __call__(self, x): 
        return x * self.lambda1

class Linear:
    def __init__(self, weight, bias):
        self.weight = weight
        self.bias   = bias

    def __call__(self, x):
        return x @ self.weight.T + self.bias

class SingleHeadAttention:
    def __init__(self, config, prefix, weights):
        q_w = weights[f"{prefix}.attention.query.weight"]
        q_b = weights[f"{prefix}.attention.query.bias"]
        k_w = weights[f"{prefix}.attention.key.weight"]
        k_b = weights[f"{prefix}.attention.key.bias"]
        v_w = weights[f"{prefix}.attention.value.weight"]
        v_b = weights[f"{prefix}.attention.value.bias"]
        o_w = weights[f"{prefix}.output.dense.weight"]
        o_b = weights[f"{prefix}.output.dense.bias"]

        self.q_proj = Linear(q_w, q_b)
        self.k_proj = Linear(k_w, k_b)
        self.v_proj = Linear(v_w, v_b)
        self.out_proj = Linear(o_w, o_b)

    def __call__(self, x):
        q = self.q_proj(x) # (B, h*w+1, D)
        k = self.k_proj(x) # (B, h*w+1, D)
        v = self.v_proj(x) # (B, h*w+1, D)
        att = np.matmul(q, k.transpose(0,2,1)) / np.sqrt(self.hidden_size) # (B, h*w+1, h*w+1)
        att = softmax(att)
        out = np.matmul(att, v) # (B, h*w+1, D)
        return self.out_proj(out)

class MultiHeadAttention:
    def __init__(self, config, prefix, weights):
        self.num_heads = config['num_heads']
        self.head_dim = config['hidden_size'] // self.num_heads
        self.hidden_size = config['hidden_size']
        q_w = weights[f"{prefix}.attention.query.weight"]
        q_b = weights[f"{prefix}.attention.query.bias"]
        k_w = weights[f"{prefix}.attention.key.weight"]
        k_b = weights[f"{prefix}.attention.key.bias"]
        v_w = weights[f"{prefix}.attention.value.weight"]
        v_b = weights[f"{prefix}.attention.value.bias"]
        o_w = weights[f"{prefix}.output.dense.weight"]
        o_b = weights[f"{prefix}.output.dense.bias"]

        self.q_proj   = Linear(q_w, q_b)
        self.k_proj   = Linear(k_w, k_b)
        self.v_proj   = Linear(v_w, v_b)
        self.out_proj = Linear(o_w, o_b)

    # def __call__(self, x):
    #     # ************* ToDo, multi-head attention *************
    #     raise NotImplementedError
    def __call__(self, x):
        """
        多头注意力机制实现

        参数:
        - x: 输入张量, shape (B, N, D), 其中:
            B = batch size
            N = sequence length (num_patches + 1)
            D = hidden_size

        返回:
        - 输出张量, shape (B, N, D)
        """
        B, N, D = x.shape

        # 1. 线性投影得到 Q, K, V
        q = self.q_proj(x)  # (B, N, D)
        k = self.k_proj(x)  # (B, N, D)
        v = self.v_proj(x)  # (B, N, D)

        # 2. 重塑为多头形式: (B, N, D) -> (B, N, num_heads, head_dim) -> (B, num_heads, N, head_dim)
        q = q.reshape(B, N, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, N, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, N, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        # 3. 计算注意力分数: Q @ K^T / sqrt(head_dim)
        # (B, num_heads, N, head_dim) @ (B, num_heads, head_dim, N) -> (B, num_heads, N, N)

        attn_scores = np.matmul(q, k.transpose(0, 1, 3, 2)) / np.sqrt(self.head_dim)
        # 4. Softmax归一化
        attn_weights = softmax(attn_scores, axis=-1)  # (B, num_heads, N, N)

        # 5. 加权求和: attn_weights @ V
        # (B, num_heads, N, N) @ (B, num_heads, N, head_dim) -> (B, num_heads, N, head_dim)
        attn_output = np.matmul(attn_weights, v)

        # 6. 合并多头: (B, num_heads, N, head_dim) -> (B, N, num_heads, head_dim) -> (B, N, D)
        attn_output = attn_output.transpose(0, 2, 1, 3).reshape(B, N, D)

        # 7. 输出投影
        output = self.out_proj(attn_output)  # (B, N, D)

        return output

class MLP:
    def __init__(self, prefix, weights):
        w1 = weights[f"{prefix}.mlp.fc1.weight"]
        b1 = weights[f"{prefix}.mlp.fc1.bias"]
        w2 = weights[f"{prefix}.mlp.fc2.weight"]
        b2 = weights[f"{prefix}.mlp.fc2.bias"]

        self.fc1 = Linear(w1, b1)
        self.fc2 = Linear(w2, b2)

    def __call__(self, x):
        return self.fc2(gelu(self.fc1(x)))

def softmax(x, axis=-1):
    x_max = np.max(x, axis=axis, keepdims=True)
    x_exp = np.exp(x - x_max)
    x_sum = np.sum(x_exp, axis=axis, keepdims=True)
    return x_exp / x_sum

class TransformerBlock:
    def __init__(self, config, idx, weights):
        prefix = f"encoder.layer.{idx}"
        
        self.norm1 = LayerNorm(weights[f"{prefix}.norm1.weight"], weights[f"{prefix}.norm1.bias"])
        self.scale1 = LayerScale(weights[f"{prefix}.layer_scale1.lambda1"])
        self.attn = MultiHeadAttention(config, f"{prefix}.attention", weights)

        self.norm2 = LayerNorm(weights[f"{prefix}.norm2.weight"], weights[f"{prefix}.norm2.bias"])
        self.scale2 = LayerScale(weights[f"{prefix}.layer_scale2.lambda1"])
        self.mlp = MLP(f"{prefix}", weights)

    def __call__(self, x):
        x = x + self.scale1(self.attn(self.norm1(x)))
        x = x + self.scale2(self.mlp(self.norm2(x)))
        return x

class Dinov2Numpy:
    def __init__(self, weights, config=None):
        self.weights = weights
        self.config = config or {
            "hidden_size": 768,
            "num_heads": 12,
            "num_layers": 12,
            "patch_size": 14,
        }

        self.embeddings = Embeddings(weights)
        self.blocks     = [TransformerBlock(self.config, i, weights) for i in range(self.config["num_layers"])]
        self.norm       = LayerNorm(weights["layernorm.weight"], weights["layernorm.bias"])

    def __call__(self, pixel_values):
        pos_embed = self.embeddings(pixel_values)
        for blk in self.blocks:
            pos_embed = blk(pos_embed)
        pos_embed = self.norm(pos_embed)
        return pos_embed[:, 0]
