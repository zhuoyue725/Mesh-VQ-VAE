import torch
import numpy as np
import os

# 配置路径
save_dir = "/home/zzb/pydata/recons/MEGA/Mesh-VQ-VAE/body_models"
file_path = os.path.join(save_dir, "sampled_indices_400.npy")

# 确保目录存在
os.makedirs(save_dir, exist_ok=True)

# 生成索引 (16个batch，每个采样400个点，范围在0-6889)
batch_size = 16
num_total_points = 6890
num_samples = 400

# 采样不重复的索引
indices = torch.stack([torch.randperm(num_total_points)[:num_samples] for _ in range(batch_size)])

# 转换为 numpy 并保存
np.save(file_path, indices.numpy())
print(f"索引已成功保存至: {file_path}")