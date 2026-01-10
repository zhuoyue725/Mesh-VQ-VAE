import numpy as np
import trimesh
from scipy.spatial import KDTree

def main():
    # 文件路径
    pooled_path = '/home/zzb/pydata/recons/MEGA/Mesh-VQ-VAE/pooled_cloud_400.obj'
    template_path = '/home/zzb/pydata/recons/MEGA/Mesh-VQ-VAE/body_models/template.obj'
    output_npy_path = '/home/zzb/pydata/recons/MEGA/Mesh-VQ-VAE/nearest_indices_400.npy'

    try:
        # 1. 加载 400 个池化后的点云
        print("正在加载池化后的 400 顶点...")
        cloud_400 = trimesh.load(pooled_path, process=False)
        v_400 = cloud_400.vertices  # shape (400, 3)

        # 2. 加载原始的 6890 个顶点
        print("正在加载原始 6890 顶点模板...")
        mesh_6890 = trimesh.load(template_path, process=False)
        v_6890 = mesh_6890.vertices  # shape (6890, 3)

        # 3. 构建 KDTree 进行最近邻搜索
        print("正在构建 KDTree 并搜索最近邻...")
        # 将原始的 6890 个点放入树中
        tree = KDTree(v_6890)
        
        # 对 400 个点中的每一个，在 v_6890 中寻找最近点的距离(d)和索引(i)
        distances, indices = tree.query(v_400)

        # 4. 保存索引到 npy 文件
        # indices 的 shape 将会是 (400,)
        print(f"搜索完成。平均误差距离: {np.mean(distances):.6f}")
        np.save(output_npy_path, indices)
        
        print(f"索引已成功保存至: {output_npy_path}")
        print(f"保存的索引预览 (前5个): {indices[:5]}")

    except Exception as e:
        print(f"发生错误: {e}")

if __name__ == "__main__":
    main()