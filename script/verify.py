import numpy as np
import trimesh
import os

def main():
    # 文件路径
    template_path = '/home/zzb/pydata/recons/MEGA/Mesh-VQ-VAE/body_models/template.obj'
    indices_path = '/home/zzb/pydata/recons/MEGA/Mesh-VQ-VAE/nearest_indices_400.npy'
    output_path = '/home/zzb/pydata/recons/MEGA/Mesh-VQ-VAE/verified_400_from_indices.obj'

    # 1. 加载原始 6890 顶点
    if not os.path.exists(template_path):
        print(f"错误: 找不到模板文件 {template_path}")
        return
    
    print("正在加载原始 6890 顶点...")
    mesh_6890 = trimesh.load(template_path, process=False)
    v_6890 = mesh_6890.vertices

    # 2. 加载保存的索引文件
    if not os.path.exists(indices_path):
        print(f"错误: 找不到索引文件 {indices_path}")
        return

    print(f"正在读取索引文件: {indices_path}")
    indices_400 = np.load(indices_path)

    # 3. 根据索引提取顶点
    # 验证索引是否越界
    if np.max(indices_400) >= len(v_6890):
        print("错误: 索引值超出了原始顶点的范围！")
        return

    print(f"正在从 6890 个顶点中提取对应的 {len(indices_400)} 个顶点...")
    verified_vertices = v_6890[indices_400]

    # 4. 保存为新的点云文件
    print(f"正在保存验证点云至: {output_path}")
    verified_cloud = trimesh.PointCloud(verified_vertices)
    
    # 导出
    verified_cloud.export(output_path)
    
    print("--- 验证完成 ---")
    print(f"提取的顶点形状: {verified_vertices.shape}")
    print("提示: 您可以用 MeshLab 同时打开此文件和之前的 pooled_cloud_400.obj 进行位置对比。")

if __name__ == "__main__":
    main()