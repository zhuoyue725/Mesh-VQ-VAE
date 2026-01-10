import numpy as np
import trimesh

def pool_vertices(source_vertices, connection_info):
    """
    通用池化函数
    
    参数:
    source_vertices: 输入的顶点坐标 (N, 3)
    connection_info: 连接矩阵 (M, 1 + max_neighbors * 2)
    
    返回:
    pooled_vertices: 输出的顶点坐标 (M, 3)
    """
    target_count = connection_info.shape[0]
    # 第 0 列是有效邻接顶点的数量
    num_neighbors = connection_info[:, 0].astype(int)
    
    # 提取邻接顶点 ID (每个 ID 后面跟着一个距离，所以步长为 2)
    # reshape 后 shape 为 (target_count, max_neighbors, 2)
    reshaped = connection_info[:, 1:].reshape((target_count, -1, 2))
    neighbor_ids_matrix = reshaped[:, :, 0].astype(int)
    
    output_vertices = np.zeros((target_count, 3))
    
    for i in range(target_count):
        n = num_neighbors[i]
        if n > 0:
            # 获取当前点对应的源顶点索引
            valid_ids = neighbor_ids_matrix[i, :n]
            # 计算这些源顶点的几何中心
            output_vertices[i] = np.mean(source_vertices[valid_ids], axis=0)
        else:
            # 如果没有有效邻接点，保留为原点
            output_vertices[i] = np.array([0.0, 0.0, 0.0])
            
    return output_vertices

def main():
    # 文件路径
    base_path = '/home/zzb/pydata/recons/MEGA/Mesh-VQ-VAE/body_models'
    template_path = f'{base_path}/template.obj'
    pool1_path = f'{base_path}/ConnectionMatrices/_pool1.npy'
    pool3_path = f'{base_path}/ConnectionMatrices/_pool3.npy'
    
    output_path = 'pooled_cloud_400.obj'

    try:
        # 1. 加载原始 6890 顶点
        print("Loading template (6890 vertices)...")
        mesh_6890 = trimesh.load(template_path, process=False)
        v_6890 = mesh_6890.vertices

        # 2. 第一层池化: 6890 -> 1925
        print("Processing Pool 1 (6890 -> 1925)...")
        conn_1 = np.load(pool1_path)
        v_1925 = pool_vertices(v_6890, conn_1)

        # 3. 第二层池化: 1925 -> 400
        # 注意：pool3 的索引是基于 pool1 的结果（1925个点）进行的
        print("Processing Pool 3 (1925 -> 400)...")
        conn_3 = np.load(pool3_path)
        v_400 = pool_vertices(v_1925, conn_3)

        # 4. 保存最终结果
        print(f"Exporting to {output_path}...")
        cloud_400 = trimesh.PointCloud(v_400)
        cloud_400.export(output_path)
        
        print(f"Success! Final vertex count: {len(v_400)}")

    except FileNotFoundError as e:
        print(f"Error: Could not find file. Please check paths. \n{e}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

if __name__ == "__main__":
    main()