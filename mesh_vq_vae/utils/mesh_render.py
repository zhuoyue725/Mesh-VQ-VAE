import torch
from pytorch3d.renderer import (
    look_at_view_transform,
    FoVPerspectiveCameras,
    PointLights,
    RasterizationSettings,
    MeshRenderer,
    MeshRasterizer,
    SoftPhongShader,
    TexturesVertex,
)
from pytorch3d.structures import Meshes
from pytorch3d.structures import Pointclouds
from pytorch3d.renderer import (
    look_at_view_transform,
    FoVPerspectiveCameras,
    PointsRasterizationSettings,
    PointsRasterizer,
    PointsRenderer,
    AlphaCompositor
)
import torch
import numpy as np

import matplotlib.pyplot as plt

plt.switch_backend("agg")
from matplotlib.gridspec import GridSpec


def get_colors_from_diff_pc(diff_pc, min_error, max_error, color="coolwarm"):
    """
    Adapted from https://github.com/papagina/MeshConvolution/blob/master/code/GraphAE/graphAE_test.py
    Gives the color of each vertex given its positional error.
    """
    b, n = diff_pc.shape
    colors = np.zeros((b, n, 3))
    mix = (diff_pc - min_error) / (max_error - min_error)
    mix = np.clip(mix, 0, 1)  # point_num
    cmap = plt.cm.get_cmap(color)
    colors = cmap(mix)[:, :, 0:3]
    return colors


def get_colors_from_meshes(groundtruth_mesh, prediction, min_error, max_error):
    """
    Gives the color of each vertex given the prediction and the groundtruth mesh.
    """
    groundtruth_mesh = groundtruth_mesh - torch.mean(
        groundtruth_mesh, axis=1, keepdims=True
    )
    prediction = prediction - torch.mean(prediction, axis=1, keepdims=True)
    diff_mesh = (
        100 * torch.norm(groundtruth_mesh - prediction, dim=-1).detach().cpu().numpy()
    )
    colored_mesh = get_colors_from_diff_pc(
        diff_mesh,
        min_error,
        max_error,
    )
    return colored_mesh


def renderer(vertices, faces, device, colors=None, rot=True):
    """
    Adapted from Pose-NDF: https://github.com/garvita-tiwari/PoseNDF/blob/main/experiments/exp_utils.py
    Renders a mesh given the vertices and the mesh topology.
    Optionally we can app a color map with colors.
    For some datasets like 3DPW, the mesh needs to be rotated before rendering it.
    """
    R, T = look_at_view_transform(2.0, 0, 0)
    cameras = FoVPerspectiveCameras(device=device, R=R, T=T)

    raster_settings = RasterizationSettings(
        image_size=256, blur_radius=0.0, faces_per_pixel=1, bin_size=-1
    )

    lights = PointLights(device=device, location=[[0.0, 0.0, 3.0]])

    renderer = MeshRenderer(
        rasterizer=MeshRasterizer(cameras=cameras, raster_settings=raster_settings),
        shader=SoftPhongShader(device=device, cameras=cameras, lights=lights),
    )
    # create mesh from vertices
    if colors is None:
        verts_rgb = torch.ones_like(vertices)  # (1, V, 3)
    else:
        verts_rgb = colors
    textures = TexturesVertex(verts_features=verts_rgb.to(device))

    if rot:
        Rx = (
            torch.from_numpy(np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]]))
            .float()
            .to(device)
        )
        vertices = vertices.to(device).reshape(-1, 3) @ Rx
    # vertices = vertices.reshape(-1, 6890, 3)
    vertices = vertices.reshape(-1, 400, 3)

    vertices = vertices - torch.mean(vertices, axis=1, keepdims=True)

    def filter_faces_for_submesh(faces, max_vertex_index=400):
        """
        只保留顶点索引在 [0, max_vertex_index-1] 范围内的面片
        faces: torch.Tensor 或 numpy.array, 形状为 (N, 3)
        """
        # 检查面片中的三个顶点是否都小于 400
        # mask 的形状是 (num_faces,)
        mask = (faces[:, 0] < max_vertex_index) & \
            (faces[:, 1] < max_vertex_index) & \
            (faces[:, 2] < max_vertex_index)
        
        new_faces = faces[mask]
        return new_faces

    # 在渲染逻辑中使用：
    # 假设原来的 faces 形状是 [13776, 3]
    faces_400 = filter_faces_for_submesh(faces, max_vertex_index=400)

    meshes = Meshes(
        verts=vertices, # 此时 vertices 应该是 [batch, 400, 3]
        faces=faces_400.unsqueeze(0).repeat(len(vertices), 1, 1).to(vertices.device),
        textures=textures,
    )
    images = renderer(meshes)
    return images[:, :, :, :-1]

def rendererPointCloud(vertices, device, colors=None, rot=True):
    """
    渲染点云并确保输出正确的 RGB 通道。
    vertices: torch.Size([B, 400, 3])
    """
    B = vertices.shape[0]
    
    # 1. 相机设置
    R, T = look_at_view_transform(2.5, 0, 0) # 稍微拉远相机防止裁剪
    cameras = FoVPerspectiveCameras(device=device, R=R, T=T)

    # 2. 光栅化设置 - 重点：对于400个点，radius需要大一点才能看清
    raster_settings = PointsRasterizationSettings(
        image_size=256, 
        radius=0.025,       # 增大半径，使点更明显
        points_per_pixel=8  # 每个像素考虑的点的数量
    )

    # 3. 定义渲染器
    # 使用 AlphaCompositor，它默认返回 (B, H, W, C)
    rasterizer = PointsRasterizer(cameras=cameras, raster_settings=raster_settings)
    renderer = PointsRenderer(
        rasterizer=rasterizer,
        compositor=AlphaCompositor(background_color=(0, 0, 0)) # 显式设置背景为黑色
    )

    # 4. 颜色与旋转逻辑
    if colors is None:
        verts_rgb = torch.ones_like(vertices).to(device) # 白色点
    else:
        verts_rgb = colors.to(device)

    if rot:
        Rx = torch.tensor([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=torch.float32, device=device)
        vertices = vertices.to(device) @ Rx

    # 5. 归一化到原点
    vertices = vertices - torch.mean(vertices, axis=1, keepdims=True)

    # 6. 创建点云
    point_cloud = Pointclouds(points=vertices, features=verts_rgb)

    # 7. 渲染
    # 理论输出: [B, 256, 256, 4] (RGBA)
    images = renderer(point_cloud)

    # 强制检查通道数并切片
    # 如果因为某种原因返回通道不足，通常是因为环境配置问题
    # 这里我们只取前3个通道 (RGB)
    if images.shape[-1] > 3:
        return images[:, :, :, :3]
    return images

def plot_meshes(
    meshes,
    faces,
    device,
    show: bool = True,
    save: str = None,
    rot: bool = False,
    colors=None,
):
    """
    Plot a set of meshes.
    """
    # images = renderer(meshes, faces, device, rot=rot, colors=colors)
    images = rendererPointCloud(meshes, device=device)
    fig = plt.figure(figsize=(10, 10))
    if len(meshes) == 16:
        nrows = 4
        ncols = 4
    elif len(meshes) == 4:
        nrows = 2
        ncols = 2
    else:
        ncols = len(meshes)
        nrows = 1

    gs = GridSpec(ncols=ncols, nrows=nrows)
    i = 0
    for line in range(nrows):
        for col in range(ncols):
            ax = fig.add_subplot(gs[line, col])
            if images[i].shape[0] == 1:
                ax.imshow(images[i][0, :, :].cpu().detach().numpy())
            else:
                ax.imshow(images[i].cpu().detach().numpy())
            plt.axis("off")
            i = i + 1
    if show:
        plt.show()
    if save is not None:
        plt.savefig(save)
        plt.close()
