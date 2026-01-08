"""
Code for training Point-VQ-VAE (238 Vertices + 45 Joints)
"""

from torch.utils.data import DataLoader, Dataset
import torch
import torch.optim as optim
from tqdm import tqdm
from ..base import Train

from .follow_up import Follow
from ..model import MeshVQVAE # 实际使用时建议改为你定义的 PointVQVAE 类
from ..utils.mesh_render import plot_meshes, get_colors_from_meshes
from ..utils.eval import *
from statistics import mean
from loguru import logger
import os
import numpy as np


class PointVQVAE_Train(Train):
    def __init__(
        self,
        model: torch.nn.Module,
        training_data: Dataset,
        validation_data: Dataset,
        config_training: dict = None,
        faces=None,
        point_indices=None, # 新增：238个顶点的索引
        num_joints=45      # 新增：关节数量
    ):
        # Model
        self.model = model
        self.point_indices = point_indices
        self.num_joints = num_joints

        # Dataloader
        self.training_loader = DataLoader(
            training_data,
            batch_size=config_training["batch"],
            shuffle=True,
            pin_memory=True,
            num_workers=config_training["workers"],
            drop_last=True,
        )
        self.validation_loader = DataLoader(
            validation_data,
            batch_size=config_training["batch"],
            shuffle=True,
            pin_memory=True,
            num_workers=config_training["workers"],
            drop_last=True,
        )

        # Optimizer
        self.device = torch.device("cuda")
        self.model.to(self.device)
        self.optimizer = optim.Adam(
            self.model.parameters(), lr=config_training["lr"], amsgrad=False
        )
        self.train_steps = config_training["train_steps"]
        self.eval_steps = config_training["eval_steps"]

        # Config & Tracking
        self.config_training = config_training
        self.train_loss = []
        self.train_perplexity = []
        self.train_v2v = []
        self.validation_loss = []
        self.validation_v2v = []
        self.load_epoch = 0
        self.parameters = dict()
        self.follow = Follow("point_vqvae", dir_save="checkpoint")
        self.epochs = config_training["epochs"]

        # 可视化用
        self.f = faces

    def _prepare_data(self, data):
        verts, joints = data[0].to(self.device), data[1].to(self.device)
        
        # 确保 verts 是 [Batch, 6890, 3]
        if verts.dim() == 2: # 如果是 [6890, 3] 缺少 batch 维
            verts = verts.unsqueeze(0)
        
        # 提取 238 个顶点 -> [Batch, 238, 3]
        verts_subset = verts[:, self.point_indices, :]
        
        # 确保 joints 是 [Batch, 45, 3]
        if joints.dim() == 2:
            # 如果你的 joints 是 [Batch, 135] (45*3)，需要 reshape
            # 如果是单个样本 [45, 3]，需要 unsqueeze(0)
            if joints.shape[0] == self.num_joints: # 说明是 [45, 3]
                joints = joints.unsqueeze(0)
            else:
                joints = joints.view(-1, self.num_joints, 3)

        # 在点的维度（dim=1）进行拼接
        combined = torch.cat([verts_subset, joints], dim=1) 
        # 最终目标: [Batch, 283, 3]
        return combined

    def fit(self):
        logger.add(os.path.join(self.follow.path, "train.log"), level="INFO", colorize=False)
        logger.info("Start to train Point-VQ-VAE (238V + 45J)")
        self.model.train()
        
        num_training_updates = len(self.training_loader) * self.epochs
        i = self.load_epoch
        
        while i < num_training_updates:
            for batch in self.training_loader:
                # 预处理数据：提取顶点并拼接关节
                combined_data = self._prepare_data(batch)
                
                self.optimizer.zero_grad()
                vq_loss, data_recon, perplexity = self.model(combined_data)
                
                # 计算重构误差 (283个点的平均误差)
                recon_error = v2v(combined_data, data_recon)
                loss = recon_error + vq_loss
                
                loss.backward()
                self.optimizer.step()
                
                # 记录状态
                self.train_loss.append(loss.item())
                self.train_perplexity.append(perplexity.item())
                self.train_v2v.append(1000 * recon_error.item())
                i += 1

                # 验证逻辑
                if i % self.train_steps == 0:
                    self._run_validation(i)
                    self.model.train()

    def _run_validation(self, step_idx):
        self.model.eval()
        with torch.no_grad():
            j = 0
            for batch in self.validation_loader:
                if j >= self.eval_steps: break
                
                combined_val = self._prepare_data(batch)
                vq_loss_val, recon_val, _ = self.model(combined_val)
                
                recon_err_val = v2v(combined_val, recon_val)
                self.validation_loss.append((recon_err_val + vq_loss_val).item())
                self.validation_v2v.append(1000 * recon_err_val.item())
                j += 1

            logger.info(
                f"Iter {step_idx} | Train V2V: {mean(self.train_v2v[-self.train_steps:]):.2f} "
                f"| Val V2V: {mean(self.validation_v2v[-self.eval_steps:]):.2f}"
            )
            
            # 保存模型
            self.parameters = {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "epoch": step_idx,
                "loss": mean(self.validation_loss[-self.eval_steps:]),
            }
            self.follow(epoch=step_idx, parameters=self.parameters, 
                        loss_train=mean(self.train_loss[-self.train_steps:]),
                        loss_validation=mean(self.validation_loss[-self.eval_steps:]))

    # Test 及其他方法同理，需调用 _prepare_data ...
    def one_epoch(self):
        """
        实现基类要求的单轮训练逻辑
        """
        self.model.train()
        total_loss = 0
        for batch in tqdm(self.training_loader, desc="One Epoch"):
            combined_data = self._prepare_data(batch)
            self.optimizer.zero_grad()
            vq_loss, data_recon, perplexity = self.model(combined_data)
            recon_error = v2v(combined_data, data_recon)
            loss = recon_error + vq_loss
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
        return total_loss / len(self.training_loader)

    def test(self):
        """
        实现基类要求的测试逻辑
        """
        self.model.eval()
        recon_list = []
        with torch.no_grad():
            for batch in tqdm(self.validation_loader, desc="Testing"):
                combined_val = self._prepare_data(batch)
                _, data_recon, _ = self.model(combined_val)
                # 计算 1000倍的重构误差（通常用于论文指标，单位mm）
                recon_error = v2v(combined_val, data_recon)
                recon_list.append(1000 * recon_error.item())
        
        avg_err = mean(recon_list) if recon_list else 0
        logger.info(f"Test Average V2V error: {avg_err:.4f}")
        return avg_err

    def load(self, path: str = "", optimizer: bool = True):
        """
        实现基类要求的模型加载逻辑
        """
        if not os.path.exists(path):
            logger.warning(f"Checkpoint path {path} does not exist.")
            return
            
        logger.info(f"Loading checkpoint from {path}")
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model"])
        if optimizer and "optimizer" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.load_epoch = checkpoint.get("epoch", 0)
        logger.info(f"Model loaded. Resume from epoch {self.load_epoch}")