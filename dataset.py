"""
PyTorch Dataset for ODB Data
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import Tuple


class ODBDataset(Dataset):
    """ODB 数据集类"""

    def __init__(self,
                 branch_input: np.ndarray,
                 trunk_input: np.ndarray,
                 output: np.ndarray,
                 normalize: bool = True):
        """
        初始化数据集

        Args:
            branch_input: 载荷输入 (N, 1)
            trunk_input: 坐标输入 (N, 3)
            output: 应力应变输出 (N, 10)
            normalize: 是否归一化
        """
        self.branch_input = torch.FloatTensor(branch_input)
        self.trunk_input = torch.FloatTensor(trunk_input)
        self.output = torch.FloatTensor(output)

        self.normalize = normalize
        if normalize:
            self._compute_normalization()
            self._normalize_data()

    def _compute_normalization(self):
        """计算归一化参数"""
        self.branch_mean = self.branch_input.mean(dim=0)
        self.branch_std = self.branch_input.std(dim=0)

        self.trunk_mean = self.trunk_input.mean(dim=0)
        self.trunk_std = self.trunk_input.std(dim=0)

        self.output_mean = self.output.mean(dim=0)
        self.output_std = self.output.std(dim=0)

    def _normalize_data(self):
        """归一化数据"""
        self.branch_input = (self.branch_input - self.branch_mean) / (self.branch_std + 1e-8)
        self.trunk_input = (self.trunk_input - self.trunk_mean) / (self.trunk_std + 1e-8)
        self.output = (self.output - self.output_mean) / (self.output_std + 1e-8)

    def get_normalization_params(self) -> dict:
        """获取归一化参数"""
        if not self.normalize:
            return {}

        return {
            'branch_mean': self.branch_mean.numpy(),
            'branch_std': self.branch_std.numpy(),
            'trunk_mean': self.trunk_mean.numpy(),
            'trunk_std': self.trunk_std.numpy(),
            'output_mean': self.output_mean.numpy(),
            'output_std': self.output_std.numpy()
        }

    def __len__(self) -> int:
        return len(self.branch_input)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.branch_input[idx], self.trunk_input[idx], self.output[idx]


def create_dataloaders(data_path: str,
                       batch_size: int = 512,
                       val_split: float = 0.2,
                       num_workers: int = 4) -> Tuple[DataLoader, DataLoader, dict]:
    """
    创建数据加载器

    Args:
        data_path: 数据文件路径
        batch_size: 批次大小
        val_split: 验证集比例
        num_workers: 数据加载线程数

    Returns:
        train_loader, val_loader, normalization_params
    """
    # 加载数据
    data = np.load(data_path)
    branch_input = data['branch_input']
    trunk_input = data['trunk_input']
    output = data['output']

    # 划分训练集和验证集
    n_samples = len(branch_input)
    n_val = int(n_samples * val_split)
    n_train = n_samples - n_val

    indices = np.random.permutation(n_samples)
    train_indices = indices[:n_train]
    val_indices = indices[n_train:]

    # 创建数据集
    train_dataset = ODBDataset(
        branch_input[train_indices],
        trunk_input[train_indices],
        output[train_indices],
        normalize=True
    )

    # 使用训练集的归一化参数
    norm_params = train_dataset.get_normalization_params()

    val_dataset = ODBDataset(
        branch_input[val_indices],
        trunk_input[val_indices],
        output[val_indices],
        normalize=False
    )

    # 手动归一化验证集
    val_dataset.branch_input = (val_dataset.branch_input - torch.FloatTensor(norm_params['branch_mean'])) / (torch.FloatTensor(norm_params['branch_std']) + 1e-8)
    val_dataset.trunk_input = (val_dataset.trunk_input - torch.FloatTensor(norm_params['trunk_mean'])) / (torch.FloatTensor(norm_params['trunk_std']) + 1e-8)
    val_dataset.output = (val_dataset.output - torch.FloatTensor(norm_params['output_mean'])) / (torch.FloatTensor(norm_params['output_std']) + 1e-8)

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader, norm_params