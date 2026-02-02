"""
Utility Functions
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os


def denormalize(data: torch.Tensor, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """
    反归一化

    Args:
        data: 归一化的数据
        mean: 均值
        std: 标准差

    Returns:
        反归一化后的数据
    """
    if isinstance(data, torch.Tensor):
        data = data.cpu().numpy()

    return data * std + mean


def plot_training_history(train_losses: list, val_losses: list, save_path: str):
    """
    绘制训练历史

    Args:
        train_losses: 训练损失列表
        val_losses: 验证损失列表
        save_path: 保存路径
    """
    plt.figure(figsize=(14, 5))

    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Training Loss', linewidth=2, color='#2E86AB')
    plt.plot(val_losses, label='Validation Loss', linewidth=2, color='#A23B72')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss (MSE)', fontsize=12)
    plt.title('Training History (Log Scale)', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.yscale('log')

    plt.subplot(1, 2, 2)
    plt.plot(train_losses, label='Training Loss', linewidth=2, color='#2E86AB')
    plt.plot(val_losses, label='Validation Loss', linewidth=2, color='#A23B72')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss (MSE)', fontsize=12)
    plt.title('Training History (Linear Scale)', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Training history saved to: {save_path}")


def visualize_3d_results(coordinates: np.ndarray,
                         stress: dict,
                         strain: dict,
                         load: float,
                         save_path: str):
    """
    3D 可视化结果

    Args:
        coordinates: 坐标 (N, 3)
        stress: 应力字典
        strain: 应变字典
        load: 载荷值
        save_path: 保存路径
    """
    fig = plt.figure(figsize=(18, 5))

    # Von Mises 应力
    ax1 = fig.add_subplot(131, projection='3d')
    scatter1 = ax1.scatter(
        coordinates[:, 0], coordinates[:, 1], coordinates[:, 2],
        c=stress['von_mises'],
        cmap='jet', s=10, alpha=0.8
    )
    ax1.set_title(f'Von Mises Stress\nLoad = {load:.1f} MPa',
                  fontsize=12, fontweight='bold')
    ax1.set_xlabel('X (mm)', fontsize=10)
    ax1.set_ylabel('Y (mm)', fontsize=10)
    ax1.set_zlabel('Z (mm)', fontsize=10)
    cbar1 = plt.colorbar(scatter1, ax=ax1, pad=0.1, shrink=0.8)
    cbar1.set_label('Stress (MPa)', fontsize=10)

    # 最大主应力
    ax2 = fig.add_subplot(132, projection='3d')
    scatter2 = ax2.scatter(
        coordinates[:, 0], coordinates[:, 1], coordinates[:, 2],
        c=stress['max_principal'],
        cmap='jet', s=10, alpha=0.8
    )
    ax2.set_title(f'Max Principal Stress\nLoad = {load:.1f} MPa',
                  fontsize=12, fontweight='bold')
    ax2.set_xlabel('X (mm)', fontsize=10)
    ax2.set_ylabel('Y (mm)', fontsize=10)
    ax2.set_zlabel('Z (mm)', fontsize=10)
    cbar2 = plt.colorbar(scatter2, ax=ax2, pad=0.1, shrink=0.8)
    cbar2.set_label('Stress (MPa)', fontsize=10)

    # Mises 应变
    ax3 = fig.add_subplot(133, projection='3d')
    scatter3 = ax3.scatter(
        coordinates[:, 0], coordinates[:, 1], coordinates[:, 2],
        c=strain['mises'],
        cmap='jet', s=10, alpha=0.8
    )
    ax3.set_title(f'Mises Strain\nLoad = {load:.1f} MPa',
                  fontsize=12, fontweight='bold')
    ax3.set_xlabel('X (mm)', fontsize=10)
    ax3.set_ylabel('Y (mm)', fontsize=10)
    ax3.set_zlabel('Z (mm)', fontsize=10)
    cbar3 = plt.colorbar(scatter3, ax=ax3, pad=0.1, shrink=0.8)
    cbar3.set_label('Strain', fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"3D visualization saved to: {save_path}")


def visualize_contour(coordinates: np.ndarray,
                      stress: dict,
                      strain: dict,
                      load: float,
                      save_path: str):
    """
    2D 等高线可视化

    Args:
        coordinates: 坐标 (N, 3)
        stress: 应力字典
        strain: 应变字典
        load: 载荷值
        save_path: 保存路径
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    fields = [
        ('von_mises', stress['von_mises'], 'Von Mises Stress (MPa)'),
        ('max_principal', stress['max_principal'], 'Max Principal Stress (MPa)'),
        ('min_principal', stress['min_principal'], 'Min Principal Stress (MPa)'),
        ('mises', strain['mises'], 'Mises Strain'),
        ('max_principal', strain['max_principal'], 'Max Principal Strain'),
        ('min_principal', strain['min_principal'], 'Min Principal Strain')
    ]

    for idx, (name, data, label) in enumerate(fields):
        ax = axes[idx // 3, idx % 3]

        # XY 平面投影
        scatter = ax.scatter(
            coordinates[:, 0], coordinates[:, 1],
            c=data,
            cmap='jet', s=5, alpha=0.7
        )

        ax.set_title(f'{label}\nLoad = {load:.1f} MPa',
                     fontsize=11, fontweight='bold')
        ax.set_xlabel('X (mm)', fontsize=10)
        ax.set_ylabel('Y (mm)', fontsize=10)
        ax.set_aspect('equal', adjustable='box')
        ax.grid(True, alpha=0.3)

        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label(label, fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Contour visualization saved to: {save_path}")


def save_prediction_results(coordinates: np.ndarray,
                            stress: dict,
                            strain: dict,
                            load: float,
                            save_path: str):
    """
    保存预测结果

    Args:
        coordinates: 坐标
        stress: 应力字典
        strain: 应变字典
        load: 载荷值
        save_path: 保存路径
    """
    np.savez_compressed(
        save_path,
        load=load,
        coordinates=coordinates,
        von_mises_stress=stress['von_mises'],
        max_principal_stress=stress['max_principal'],
        min_principal_stress=stress['min_principal'],
        mid_principal_stress=stress['mid_principal'],
        pressure=stress['pressure'],
        inv3_stress=stress['inv3'],
        max_principal_strain=strain['max_principal'],
        min_principal_strain=strain['min_principal'],
        mid_principal_strain=strain['mid_principal'],
        mises_strain=strain['mises']
    )

    print(f"Prediction results saved to: {save_path}")