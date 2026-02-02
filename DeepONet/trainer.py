"""
DeepONet Trainer - Python 3.13 Compatible
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import os
import sys
from tqdm import tqdm
import json

# 添加项目根目录到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)

if project_root not in sys.path:
    sys.path.insert(0, project_root)
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

# 只在主进程打印标题
if __name__ == "__main__":
    print("=" * 60)
    print("DeepONet Trainer")
    print("=" * 60)
    print(f"Python: {sys.version}")
    print(f"PyTorch: {torch.__version__}")
    print(f"项目根目录: {project_root}")
    print(f"当前目录: {current_dir}")
    print("=" * 60)

# 导入项目模块
from dataset import create_dataloaders
from utils import plot_training_history
from model import DeepONetModel
from config import DeepONetConfig


class DeepONetTrainer:
    """DeepONet 训练器"""

    def __init__(self, config):
        """初始化训练器"""
        self.config = config

        # 设置设备
        self.device = torch.device(config.device if torch.cuda.is_available() else 'cpu')
        print(f"\n使用设备: {self.device}")

        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"CUDA 版本: {torch.version.cuda}")
        else:
            print("警告: 未检测到 GPU，使用 CPU 训练（速度会很慢）")

        # 创建数据加载器
        print("\n加载数据...")

        if not os.path.exists(config.data_path):
            print(f"错误: 数据文件不存在: {config.data_path}")
            print(f"请确保 extracted_data 文件夹在项目根目录")
            sys.exit(1)

        # Windows 下禁用多进程避免重复打印
        actual_num_workers = 0 if sys.platform == 'win32' else config.num_workers

        self.train_loader, self.val_loader, self.norm_params = create_dataloaders(
            config.data_path,
            batch_size=config.batch_size,
            val_split=config.val_split,
            num_workers=actual_num_workers
        )

        print(f"训练批次: {len(self.train_loader)}")
        print(f"验证批次: {len(self.val_loader)}")

        # 创建模型
        print("\n构建 DeepONet 模型...")
        self.model = DeepONetModel(
            branch_input_dim=config.branch_input_dim,
            trunk_input_dim=config.trunk_input_dim,
            output_dim=config.output_dim,
            hidden_dim=config.hidden_dim,
            num_layers=config.num_layers,
            basis_functions=config.basis_functions,
            activation=config.activation,
            dropout=config.dropout
        ).to(self.device)

        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"模型参数量: {total_params:,}")

        # 损失函数
        self.criterion = nn.MSELoss()

        # 优化器
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )

        # 学习率调度器
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=15
        )

        # 历史记录
        self.train_losses = []
        self.val_losses = []
        self.learning_rates = []
        self.best_val_loss = float('inf')

        # 创建保存目录
        os.makedirs(config.save_dir, exist_ok=True)

        # 保存归一化参数
        np.savez(
            os.path.join(config.save_dir, 'normalization_params.npz'),
            **self.norm_params
        )
        print(f"归一化参数已保存到: {config.save_dir}")

    def train_epoch(self):
        """训练一个 epoch"""
        self.model.train()
        total_loss = 0.0

        pbar = tqdm(self.train_loader, desc='训练中')
        for branch, trunk, target in pbar:
            branch = branch.to(self.device)
            trunk = trunk.to(self.device)
            target = target.to(self.device)

            self.optimizer.zero_grad()
            output = self.model(branch, trunk)
            loss = self.criterion(output, target)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix({'损失': f'{loss.item():.6f}'})

        return total_loss / len(self.train_loader)

    def validate(self):
        """验证"""
        self.model.eval()
        total_loss = 0.0

        with torch.no_grad():
            for branch, trunk, target in tqdm(self.val_loader, desc='验证中'):
                branch = branch.to(self.device)
                trunk = trunk.to(self.device)
                target = target.to(self.device)

                output = self.model(branch, trunk)
                loss = self.criterion(output, target)

                total_loss += loss.item()

        return total_loss / len(self.val_loader)

    def train(self):
        """训练模型"""
        print(f"\n{'=' * 60}")
        print(f"开始 DeepONet 训练")
        print(f"{'=' * 60}\n")

        for epoch in range(1, self.config.epochs + 1):
            print(f"\n第 {epoch}/{self.config.epochs} 轮")
            print("-" * 50)

            train_loss = self.train_epoch()
            self.train_losses.append(train_loss)

            val_loss = self.validate()
            self.val_losses.append(val_loss)

            current_lr = self.optimizer.param_groups[0]['lr']
            self.learning_rates.append(current_lr)

            old_lr = current_lr
            self.scheduler.step(val_loss)
            new_lr = self.optimizer.param_groups[0]['lr']

            if old_lr != new_lr:
                print(f"学习率调整: {old_lr:.2e} → {new_lr:.2e}")

            print(f"\n训练损失: {train_loss:.6f}, 验证损失: {val_loss:.6f}, 学习率: {current_lr:.2e}")

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint('best_model.pth', epoch, val_loss)
                print(f"✓ 最佳模型已保存！(验证损失: {val_loss:.6f})")

            if epoch % 50 == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch}.pth', epoch, val_loss)
                print(f"检查点已保存: checkpoint_epoch_{epoch}.pth")

        print(f"\n{'=' * 60}")
        print("训练完成！")
        print(f"最佳验证损失: {self.best_val_loss:.6f}")
        print(f"{'=' * 60}\n")

        self.save_history()
        plot_training_history(
            self.train_losses,
            self.val_losses,
            os.path.join(self.config.save_dir, 'training_history.png')
        )

    def save_checkpoint(self, filename, epoch, val_loss):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'val_loss': val_loss,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'learning_rates': self.learning_rates,
            'config': vars(self.config)
        }

        path = os.path.join(self.config.save_dir, filename)
        torch.save(checkpoint, path)

    def save_history(self):
        """保存训练历史"""
        history = {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'learning_rates': self.learning_rates
        }

        path = os.path.join(self.config.save_dir, 'training_history.json')
        with open(path, 'w') as f:
            json.dump(history, f, indent=4)

        print(f"训练历史已保存到: {path}")


def main():
    """主函数"""
    try:
        config = DeepONetConfig()
        trainer = DeepONetTrainer(config)
        trainer.train()
    except Exception as e:
        print(f"\n训练过程中出错: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()