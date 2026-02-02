"""
DeepONet Model - PyTorch Implementation
"""

import torch
import torch.nn as nn


class DeepONetModel(nn.Module):
    """Deep Operator Network"""

    def __init__(self,
                 branch_input_dim: int = 1,
                 trunk_input_dim: int = 3,
                 output_dim: int = 10,
                 hidden_dim: int = 128,
                 num_layers: int = 5,
                 basis_functions: int = 100,
                 activation: str = 'relu',
                 dropout: float = 0.1):
        """
        初始化 DeepONet

        Args:
            branch_input_dim: Branch 网络输入维度（载荷）
            trunk_input_dim: Trunk 网络输入维度（坐标）
            output_dim: 输出维度（应力应变分量）
            hidden_dim: 隐藏层维度
            num_layers: 网络层数
            basis_functions: 基函数数量
            activation: 激活函数
            dropout: Dropout 比例
        """
        super(DeepONetModel, self).__init__()

        self.branch_input_dim = branch_input_dim
        self.trunk_input_dim = trunk_input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.basis_functions = basis_functions
        self.dropout = dropout

        # 激活函数
        if activation == 'tanh':
            self.activation = nn.Tanh()
        elif activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'gelu':
            self.activation = nn.GELU()
        else:
            raise ValueError(f"Unknown activation: {activation}")

        # Branch Network
        self.branch_net = self._build_branch_net()

        # Trunk Network
        self.trunk_net = self._build_trunk_net()

    def _build_branch_net(self) -> nn.Module:
        """构建 Branch 网络"""
        layers = []

        # 输入层
        layers.append(nn.Linear(self.branch_input_dim, self.hidden_dim))
        layers.append(nn.BatchNorm1d(self.hidden_dim))
        layers.append(self.activation)
        layers.append(nn.Dropout(self.dropout))

        # 隐藏层
        for _ in range(self.num_layers - 1):
            layers.append(nn.Linear(self.hidden_dim, self.hidden_dim))
            layers.append(nn.BatchNorm1d(self.hidden_dim))
            layers.append(self.activation)
            layers.append(nn.Dropout(self.dropout))

        # 输出层
        layers.append(nn.Linear(self.hidden_dim, self.basis_functions * self.output_dim))

        return nn.Sequential(*layers)

    def _build_trunk_net(self) -> nn.Module:
        """构建 Trunk 网络"""
        layers = []

        # 输入层
        layers.append(nn.Linear(self.trunk_input_dim, self.hidden_dim))
        layers.append(nn.BatchNorm1d(self.hidden_dim))
        layers.append(self.activation)
        layers.append(nn.Dropout(self.dropout))

        # 隐藏层
        for _ in range(self.num_layers - 1):
            layers.append(nn.Linear(self.hidden_dim, self.hidden_dim))
            layers.append(nn.BatchNorm1d(self.hidden_dim))
            layers.append(self.activation)
            layers.append(nn.Dropout(self.dropout))

        # 输出层
        layers.append(nn.Linear(self.hidden_dim, self.basis_functions * self.output_dim))

        return nn.Sequential(*layers)

    def forward(self, branch_input: torch.Tensor, trunk_input: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            branch_input: 载荷输入 (batch_size, 1)
            trunk_input: 坐标输入 (batch_size, 3)

        Returns:
            output: 应力应变预测 (batch_size, output_dim)
        """
        batch_size = branch_input.size(0)

        # Branch 网络输出
        branch_output = self.branch_net(branch_input)
        branch_output = branch_output.view(batch_size, self.output_dim, self.basis_functions)

        # Trunk 网络输出
        trunk_output = self.trunk_net(trunk_input)
        trunk_output = trunk_output.view(batch_size, self.output_dim, self.basis_functions)

        # 内积运算
        output = torch.sum(branch_output * trunk_output, dim=-1)

        return output