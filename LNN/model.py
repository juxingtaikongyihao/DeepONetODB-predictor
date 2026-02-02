"""
Liquid Neural Network (LNN) for Stress-Strain Prediction
液态神经网络 - 基于连续时间 RNN
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LiquidTimeConstantCell(nn.Module):
    """液态神经网络单元（LTC Cell）"""

    def __init__(self, input_size: int, hidden_size: int):
        super(LiquidTimeConstantCell, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size

        # 时间常数网络
        self.tau_net = nn.Sequential(
            nn.Linear(input_size + hidden_size, hidden_size),
            nn.Sigmoid()
        )

        # 输入门
        self.input_gate = nn.Sequential(
            nn.Linear(input_size + hidden_size, hidden_size),
            nn.Sigmoid()
        )

        # 遗忘门
        self.forget_gate = nn.Sequential(
            nn.Linear(input_size + hidden_size, hidden_size),
            nn.Sigmoid()
        )

        # 候选状态
        self.candidate_net = nn.Sequential(
            nn.Linear(input_size + hidden_size, hidden_size),
            nn.Tanh()
        )

    def forward(self, x: torch.Tensor, h: torch.Tensor, dt: float = 0.1) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入 (batch_size, input_size)
            h: 隐藏状态 (batch_size, hidden_size)
            dt: 时间步长

        Returns:
            新的隐藏状态
        """
        combined = torch.cat([x, h], dim=-1)

        # 计算时间常数 (控制状态变化速度)
        tau = self.tau_net(combined) + 0.1  # 避免除零

        # 输入门和遗忘门
        i_gate = self.input_gate(combined)
        f_gate = self.forget_gate(combined)

        # 候选状态
        candidate = self.candidate_net(combined)

        # ODE 更新: dh/dt = (-h + candidate) / tau
        # 离散化: h_new = h + dt * ((-h + candidate) / tau) * i_gate * f_gate
        dh = ((-h + candidate) / tau) * i_gate * f_gate
        h_new = h + dt * dh

        return h_new


class LNNModel(nn.Module):
    """液态神经网络"""

    def __init__(self,
                 branch_input_dim: int = 1,
                 trunk_input_dim: int = 3,
                 output_dim: int = 10,
                 hidden_dim: int = 128,
                 num_layers: int = 3,
                 num_steps: int = 10,
                 dropout: float = 0.1):
        """
        初始化 LNN

        Args:
            branch_input_dim: 载荷输入维度
            trunk_input_dim: 坐标输入维度
            output_dim: 输出维度
            hidden_dim: 隐藏层维度
            num_layers: LTC 层数
            num_steps: 时间步数 (模拟连续时间的离散步数)
            dropout: Dropout 比例
        """
        super(LNNModel, self).__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_steps = num_steps

        # 输入嵌入
        self.load_embedding = nn.Sequential(
            nn.Linear(branch_input_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5)
        )

        self.coord_embedding = nn.Sequential(
            nn.Linear(trunk_input_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5)
        )

        # 输入投影
        self.input_proj = nn.Linear(128, hidden_dim)

        # LTC 层
        self.ltc_cells = nn.ModuleList([
            LiquidTimeConstantCell(hidden_dim, hidden_dim)
            for _ in range(num_layers)
        ])

        # 层归一化
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_layers)
        ])

        # Dropout
        self.dropout = nn.Dropout(dropout)

        # 输出层
        self.output_layer = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, output_dim)
        )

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

        # 嵌入
        load_embed = self.load_embedding(branch_input)
        coord_embed = self.coord_embedding(trunk_input)

        # 连接并投影
        combined = torch.cat([load_embed, coord_embed], dim=-1)
        x = self.input_proj(combined)

        # 初始化隐藏状态
        hidden_states = [torch.zeros(batch_size, self.hidden_dim, device=x.device)
                         for _ in range(self.num_layers)]

        # LTC 演化（模拟连续时间动力学）
        dt = 1.0 / self.num_steps
        for step in range(self.num_steps):
            for layer_idx in range(self.num_layers):
                if layer_idx == 0:
                    layer_input = x
                else:
                    layer_input = hidden_states[layer_idx - 1]

                # LTC 单元更新
                hidden_states[layer_idx] = self.ltc_cells[layer_idx](
                    layer_input,
                    hidden_states[layer_idx],
                    dt
                )

                # 层归一化
                hidden_states[layer_idx] = self.layer_norms[layer_idx](hidden_states[layer_idx])

                # Dropout (只在训练时)
                if self.training and layer_idx < self.num_layers - 1:
                    hidden_states[layer_idx] = self.dropout(hidden_states[layer_idx])

        # 使用最后一层的隐藏状态
        final_hidden = hidden_states[-1]

        # 输出层
        output = self.output_layer(final_hidden)

        return output
