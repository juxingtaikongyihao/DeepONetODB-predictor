"""
RNN Model for Stress-Strain Prediction
"""

import torch
import torch.nn as nn


class RNNModel(nn.Module):
    """基于 RNN 的应力应变预测模型"""

    def __init__(self,
                 branch_input_dim: int = 1,
                 trunk_input_dim: int = 3,
                 output_dim: int = 10,
                 hidden_dim: int = 128,
                 num_layers: int = 3,
                 dropout: float = 0.2,
                 bidirectional: bool = True):
        """
        初始化 RNN 模型

        Args:
            branch_input_dim: 载荷输入维度
            trunk_input_dim: 坐标输入维度
            output_dim: 输出维度
            hidden_dim: LSTM 隐藏层维度
            num_layers: LSTM 层数
            dropout: Dropout 比例
            bidirectional: 是否使用双向 LSTM
        """
        super(RNNModel, self).__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.output_dim = output_dim

        # 载荷嵌入
        self.load_embedding = nn.Sequential(
            nn.Linear(branch_input_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, 128),
            nn.LayerNorm(128),
            nn.ReLU()
        )

        # 坐标嵌入
        self.coord_embedding = nn.Sequential(
            nn.Linear(trunk_input_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, 128),
            nn.LayerNorm(128),
            nn.ReLU()
        )

        # LSTM 输入维度
        lstm_input_dim = 256

        # LSTM 层
        self.lstm = nn.LSTM(
            input_size=lstm_input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=True
        )

        # 输出层
        lstm_output_dim = hidden_dim * 2 if bidirectional else hidden_dim
        self.fc = nn.Sequential(
            nn.Linear(lstm_output_dim, 256),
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
        # 嵌入
        load_embed = self.load_embedding(branch_input)
        coord_embed = self.coord_embedding(trunk_input)

        # 连接
        combined = torch.cat([load_embed, coord_embed], dim=-1)

        # 添加序列维度
        combined = combined.unsqueeze(1)

        # LSTM
        lstm_out, _ = self.lstm(combined)

        # 移除序列维度
        lstm_out = lstm_out.squeeze(1)

        # 全连接层
        output = self.fc(lstm_out)

        return output

