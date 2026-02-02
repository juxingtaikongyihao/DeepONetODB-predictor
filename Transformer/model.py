"""
Transformer Model for Stress-Strain Prediction
"""

import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    """位置编码"""

    def __init__(self, d_model: int, max_len: int = 5000):
        super(PositionalEncoding, self).__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1)]


class TransformerModel(nn.Module):
    """基于 Transformer 的应力应变预测模型"""

    def __init__(self,
                 branch_input_dim: int = 1,
                 trunk_input_dim: int = 3,
                 output_dim: int = 10,
                 d_model: int = 256,
                 nhead: int = 8,
                 num_encoder_layers: int = 6,
                 dim_feedforward: int = 1024,
                 dropout: float = 0.1):
        """
        初始化 Transformer 模型

        Args:
            branch_input_dim: 载荷输入维度
            trunk_input_dim: 坐标输入维度
            output_dim: 输出维度
            d_model: Transformer 模型维度
            nhead: 多头注意力头数
            num_encoder_layers: 编码器层数
            dim_feedforward: 前馈网络维度
            dropout: Dropout 比例
        """
        super(TransformerModel, self).__init__()

        self.d_model = d_model
        self.output_dim = output_dim

        # 载荷嵌入
        self.load_embedding = nn.Sequential(
            nn.Linear(branch_input_dim, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # 坐标嵌入
        self.coord_embedding = nn.Sequential(
            nn.Linear(trunk_input_dim, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # 位置编码
        self.pos_encoder = PositionalEncoding(d_model)

        # Transformer 编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=False
        )

        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_encoder_layers
        )

        # 输出层
        self.output_layer = nn.Sequential(
            nn.Linear(d_model, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, output_dim)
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

        # 位置编码
        combined = self.pos_encoder(combined)

        # Transformer 编码
        transformer_out = self.transformer_encoder(combined)

        # 移除序列维度
        transformer_out = transformer_out.squeeze(1)

        # 输出层
        output = self.output_layer(transformer_out)

        return output

