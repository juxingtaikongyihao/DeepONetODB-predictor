"""
Transformer Configuration
"""

import os

class TransformerConfig:
    """Transformer 配置"""

    # 获取项目根目录
    _current_dir = os.path.dirname(os.path.abspath(__file__))
    _project_root = os.path.dirname(_current_dir)

    # 模型参数
    branch_input_dim = 1
    trunk_input_dim = 3
    output_dim = 10
    d_model = 256
    nhead = 8
    num_encoder_layers = 6
    dim_feedforward = 1024
    dropout = 0.1

    # 训练参数
    batch_size = 512
    epochs = 10
    learning_rate = 1e-4
    weight_decay = 1e-5
    val_split = 0.2

    # 数据参数（绝对路径）
    data_path = os.path.join(_project_root, '.odb_data', 'training_data.npz')

    # 保存参数（绝对路径）
    save_dir = os.path.join(_project_root, 'checkpoints', 'transformer')

    # 其他参数
    num_workers = 4
    device = 'cuda'