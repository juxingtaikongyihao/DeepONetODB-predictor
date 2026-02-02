"""
完整预测脚本 - ABAQUS风格（Z轴垂直向上版本）
- 自动识别范围最大的轴并设为Z轴（垂直向上）
- 真正的三维曲面显示
"""

import torch
import numpy as np
import os
import sys
from scipy.io import savemat
import pickle

project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)


# ============================================================
# 数据加载
# ============================================================

def load_mesh_and_coordinates():
    """加载网格数据（节点坐标 + 单元连接）"""

    # 加载节点坐标
    coords_methods = [
        os.path.join(project_root, '.odb_data', 'mesh_data', 'node_coordinates.npy'),
        os.path.join(project_root, '.odb_data', 'example_coordinates.npy'),
    ]

    coordinates = None
    for coords_path in coords_methods:
        if os.path.exists(coords_path):
            print(f"从 {os.path.basename(coords_path)} 加载坐标...")
            coordinates = np.load(coords_path)
            break

    # 备用：从 samples.pkl 加载
    if coordinates is None:
        samples_path = os.path.join(project_root, '.odb_data', 'samples.pkl')
        if os.path.exists(samples_path):
            print("从 samples.pkl 加载坐标...")
            with open(samples_path, 'rb') as f:
                samples = pickle.load(f)
            first_load = sorted(samples.keys())[0]
            coordinates = samples[first_load]['coordinates']

    if coordinates is None:
        raise FileNotFoundError(
            "未找到坐标文件！\n"
            "请先运行: abaqus python odb_data_extractor_complete.py"
        )

    print(f"✓ 加载节点: {coordinates.shape[0]} 个")

    # 检查原始坐标范围
    print(f"\n原始坐标范围:")
    print(f"  列1: [{coordinates[:, 0].min():.2f}, {coordinates[:, 0].max():.2f}]")
    print(f"  列2: [{coordinates[:, 1].min():.2f}, {coordinates[:, 1].max():.2f}]")
    print(f"  列3: [{coordinates[:, 2].min():.2f}, {coordinates[:, 2].max():.2f}]")

    # 判断范围最大的轴
    ranges = [
        coordinates[:, 0].max() - coordinates[:, 0].min(),
        coordinates[:, 1].max() - coordinates[:, 1].min(),
        coordinates[:, 2].max() - coordinates[:, 2].min()
    ]

    max_range_idx = ranges.index(max(ranges))
    print(f"\n检测到列{max_range_idx+1}范围最大 ({ranges[max_range_idx]:.2f})")
    print(f"将列{max_range_idx+1}设置为Z轴（垂直向上）")

    # 转换坐标，使范围最大的轴成为Z轴（第3列）
    if max_range_idx == 0:
        # 第1列最大 → X, Y, Z → Y, Z, X
        print("执行坐标转换: [列1, 列2, 列3] → [列2, 列3, 列1]")
        coordinates = np.column_stack([
            coordinates[:, 1],  # X ← 原列2
            coordinates[:, 2],  # Y ← 原列3
            coordinates[:, 0]   # Z ← 原列1 (最大范围)
        ])
    elif max_range_idx == 1:
        # 第2列最大 → X, Y, Z → X, Z, Y
        print("执行坐标转换: [列1, 列2, 列3] → [列1, 列3, 列2]")
        coordinates = np.column_stack([
            coordinates[:, 0],  # X ← 原列1
            coordinates[:, 2],  # Y ← 原列3
            coordinates[:, 1]   # Z ← 原列2 (最大范围)
        ])
    else:
        # 第3列最大，无需转换
        print("列3已经是范围最大的轴，无需转换")

    print(f"\n转换后坐标范围 (Z轴垂直向上):")
    print(f"  X: [{coordinates[:, 0].min():.2f}, {coordinates[:, 0].max():.2f}]")
    print(f"  Y: [{coordinates[:, 1].min():.2f}, {coordinates[:, 1].max():.2f}]")
    print(f"  Z (↑): [{coordinates[:, 2].min():.2f}, {coordinates[:, 2].max():.2f}]")

    # 加载单元连接
    elements_path = os.path.join(project_root, '.odb_data', 'mesh_data', 'element_connectivity.npy')
    elements = None

    if os.path.exists(elements_path):
        elements = np.load(elements_path)
        print(f"\n✓ 加载单元: {elements.shape[0]} 个")
    else:
        print("\n⚠ 未找到单元连接文件")

    return coordinates, elements


def load_model(model_type: str, checkpoint_path: str, device):
    """加载指定模型"""

    checkpoint = torch.load(checkpoint_path, map_location=device)

    if model_type == 'deeponet':
        from DeepONet.model import DeepONetModel
        from DeepONet.config import DeepONetConfig
        config = DeepONetConfig()

        for key, value in checkpoint['config'].items():
            if hasattr(config, key):
                setattr(config, key, value)

        model = DeepONetModel(
            branch_input_dim=config.branch_input_dim,
            trunk_input_dim=config.trunk_input_dim,
            output_dim=config.output_dim,
            hidden_dim=config.hidden_dim,
            num_layers=config.num_layers,
            basis_functions=config.basis_functions,
            activation=config.activation,
            dropout=config.dropout
        )

    elif model_type == 'rnn':
        from RNN.model import RNNModel
        from RNN.config import RNNConfig
        config = RNNConfig()

        for key, value in checkpoint['config'].items():
            if hasattr(config, key):
                setattr(config, key, value)

        model = RNNModel(
            branch_input_dim=config.branch_input_dim,
            trunk_input_dim=config.trunk_input_dim,
            output_dim=config.output_dim,
            hidden_dim=config.hidden_dim,
            num_layers=config.num_layers,
            dropout=config.dropout,
            bidirectional=config.bidirectional
        )

    elif model_type == 'transformer':
        from Transformer.model import TransformerModel
        from Transformer.config import TransformerConfig
        config = TransformerConfig()

        for key, value in checkpoint['config'].items():
            if hasattr(config, key):
                setattr(config, key, value)

        model = TransformerModel(
            branch_input_dim=config.branch_input_dim,
            trunk_input_dim=config.trunk_input_dim,
            output_dim=config.output_dim,
            d_model=config.d_model,
            nhead=config.nhead,
            num_encoder_layers=config.num_encoder_layers,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout
        )

    elif model_type == 'lnn':
        from LNN.model import LNNModel
        from LNN.config import LNNConfig
        config = LNNConfig()

        for key, value in checkpoint['config'].items():
            if hasattr(config, key):
                setattr(config, key, value)

        model = LNNModel(
            branch_input_dim=config.branch_input_dim,
            trunk_input_dim=config.trunk_input_dim,
            output_dim=config.output_dim,
            hidden_dim=config.hidden_dim,
            num_layers=config.num_layers,
            num_steps=config.num_steps,
            dropout=config.dropout
        )

    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    return model, config, checkpoint


# ============================================================
# 预测器
# ============================================================

class CompletePredictor:
    """完整预测器 - ABAQUS风格"""

    def __init__(self, model_type: str, checkpoint_path: str):
        """初始化预测器"""
        self.model_type = model_type.upper()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 加载模型
        self.model, self.config, checkpoint = load_model(model_type, checkpoint_path, self.device)

        print(f"\n✓ {self.model_type} 模型加载成功")
        print(f"  训练轮次: {checkpoint['epoch']}, 验证损失: {checkpoint['val_loss']:.6f}")

        # 加载归一化参数
        norm_path = os.path.join(self.config.save_dir, 'normalization_params.npz')
        self.norm_params = dict(np.load(norm_path)) if os.path.exists(norm_path) else None

        # 加载网格和坐标
        self.coordinates, self.elements = load_mesh_and_coordinates()

        print("\n✓ 使用 Z 轴朝上的坐标系")

    def normalize_input(self, branch_input, trunk_input):
        """归一化输入"""
        if self.norm_params is None:
            return branch_input, trunk_input

        branch_std = np.where(self.norm_params['branch_std'] == 0, 1.0, self.norm_params['branch_std'])
        trunk_std = np.where(self.norm_params['trunk_std'] == 0, 1.0, self.norm_params['trunk_std'])

        branch_norm = (branch_input - self.norm_params['branch_mean']) / branch_std
        trunk_norm = (trunk_input - self.norm_params['trunk_mean']) / trunk_std

        return branch_norm, trunk_norm

    def denormalize_output(self, output):
        """反归一化输出"""
        if self.norm_params is None:
            return output
        return output * self.norm_params['output_std'] + self.norm_params['output_mean']

    def predict(self, load: float) -> dict:
        """预测指定载荷下的应力应变"""
        print(f"\n正在预测载荷 {load:.2f} MPa...")

        n_points = self.coordinates.shape[0]
        branch_input = np.full((n_points, 1), load, dtype=np.float32)
        trunk_input = self.coordinates.astype(np.float32)

        # 归一化
        branch_input, trunk_input = self.normalize_input(branch_input, trunk_input)

        # 转张量
        branch_tensor = torch.from_numpy(branch_input).to(self.device)
        trunk_tensor = torch.from_numpy(trunk_input).to(self.device)

        # 预测
        with torch.no_grad():
            output = self.model(branch_tensor, trunk_tensor)

        # 反归一化
        predictions = output.cpu().numpy()
        predictions = self.denormalize_output(predictions)

        # 整理结果（Z轴朝上）
        results = {
            'model_type': self.model_type,
            'load': load,
            'nodes': self.coordinates,
            'X': self.coordinates[:, 0],
            'Y': self.coordinates[:, 1],
            'Z': self.coordinates[:, 2],  # Z轴朝上（高度）
            # 应力
            'stress_vonMises': predictions[:, 0],
            'stress_maxPrincipal': predictions[:, 1],
            'stress_minPrincipal': predictions[:, 2],
            'stress_midPrincipal': predictions[:, 3],
            'stress_pressure': predictions[:, 4],
            'stress_inv3': predictions[:, 5],
            # 应变
            'strain_maxPrincipal': predictions[:, 6],
            'strain_minPrincipal': predictions[:, 7],
            'strain_midPrincipal': predictions[:, 8],
            'strain_mises': predictions[:, 9]
        }

        # 添加单元连接
        if self.elements is not None:
            results['elements'] = self.elements + 1

        print(f"✓ 预测完成！")
        print(f"  节点数: {n_points}")
        if self.elements is not None:
            print(f"  单元数: {len(self.elements)}")
        print(f"  Von Mises 应力: {results['stress_vonMises'].min():.2f} ~ {results['stress_vonMises'].max():.2f} MPa")

        return results

    def save_separate_plots(self, results: dict, output_dir: str):
        """保存单独的云图文件"""
        os.makedirs(output_dir, exist_ok=True)

        load = results['load']
        model_name = results['model_type'].lower()
        has_elements = 'elements' in results

        # 定义所有云图
        plots = {
            'stress_vonMises': ('Von Mises Stress', 'MPa'),
            'stress_maxPrincipal': ('Max Principal Stress', 'MPa'),
            'stress_minPrincipal': ('Min Principal Stress', 'MPa'),
            'stress_midPrincipal': ('Mid Principal Stress', 'MPa'),
            'stress_pressure': ('Pressure', 'MPa'),
            'strain_mises': ('Mises Strain', ''),
            'strain_maxPrincipal': ('Max Principal Strain', ''),
            'strain_minPrincipal': ('Min Principal Strain', ''),
            'strain_midPrincipal': ('Mid Principal Strain', ''),
        }

        print(f"\n生成单独云图文件...")

        for field_name, (title, unit) in plots.items():
            # 保存 .mat 文件
            mat_data = {
                'X': results['X'],
                'Y': results['Y'],
                'Z': results['Z'],
                'data': results[field_name],
                'nodes': results['nodes'],
                'title': title,
                'unit': unit,
                'load': load,
                'model': model_name
            }

            if has_elements:
                mat_data['elements'] = results['elements']

            mat_file = f'{output_dir}/{model_name}_{field_name}_load{load:.0f}MPa.mat'
            savemat(mat_file, mat_data)

            # 生成 MATLAB 脚本
            matlab_script = self._generate_matlab_script(
                model_name, field_name, title, unit, load, has_elements
            )

            script_file = f'{output_dir}/plot_{model_name}_{field_name}.m'
            with open(script_file, 'w', encoding='utf-8') as f:
                f.write(matlab_script)

            print(f"  ✓ {title}")

        # 生成总览脚本
        self._generate_overview_script(output_dir, model_name, load, plots)

        print(f"\n✓ 已生成所有文件到: {output_dir}")

        return output_dir

    def _generate_matlab_script(self, model_name, field_name, title, unit, load, has_elements):
        """生成单个云图的 MATLAB 脚本（Z轴垂直向上）"""

        if has_elements:
            plot_code = """
%% 提取三角形面
elements = data.elements;
tri_faces = [];

fprintf('处理网格单元...\\n');
for i = 1:size(elements, 1)
    elem = elements(i, :);
    elem = elem(elem > 0);
    n = length(elem);
    
    if n == 3
        tri_faces = [tri_faces; elem];
    elseif n == 4
        tri_faces = [tri_faces; elem([1 2 3]); elem([1 3 4]); elem([2 3 4]); elem([1 2 4])];
    elseif n == 6
        tri_faces = [tri_faces; elem([1 2 3])];
    elseif n == 8
        tri_faces = [tri_faces; elem([1 2 3 4]); elem([5 6 7 8]); ...
                                 elem([1 2 6 5]); elem([3 4 8 7]); ...
                                 elem([1 4 8 5]); elem([2 3 7 6])];
    elseif n >= 3
        tri_faces = [tri_faces; elem(1:3)];
    end
end

% 转换为三角形
tri_final = [];
for i = 1:size(tri_faces, 1)
    face = tri_faces(i, :);
    face = face(face > 0);
    if length(face) == 3
        tri_final = [tri_final; face];
    elseif length(face) == 4
        tri_final = [tri_final; face([1 2 3]); face([1 3 4])];
    end
end

fprintf('✓ 生成 %d 个三角形面\\n', size(tri_final, 1));
h = trisurf(tri_final, data.X, data.Y, data.Z, data.data, ...
        'EdgeColor', 'none', 'FaceColor', 'interp', 'FaceLighting', 'gouraud');
"""
        else:
            plot_code = """
%% 生成三维曲面
fprintf('生成三维曲面...\\n');
try
    DT = delaunayTriangulation(data.X, data.Y, data.Z);
    [K, ~] = convexHull(DT);
    h = trisurf(K, data.X, data.Y, data.Z, data.data, ...
            'EdgeColor', 'none', 'FaceColor', 'interp', 'FaceLighting', 'gouraud');
    fprintf('✓ Delaunay三角剖分\\n');
catch
    h = scatter3(data.X, data.Y, data.Z, 50, data.data, 'filled');
    fprintf('⚠ 使用散点显示\\n');
end
"""

        script = f"""% {title} - {model_name.upper()}
% Load: {load:.2f} MPa
% Z-axis: Vertical (Height)

clear; clc; close all;

%% 加载数据
fprintf('====================================\\n');
fprintf('加载数据...\\n');
data = load('{model_name}_{field_name}_load{load:.0f}MPa.mat');

fprintf('模型: {model_name.upper()}\\n');
fprintf('载荷: %.2f MPa\\n', data.load);
fprintf('节点数: %d\\n', length(data.X));
fprintf('\\n坐标范围:\\n');
fprintf('  X: [%.2f, %.2f]\\n', min(data.X), max(data.X));
fprintf('  Y: [%.2f, %.2f]\\n', min(data.Y), max(data.Y));
fprintf('  Z: [%.2f, %.2f] (垂直向上)\\n', min(data.Z), max(data.Z));
fprintf('====================================\\n\\n');

%% 创建图形
figure('Name', '{title}', ...
       'Position', [100, 100, 1400, 1000], ...
       'Color', 'white');

{plot_code}

%% 渲染设置
set(h, 'AmbientStrength', 0.4, 'DiffuseStrength', 0.6);
set(h, 'SpecularStrength', 0.3, 'SpecularExponent', 10);
set(h, 'BackFaceLighting', 'reverselit');

%% 色标设置
colormap(jet);
caxis([min(data.data), max(data.data)]);
cb = colorbar;
cb.Label.String = '{title} ({unit})';
cb.Label.FontSize = 12;
cb.Label.FontWeight = 'bold';

%% 标题和标签
title('{title} - Load: {load:.2f} MPa', 'FontSize', 16, 'FontWeight', 'bold');
xlabel('X', 'FontSize', 14, 'FontWeight', 'bold');
ylabel('Y', 'FontSize', 14, 'FontWeight', 'bold');
zlabel('Z (Vertical ↑)', 'FontSize', 14, 'FontWeight', 'bold', 'Color', [0 0.5 0]);

%% 视角设置（Z轴垂直向上）
view(3);
axis equal vis3d tight;
set(gca, 'ZDir', 'normal');  % Z轴向上
view(37.5, 30);  % 等轴测视角

%% 网格和外观
grid on;
box on;
set(gca, 'BoxStyle', 'full', 'LineWidth', 1.2);
set(gca, 'Color', [0.94 0.94 0.94]);
set(gca, 'FontSize', 11);

%% 光照
lighting gouraud;
material dull;
camlight('headlight');
camlight('right');
camlight('left');
light('Position', [0 0 1], 'Style', 'infinite');

%% 交互控制
rotate3d on;
zoom on;

%% 工具栏按钮
toolbar = findall(gcf, 'Type', 'uitoolbar');
if ~isempty(toolbar)
    uipushtool(toolbar(1), 'CData', rand(16,16,3), ...
        'TooltipString', 'Isometric', 'ClickedCallback', @(~,~) view(37.5, 30));
    uipushtool(toolbar(1), 'CData', rand(16,16,3), ...
        'TooltipString', 'Front', 'ClickedCallback', @(~,~) view(0, 0));
    uipushtool(toolbar(1), 'CData', rand(16,16,3), ...
        'TooltipString', 'Side', 'ClickedCallback', @(~,~) view(90, 0));
    uipushtool(toolbar(1), 'CData', rand(16,16,3), ...
        'TooltipString', 'Top', 'ClickedCallback', @(~,~) view(0, 90));
end

%% 坐标轴参考
hold on;
quiver3(min(data.X), min(data.Y), min(data.Z), ...
        (max(data.X)-min(data.X))*0.12, 0, 0, 'r', 'LineWidth', 2.5, 'MaxHeadSize', 0.5);
text(min(data.X) + (max(data.X)-min(data.X))*0.15, min(data.Y), min(data.Z), ...
     'X', 'FontSize', 13, 'FontWeight', 'bold', 'Color', 'r');

quiver3(min(data.X), min(data.Y), min(data.Z), ...
        0, (max(data.Y)-min(data.Y))*0.12, 0, 'b', 'LineWidth', 2.5, 'MaxHeadSize', 0.5);
text(min(data.X), min(data.Y) + (max(data.Y)-min(data.Y))*0.15, min(data.Z), ...
     'Y', 'FontSize', 13, 'FontWeight', 'bold', 'Color', 'b');

quiver3(min(data.X), min(data.Y), min(data.Z), ...
        0, 0, (max(data.Z)-min(data.Z))*0.12, 'g', 'LineWidth', 3.5, 'MaxHeadSize', 0.5);
text(min(data.X), min(data.Y), min(data.Z) + (max(data.Z)-min(data.Z))*0.15, ...
     'Z↑', 'FontSize', 15, 'FontWeight', 'bold', 'Color', 'g');
hold off;

%% 统计信息
fprintf('\\n========================================\\n');
fprintf('{title} 统计\\n');
fprintf('========================================\\n');
fprintf('  最小值: %.6e {unit}\\n', min(data.data));
fprintf('  最大值: %.6e {unit}\\n', max(data.data));
fprintf('  平均值: %.6e {unit}\\n', mean(data.data));
fprintf('  标准差: %.6e {unit}\\n', std(data.data));
fprintf('========================================\\n');
fprintf('\\n✓ Z轴垂直向上的三维云图显示完成！\\n');
"""
        return script

    def _generate_overview_script(self, output_dir, model_name, load, plots):
        """生成总览脚本"""

        overview_script = f"""% 云图总览 - {model_name.upper()}
% Load: {load:.2f} MPa
% Z-axis: Vertical

clear; clc; close all;

fprintf('\\n========================================\\n');
fprintf('{model_name.upper()} Results Visualization\\n');
fprintf('Load: {load:.2f} MPa\\n');
fprintf('Z-axis: Vertical\\n');
fprintf('========================================\\n\\n');

fprintf('Available:\\n');
"""

        for idx, (field_name, (title, _)) in enumerate(plots.items(), 1):
            overview_script += f"fprintf('  {idx}. {title}\\n');\n"

        overview_script += f"""fprintf('  0. All\\n');

choice = input('\\nSelect [0-{len(plots)}]: ', 's');

switch choice
"""

        for idx, field_name in enumerate(plots.keys(), 1):
            overview_script += f"    case '{idx}'\n"
            overview_script += f"        plot_{model_name}_{field_name};\n"

        overview_script += """    case '0'
        fprintf('\\nGenerating all...\\n');
"""

        for field_name in plots.keys():
            overview_script += f"        plot_{model_name}_{field_name};\n"
            overview_script += f"        pause(0.5);\n"

        overview_script += """        fprintf('\\n✓ Complete\\n');
    otherwise
        fprintf('\\nInvalid\\n');
end
"""

        overview_file = f'{output_dir}/visualize_{model_name}.m'
        with open(overview_file, 'w', encoding='utf-8') as f:
            f.write(overview_script)


# ============================================================
# 主程序
# ============================================================

def main():
    """主程序"""
    print("=" * 80)
    print(" " * 8 + "深度学习应力应变预测 - Z轴垂直向上")
    print("=" * 80)

    models = {
        '1': ('deeponet', 'DeepONet'),
        '2': ('rnn', 'RNN'),
        '3': ('transformer', 'Transformer'),
        '4': ('lnn', 'LNN')
    }

    available = {}
    print("\n检查可用模型...")
    for key, (model_name, display_name) in models.items():
        checkpoint_path = f'checkpoints/{model_name}/best_model.pth'
        if os.path.exists(checkpoint_path):
            available[key] = (model_name, display_name, checkpoint_path)
            print(f"  ✓ {display_name}")

    if not available:
        print("\n❌ 错误: 未找到训练好的模型！")
        return

    print("\n" + "=" * 80)
    print("请选择预测模型:")
    for key in sorted(available.keys()):
        _, display_name, _ = available[key]
        print(f"  {key}. {display_name}")

    while True:
        choice = input(f"\n请输入编号 (默认: 1): ").strip()
        if not choice:
            choice = '1'

        if choice in available:
            model_name, display_name, checkpoint_path = available[choice]
            break
        else:
            print("⚠ 无效选择")

    print(f"\n已选择: {display_name}")

    print("\n" + "=" * 80)
    while True:
        load_input = input("请输入载荷值 (MPa) [默认: 100]: ").strip()
        try:
            load = 100.0 if not load_input else float(load_input)
            if load <= 0:
                print("⚠ 载荷必须大于 0")
                continue
            break
        except ValueError:
            print("⚠ 输入无效")

    print(f"\n载荷: {load:.2f} MPa")

    print("\n" + "=" * 80)
    print("开始预测...")
    print("-" * 80)

    try:
        predictor = CompletePredictor(model_name, checkpoint_path)
        results = predictor.predict(load)
    except FileNotFoundError as e:
        print(f"\n❌ 错误: {e}")
        return
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()
        return

    print("\n" + "=" * 80)
    print("生成 MATLAB 文件...")
    print("-" * 80)

    output_dir = f'visualize_matlab/{model_name}_load{load:.0f}MPa'
    predictor.save_separate_plots(results, output_dir)

    print("\n" + "=" * 80)
    print("✓ 完成！")
    print("=" * 80)

    print(f"\n在 MATLAB 中运行:")
    print(f"  >> cd {output_dir}")
    print(f"  >> visualize_{model_name}")

    print("\n功能特性:")
    print("  ✓ ��动识别范围最大轴设为Z轴（垂直向上）")
    print("  ✓ 真正的三维曲面显示")
    print("  ✓ 使用真实网格或Delaunay凸包")
    print("  ✓ 多光源照明效果")
    print("  ✓ 坐标轴参考箭头（Z轴绿色向上）")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n用户中断")
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()