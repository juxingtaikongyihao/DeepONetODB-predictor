# -*- coding: utf-8 -*-
"""
完整 ODB 数据提取器（节点版）
统一使用节点坐标作为数据点
将积分点应力应变外推到节点
"""

import sys
import os
import re
from datetime import datetime
import numpy as np
from odbAccess import openOdb, ELEMENT_NODAL
import pickle

# ============================================================
# 日志系统
# ============================================================

log_file = None


def log_print(message):
    """同时打印到控制台和日志文件"""
    print(message)
    global log_file
    if log_file and not log_file.closed:
        try:
            log_file.write(message + '\n')
            log_file.flush()
        except:
            pass


def init_log():
    """初始化日志文件"""
    global log_file
    log_file = open('odb_extractor_complete_log.txt', 'w', encoding='utf-8')


def close_log():
    """关闭日志文件"""
    global log_file
    if log_file and not log_file.closed:
        log_file.close()


# ============================================================
# 网格提取器
# ============================================================

class MeshExtractor:
    """从 ODB 提取网格数据（节点+单元）"""

    def __init__(self, odb_path):
        self.odb_path = odb_path
        self.nodes = None
        self.elements = None
        self.element_types = None

    def extract(self):
        """提取网格数据"""
        log_print(f"\n{'=' * 70}")
        log_print(f"提取网格数据: {self.odb_path}")
        log_print(f"{'=' * 70}")

        odb = openOdb(self.odb_path, readOnly=True)

        try:
            assembly = odb.rootAssembly

            # 存储节点和单元
            all_nodes = {}  # {node_label: [x, y, z]}
            all_elements = []  # [[node1, node2, ...], ...]
            element_types = []

            log_print("\n提取网格...")

            for instance_name in assembly.instances.keys():
                instance = assembly.instances[instance_name]
                nodes = instance.nodes
                elements = instance.elements

                if len(nodes) == 0 or len(elements) == 0:
                    continue

                log_print(f"  实例: {instance_name}")
                log_print(f"    节点数: {len(nodes)}")
                log_print(f"    单元数: {len(elements)}")

                # 提取节点
                node_offset = len(all_nodes)
                for node in nodes:
                    all_nodes[node.label + node_offset] = [
                        node.coordinates[0],
                        node.coordinates[1],
                        node.coordinates[2]
                    ]

                # 提取单元
                for elem in elements:
                    connectivity = [n + node_offset for n in elem.connectivity]
                    all_elements.append(connectivity)
                    element_types.append(elem.type)

            log_print(f"\n总计:")
            log_print(f"  节点: {len(all_nodes)}")
            log_print(f"  单元: {len(all_elements)}")

            # 转换为数组
            node_labels = sorted(all_nodes.keys())
            coordinates = np.array([all_nodes[label] for label in node_labels],
                                   dtype=np.float64)

            # 创建标签到索引的映射
            label_to_index = {label: idx for idx, label in enumerate(node_labels)}

            # 单元连接（转换为从0开始的索引）
            max_nodes = max(len(conn) for conn in all_elements)
            elements = np.zeros((len(all_elements), max_nodes), dtype=np.int32) - 1

            for i, conn in enumerate(all_elements):
                for j, node_label in enumerate(conn):
                    elements[i, j] = label_to_index[node_label]

            log_print(f"\n坐标范围:")
            log_print(f"  X: {coordinates[:, 0].min():.2f} ~ {coordinates[:, 0].max():.2f}")
            log_print(f"  Y: {coordinates[:, 1].min():.2f} ~ {coordinates[:, 1].max():.2f}")
            log_print(f"  Z: {coordinates[:, 2].min():.2f} ~ {coordinates[:, 2].max():.2f}")

            # 统计单元类型
            unique_types = list(set(element_types))
            log_print(f"\n单元类型:")
            for etype in unique_types:
                count = element_types.count(etype)
                log_print(f"  {etype}: {count}")

            self.nodes = coordinates
            self.elements = elements
            self.element_types = element_types

            return coordinates, elements, element_types

        finally:
            odb.close()

    def save(self, output_dir):
        """保存网格数据"""
        if self.nodes is None or self.elements is None:
            raise ValueError("请先调用 extract() 方法")

        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        log_print(f"\n保存网格数据到: {output_dir}")

        # 节点坐标
        coords_file = os.path.join(output_dir, 'node_coordinates.npy')
        np.save(coords_file, self.nodes)
        log_print(f"  ✓ {coords_file}")

        # 单元连接
        elements_file = os.path.join(output_dir, 'element_connectivity.npy')
        np.save(elements_file, self.elements)
        log_print(f"  ✓ {elements_file}")

        # 单元类型
        types_file = os.path.join(output_dir, 'element_types.txt')
        with open(types_file, 'w') as f:
            for etype in self.element_types:
                f.write(f"{etype}\n")
        log_print(f"  ✓ {types_file}")

        # MATLAB 格式
        try:
            from scipy.io import savemat
            mat_file = os.path.join(output_dir, 'mesh_data.mat')
            savemat(mat_file, {
                'nodes': self.nodes,
                'elements': self.elements + 1,  # MATLAB 索引从1开始
                'element_types': np.array(self.element_types, dtype=object)
            })
            log_print(f"  ✓ {mat_file}")
        except:
            log_print(f"  ⚠ 跳过 MATLAB 格式（需要 scipy）")


# ============================================================
# 应力应变数据提取器（外推到节点）
# ============================================================

class StressStrainExtractor:
    """从所有 ODB 文件提取应力应变数据（外推到节点）"""

    def __init__(self, odb_dir):
        self.odb_dir = odb_dir
        self.samples = {}

    def extract_load_from_filename(self, filename):
        """从文件名提取载荷值"""
        numbers = re.findall(r'\d+', filename)
        if not numbers:
            raise ValueError(f"无法从文件名提取数字: {filename}")

        number = int(numbers[0])
        load = float(number) / 10.0
        return load

    def extract_from_odb(self, odb_path):
        """从单个 ODB 提取应力应变（外推到节点）"""
        log_print(f"  打开: {odb_path}")

        odb = openOdb(odb_path, readOnly=True)

        try:
            # 获取最后一帧
            step_keys = list(odb.steps.keys())
            if not step_keys:
                raise ValueError("未找到分析步")

            last_step = odb.steps[step_keys[-1]]
            last_frame = last_step.frames[-1]

            # ← 关键：获取外推到节点的应力应变
            log_print(f"    外推应力应变到节点...")

            # 尝试获取节点应力
            stress_field = None
            if 'S' in last_frame.fieldOutputs:
                stress_field_orig = last_frame.fieldOutputs['S']

                # 尝试外推到节点
                try:
                    stress_field = stress_field_orig.getSubset(position=ELEMENT_NODAL)
                    log_print(f"    ✓ 应力已外推到节点")
                except:
                    log_print(f"    ⚠ 无法外推应力，使用原始数据")
                    stress_field = stress_field_orig
            else:
                raise ValueError("未找到应力场")

            stress_values = stress_field.values
            n_stress = len(stress_values)

            log_print(f"    应力数据点: {n_stress}")

            # 提取应力
            stress_data = np.array([
                [
                    sv.mises if hasattr(sv, 'mises') else 0.0,
                    sv.maxPrincipal if hasattr(sv, 'maxPrincipal') else 0.0,
                    sv.minPrincipal if hasattr(sv, 'minPrincipal') else 0.0,
                    sv.midPrincipal if hasattr(sv, 'midPrincipal') else 0.0,
                    sv.press if hasattr(sv, 'press') else 0.0,
                    sv.inv3 if hasattr(sv, 'inv3') else 0.0
                ]
                for sv in stress_values
            ], dtype=np.float64)

            # 提取应变
            strain_field_name = None
            for field_name in ['E', 'LE', 'PE', 'EE']:
                if field_name in last_frame.fieldOutputs:
                    strain_field_name = field_name
                    break

            if strain_field_name is None:
                raise ValueError("未找到应变场")

            strain_field_orig = last_frame.fieldOutputs[strain_field_name]

            # 尝试外推应变到节点
            try:
                strain_field = strain_field_orig.getSubset(position=ELEMENT_NODAL)
                log_print(f"    ✓ 应变已外推到节点")
            except:
                log_print(f"    ⚠ 无法外推应变，使用原始数据")
                strain_field = strain_field_orig

            strain_values = strain_field.values
            n_strain = len(strain_values)

            log_print(f"    应变数据点: {n_strain}")

            strain_data = np.array([
                [
                    ev.maxPrincipal if hasattr(ev, 'maxPrincipal') else 0.0,
                    ev.minPrincipal if hasattr(ev, 'minPrincipal') else 0.0,
                    ev.midPrincipal if hasattr(ev, 'midPrincipal') else 0.0,
                    ev.mises if hasattr(ev, 'mises') else 0.0
                ]
                for ev in strain_values
            ], dtype=np.float64)

            min_points = min(len(stress_data), len(strain_data))

            data = {
                'stress': stress_data[:min_points],
                'strain': strain_data[:min_points],
                'n_nodes': min_points
            }

            log_print(f"    ✓ 提取 {min_points} 个节点数据")

            return data

        finally:
            odb.close()

    def extract_all(self):
        """提取所有 ODB 文件"""
        log_print(f"\n{'=' * 70}")
        log_print(f"提取应力应变数据（外推到节点）")
        log_print(f"目录: {self.odb_dir}")
        log_print(f"{'=' * 70}")

        if not os.path.exists(self.odb_dir):
            raise ValueError(f"目录不存在: {self.odb_dir}")

        all_files = os.listdir(self.odb_dir)
        odb_files = [f for f in all_files if f.endswith('.odb')]

        if not odb_files:
            raise ValueError(f"未找到 ODB 文件")

        log_print(f"\n找到 {len(odb_files)} 个 ODB 文件\n")

        success_count = 0
        fail_count = 0

        for idx, odb_file in enumerate(sorted(odb_files)):
            log_print(f"[{idx + 1}/{len(odb_files)}] {odb_file}")

            try:
                load = self.extract_load_from_filename(odb_file)
                log_print(f"  载荷: {load} MPa")

                odb_path = os.path.join(self.odb_dir, odb_file)
                data = self.extract_from_odb(odb_path)

                self.samples[load] = data

                log_print(f"  ✓ 成功\n")
                success_count += 1

            except Exception as e:
                log_print(f"  ✗ 失败: {e}\n")
                fail_count += 1
                continue

        log_print(f"{'=' * 70}")
        log_print(f"处理完成:")
        log_print(f"  成功: {success_count}")
        log_print(f"  失败: {fail_count}")
        log_print(f"  总计: {len(odb_files)}")

        if success_count > 0:
            loads = sorted(self.samples.keys())
            log_print(f"  载荷范围: {min(loads)} ~ {max(loads)} MPa")

        log_print(f"{'=' * 70}")

        return self.samples

    def prepare_training_data(self, node_coordinates):
        """准备训练数据（使用提取的节点坐标）"""
        log_print(f"\n准备训练数据...")

        if not self.samples:
            raise ValueError("未加载样本")

        loads = []
        coordinates_list = []
        stress_list = []
        strain_list = []

        n_coords = len(node_coordinates)

        for load in sorted(self.samples.keys()):
            data = self.samples[load]
            n_points = len(data['stress'])

            # 使用最小值
            n_points = min(n_points, n_coords)

            loads.extend([load] * n_points)
            coordinates_list.append(node_coordinates[:n_points])
            stress_list.append(data['stress'][:n_points])
            strain_list.append(data['strain'][:n_points])

            log_print(f"  载荷 {load:6.1f} MPa: {n_points:6d} 个数据点")

        branch_input = np.array(loads, dtype=np.float64).reshape(-1, 1)
        trunk_input = np.vstack(coordinates_list)
        stress_output = np.vstack(stress_list)
        strain_output = np.vstack(strain_list)
        output = np.hstack([stress_output, strain_output])

        log_print(f"\n数据汇总:")
        log_print(f"  载荷输入: {branch_input.shape}")
        log_print(f"  坐标输入: {trunk_input.shape}")
        log_print(f"  输出: {output.shape}")
        log_print(f"  总数据点: {len(branch_input):,}")

        return branch_input, trunk_input, output

    def save(self, output_dir, branch_input, trunk_input, output, node_coordinates):
        """保存训练数据"""
        log_print(f"\n保存训练数据到: {output_dir}")

        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # NPZ 文件
        npz_path = os.path.join(output_dir, 'training_data.npz')
        np.savez_compressed(
            npz_path,
            branch_input=branch_input,
            trunk_input=trunk_input,
            output=output,
            load_values=np.array(sorted(self.samples.keys()))
        )
        log_print(f"  ✓ {npz_path}")

        # Pickle 文件（包含坐标）
        samples_with_coords = {}
        n_coords = len(node_coordinates)

        for load, data in self.samples.items():
            n_points = min(len(data['stress']), n_coords)
            samples_with_coords[load] = {
                'coordinates': node_coordinates[:n_points],
                'stress': data['stress'][:n_points],
                'strain': data['strain'][:n_points],
                'n_nodes': n_points
            }

        pickle_path = os.path.join(output_dir, 'samples.pkl')
        with open(pickle_path, 'wb') as f:
            pickle.dump(samples_with_coords, f)
        log_print(f"  ✓ {pickle_path}")

        # 示例坐标
        coords_path = os.path.join(output_dir, 'example_coordinates.npy')
        np.save(coords_path, node_coordinates)
        log_print(f"  ✓ {coords_path}")

        # 元数据
        metadata = {
            'n_samples': len(self.samples),
            'load_values': sorted(self.samples.keys()),
            'n_nodes': len(node_coordinates),
            'output_dimensions': {
                'stress': ['von_mises', 'max_principal', 'min_principal',
                           'mid_principal', 'pressure', 'inv3'],
                'strain': ['max_principal', 'min_principal',
                           'mid_principal', 'mises']
            }
        }
        metadata_path = os.path.join(output_dir, 'metadata.pkl')
        with open(metadata_path, 'wb') as f:
            pickle.dump(metadata, f)
        log_print(f"  ✓ {metadata_path}")


# ============================================================
# 主程序
# ============================================================

def main():
    """主函数"""
    init_log()

    log_print("=" * 70)
    log_print("完整 ODB 数据提取器（节点版）")
    log_print(f"时间: {datetime.now()}")
    log_print(f"Python: {sys.version}")
    log_print("=" * 70)

    # 配置
    ODB_DIR = r'D:\ABAQUS\sample'  # ← ODB 文件目录
    OUTPUT_DIR = './.odb_data'  # ← 输出目录
    MESH_DIR = os.path.join(OUTPUT_DIR, 'mesh_data')  # 网格数据子目录

    log_print(f"\n配置:")
    log_print(f"  ODB 目录: {ODB_DIR}")
    log_print(f"  输出目录: {OUTPUT_DIR}")
    log_print(f"  网格目录: {MESH_DIR}")

    try:
        # ========================================
        # 步骤 1: 提取网格数据（从第一个ODB）
        # ========================================
        log_print(f"\n{'=' * 70}")
        log_print("步骤 1: 提取网格数据")
        log_print(f"{'=' * 70}")

        # 找到第一个 ODB 文件
        odb_files = [f for f in os.listdir(ODB_DIR) if f.endswith('.odb')]
        if not odb_files:
            raise ValueError(f"在 {ODB_DIR} 未找到 ODB 文件")

        first_odb = os.path.join(ODB_DIR, sorted(odb_files)[0])
        log_print(f"使用: {first_odb}")

        mesh_extractor = MeshExtractor(first_odb)
        node_coords, elements, elem_types = mesh_extractor.extract()
        mesh_extractor.save(MESH_DIR)

        log_print(f"\n✓ 网格提取完成")
        log_print(f"  节点数: {len(node_coords)}")
        log_print(f"  单元数: {len(elements)}")

        # ========================================
        # 步骤 2: 提取所有样本的应力应变（外推到节点）
        # ========================================
        log_print(f"\n{'=' * 70}")
        log_print("步骤 2: 提取应力应变数据")
        log_print(f"{'=' * 70}")

        stress_strain_extractor = StressStrainExtractor(ODB_DIR)
        samples = stress_strain_extractor.extract_all()

        if not samples:
            raise ValueError("未成功提取任何样本")

        log_print(f"\n✓ 应力应变提取完成")
        log_print(f"  样本数: {len(samples)}")

        # ========================================
        # 步骤 3: 准备训练数据
        # ========================================
        log_print(f"\n{'=' * 70}")
        log_print("步骤 3: 准备训练数据")
        log_print(f"{'=' * 70}")

        branch_input, trunk_input, output = stress_strain_extractor.prepare_training_data(node_coords)
        stress_strain_extractor.save(OUTPUT_DIR, branch_input, trunk_input, output, node_coords)

        log_print(f"\n✓ 训练数据准备完成")

        # ========================================
        # 完成
        # ========================================
        log_print(f"\n{'=' * 70}")
        log_print("✓ 所有数据提取完成！")
        log_print(f"{'=' * 70}")

        log_print(f"\n输出文件:")
        log_print(f"  网格数据:")
        log_print(f"    - {MESH_DIR}/node_coordinates.npy")
        log_print(f"    - {MESH_DIR}/element_connectivity.npy")
        log_print(f"    - {MESH_DIR}/mesh_data.mat")
        log_print(f"\n  训练数据:")
        log_print(f"    - {OUTPUT_DIR}/training_data.npz")
        log_print(f"    - {OUTPUT_DIR}/samples.pkl")
        log_print(f"    - {OUTPUT_DIR}/example_coordinates.npy")
        log_print(f"    - {OUTPUT_DIR}/metadata.pkl")

        log_print(f"\n请将 {OUTPUT_DIR} 目录复制到项目的 .odb_data 文件夹")

    except Exception as e:
        log_print(f"\n{'=' * 70}")
        log_print(f"✗ 错误: {e}")
        log_print(f"{'=' * 70}")
        import traceback
        log_print(traceback.format_exc())
        close_log()
        sys.exit(1)

    close_log()
    log_print(f"\n日志已保存到: odb_extractor_complete_log.txt")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n最外层错误: {e}")
        import traceback

        traceback.print_exc()
        close_log()
        sys.exit(1)