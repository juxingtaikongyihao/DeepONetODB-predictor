"""
载荷-应变关系曲线绘制
- 普通坐标（7次多项式）
- 对数坐标（对数空间7次多项式）
生成多张图表，带详细拟合函数
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import UnivariateSpline
import pickle
import os

# 使用英文字体
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 11

project_root = os.path.dirname(os.path.abspath(__file__))
output_dir = os.path.join(project_root, 'curve_loadstrain')


def load_samples_data():
    """从 samples.pkl 加载所有载荷数据"""

    samples_path = os.path.join(project_root, '.odb_data', 'samples.pkl')

    if not os.path.exists(samples_path):
        raise FileNotFoundError(
            f"未找到文件: {samples_path}\n"
            "请先运行: abaqus python odb_data_extractor_complete.py"
        )

    print(f"从 {samples_path} 加载数据...")

    with open(samples_path, 'rb') as f:
        samples = pickle.load(f)

    print(f"✓ 已加载 {len(samples)} 个载荷工况")

    return samples


def extract_strain_data(samples):
    """提取所有载荷的应变数据"""

    loads = []
    max_strains = []
    mean_strains = []
    min_strains = []
    mises_strains = []

    print("\n提取应变数据...")

    for load in sorted(samples.keys()):
        data = samples[load]
        strain_data = data['strain']  # shape: (n_nodes, 4)

        # 应变分量：[最大主应变, 最小主应变, 中间主应变, Mises应变]
        max_principal_strain = strain_data[:, 0]
        mises_strain = strain_data[:, 3]

        loads.append(load)
        max_strains.append(max_principal_strain.max())
        mean_strains.append(max_principal_strain.mean())
        min_strains.append(max_principal_strain.min())
        mises_strains.append(mises_strain.max())

        print(f"  载荷 {load:6.1f} MPa: 最大主应变 = {max_principal_strain.max():.6f}")

    return {
        'loads': np.array(loads),
        'max_strains': np.array(max_strains),
        'mean_strains': np.array(mean_strains),
        'min_strains': np.array(min_strains),
        'mises_strains': np.array(mises_strains)
    }


def fit_polynomial(x, y, degree=7):
    """多项式拟合"""
    coeffs = np.polyfit(x, y, degree)
    poly_func = np.poly1d(coeffs)

    # 计算 R²
    y_pred = poly_func(x)
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r_squared = 1 - (ss_res / ss_tot)

    return poly_func, coeffs, r_squared


def fit_spline(x, y, smoothing=None):
    """样条插值拟合"""
    # 排序数据
    sorted_indices = np.argsort(x)
    x_sorted = x[sorted_indices]
    y_sorted = y[sorted_indices]

    # 自动平滑参数
    if smoothing is None:
        smoothing = len(x) * np.var(y) * 0.001

    spline = UnivariateSpline(x_sorted, y_sorted, s=smoothing, k=3)

    return spline


def generate_polynomial_expression(coeffs, variable='ε'):
    """生成多项式表达式字符串"""
    degree = len(coeffs) - 1
    expr = "Load = "

    for i, coeff in enumerate(coeffs):
        power = degree - i

        if i > 0:
            if coeff >= 0:
                expr += " + "
            else:
                expr += " - "
                coeff = abs(coeff)

        if power == 0:
            expr += f"{coeff:.6e}"
        elif power == 1:
            expr += f"{coeff:.6e} * {variable}"
        else:
            expr += f"{coeff:.6e} * {variable}^{power}"

    return expr


def plot_normal_single(data):
    """图1: 普通坐标，仅多项式"""
    os.makedirs(output_dir, exist_ok=True)

    loads = data['loads']
    max_strains = data['max_strains']

    fig, ax = plt.subplots(figsize=(14, 10))

    # 数据点
    ax.plot(max_strains, loads, 'o', markersize=10,
            color='#2E86AB', label='Experimental Data', alpha=0.7,
            markeredgecolor='black', markeredgewidth=1, zorder=3)

    # 7次多项式
    poly_func, poly_coeffs, poly_r2 = fit_polynomial(max_strains, loads, degree=7)

    strain_fit = np.linspace(max_strains.min(), max_strains.max(), 1000)
    load_fit = poly_func(strain_fit)

    ax.plot(strain_fit, load_fit, '-', linewidth=3,
            color='#E63946', label=f'7th Order Polynomial (R²={poly_r2:.6f})',
            alpha=0.8, zorder=2)

    ax.grid(True, linestyle='--', alpha=0.4, linewidth=1)
    ax.set_xlabel('Max Principal Strain (ε)', fontsize=18, fontweight='bold')
    ax.set_ylabel('Load (MPa)', fontsize=18, fontweight='bold')
    ax.set_title('Load-Strain Relationship (Normal Coordinates - Polynomial)',
                 fontsize=20, fontweight='bold', pad=20)
    ax.tick_params(axis='both', which='major', labelsize=15)
    ax.legend(fontsize=14, loc='best', framealpha=0.95, edgecolor='black')

    for spine in ax.spines.values():
        spine.set_linewidth(2)

    plt.tight_layout()
    save_path = os.path.join(output_dir, '1_normal_polynomial.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ 已保存: {save_path}")
    plt.close()

    return poly_coeffs, poly_r2


def plot_normal_with_spline(data):
    """图2: 普通坐标，多项式+样条"""
    os.makedirs(output_dir, exist_ok=True)

    loads = data['loads']
    max_strains = data['max_strains']

    fig, ax = plt.subplots(figsize=(14, 10))

    ax.plot(max_strains, loads, 'o', markersize=10,
            color='#2E86AB', label='Experimental Data', alpha=0.7,
            markeredgecolor='black', markeredgewidth=1, zorder=3)

    # 多项式
    poly_func, poly_coeffs, poly_r2 = fit_polynomial(max_strains, loads, degree=7)
    strain_fit = np.linspace(max_strains.min(), max_strains.max(), 1000)
    load_fit_poly = poly_func(strain_fit)

    ax.plot(strain_fit, load_fit_poly, '-', linewidth=3,
            color='#E63946', label=f'7th Order Polynomial (R²={poly_r2:.6f})',
            alpha=0.8, zorder=2)

    # 样条
    spline_func = fit_spline(max_strains, loads)
    load_fit_spline = spline_func(strain_fit)

    ax.plot(strain_fit, load_fit_spline, '--', linewidth=2.5,
            color='#2A9D8F', label='Spline Fit', alpha=0.8, zorder=2)

    ax.grid(True, linestyle='--', alpha=0.4, linewidth=1)
    ax.set_xlabel('Max Principal Strain (ε)', fontsize=18, fontweight='bold')
    ax.set_ylabel('Load (MPa)', fontsize=18, fontweight='bold')
    ax.set_title('Load-Strain Relationship (Normal Coordinates - Polynomial & Spline)',
                 fontsize=20, fontweight='bold', pad=20)
    ax.tick_params(axis='both', which='major', labelsize=15)
    ax.legend(fontsize=14, loc='best', framealpha=0.95, edgecolor='black')

    for spine in ax.spines.values():
        spine.set_linewidth(2)

    plt.tight_layout()
    save_path = os.path.join(output_dir, '2_normal_poly_spline.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ 已保存: {save_path}")
    plt.close()


def plot_loglog_single(data):
    """图3: 对数坐标，7次多项式"""
    os.makedirs(output_dir, exist_ok=True)

    loads = data['loads']
    max_strains = data['max_strains']

    # 过滤正值
    mask = (max_strains > 0) & (loads > 0)
    max_strains_filtered = max_strains[mask]
    loads_filtered = loads[mask]

    fig, ax = plt.subplots(figsize=(14, 10))

    ax.loglog(max_strains_filtered, loads_filtered, 'o', markersize=10,
              color='#2E86AB', label='Experimental Data', alpha=0.7,
              markeredgecolor='black', markeredgewidth=1, zorder=3)

    # 对数空间7次多项式
    log_strain = np.log10(max_strains_filtered)
    log_load = np.log10(loads_filtered)

    log_coeffs = np.polyfit(log_strain, log_load, 7)
    log_poly_func = np.poly1d(log_coeffs)

    log_strain_fit = np.linspace(log_strain.min(), log_strain.max(), 1000)
    log_load_fit = log_poly_func(log_strain_fit)

    strain_fit = 10 ** log_strain_fit
    load_fit = 10 ** log_load_fit

    # 计算 R²
    log_load_pred = log_poly_func(log_strain)
    ss_res = np.sum((log_load - log_load_pred) ** 2)
    ss_tot = np.sum((log_load - np.mean(log_load)) ** 2)
    r_squared = 1 - (ss_res / ss_tot)

    ax.loglog(strain_fit, load_fit, '-', linewidth=3,
              color='#E63946', label=f'7th Order Polynomial (Log-space, R²={r_squared:.6f})',
              alpha=0.8, zorder=2)

    ax.grid(True, which='both', linestyle='--', alpha=0.4, linewidth=0.8)
    ax.grid(True, which='minor', linestyle=':', alpha=0.2, linewidth=0.5)
    ax.set_xlabel('Max Principal Strain (ε)', fontsize=18, fontweight='bold')
    ax.set_ylabel('Load (MPa)', fontsize=18, fontweight='bold')
    ax.set_title('Load-Strain Relationship (Log-Log Coordinates - Polynomial)',
                 fontsize=20, fontweight='bold', pad=20)
    ax.tick_params(axis='both', which='major', labelsize=15)
    ax.tick_params(axis='both', which='minor', labelsize=12)
    ax.legend(fontsize=14, loc='best', framealpha=0.95, edgecolor='black')

    for spine in ax.spines.values():
        spine.set_linewidth(2)

    plt.tight_layout()
    save_path = os.path.join(output_dir, '3_loglog_polynomial.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ 已保存: {save_path}")
    plt.close()

    return log_coeffs, r_squared


def plot_loglog_with_spline(data):
    """图4: 对数坐标，多项式+样条"""
    os.makedirs(output_dir, exist_ok=True)

    loads = data['loads']
    max_strains = data['max_strains']

    mask = (max_strains > 0) & (loads > 0)
    max_strains_filtered = max_strains[mask]
    loads_filtered = loads[mask]

    fig, ax = plt.subplots(figsize=(14, 10))

    ax.loglog(max_strains_filtered, loads_filtered, 'o', markersize=10,
              color='#2E86AB', label='Experimental Data', alpha=0.7,
              markeredgecolor='black', markeredgewidth=1, zorder=3)

    # 多项式
    log_strain = np.log10(max_strains_filtered)
    log_load = np.log10(loads_filtered)

    log_coeffs = np.polyfit(log_strain, log_load, 7)
    log_poly_func = np.poly1d(log_coeffs)

    log_strain_fit = np.linspace(log_strain.min(), log_strain.max(), 1000)
    log_load_fit = log_poly_func(log_strain_fit)

    strain_fit = 10 ** log_strain_fit
    load_fit = 10 ** log_load_fit

    log_load_pred = log_poly_func(log_strain)
    ss_res = np.sum((log_load - log_load_pred) ** 2)
    ss_tot = np.sum((log_load - np.mean(log_load)) ** 2)
    r_squared = 1 - (ss_res / ss_tot)

    ax.loglog(strain_fit, load_fit, '-', linewidth=3,
              color='#E63946', label=f'7th Order Polynomial (R²={r_squared:.6f})',
              alpha=0.8, zorder=2)

    # 样条
    spline_func = fit_spline(log_strain, log_load, smoothing=0.001)
    log_load_spline = spline_func(log_strain_fit)
    load_fit_spline = 10 ** log_load_spline

    ax.loglog(strain_fit, load_fit_spline, '--', linewidth=2.5,
              color='#2A9D8F', label='Spline Fit (Log-space)', alpha=0.8, zorder=2)

    ax.grid(True, which='both', linestyle='--', alpha=0.4, linewidth=0.8)
    ax.grid(True, which='minor', linestyle=':', alpha=0.2, linewidth=0.5)
    ax.set_xlabel('Max Principal Strain (ε)', fontsize=18, fontweight='bold')
    ax.set_ylabel('Load (MPa)', fontsize=18, fontweight='bold')
    ax.set_title('Load-Strain Relationship (Log-Log - Polynomial & Spline)',
                 fontsize=20, fontweight='bold', pad=20)
    ax.tick_params(axis='both', which='major', labelsize=15)
    ax.legend(fontsize=14, loc='best', framealpha=0.95, edgecolor='black')

    for spine in ax.spines.values():
        spine.set_linewidth(2)

    plt.tight_layout()
    save_path = os.path.join(output_dir, '4_loglog_poly_spline.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ 已保存: {save_path}")
    plt.close()


def plot_comparison_max_mean_min(data):
    """图5: 最大值、平均值、最小值对比"""
    os.makedirs(output_dir, exist_ok=True)

    loads = data['loads']
    max_strains = data['max_strains']
    mean_strains = data['mean_strains']
    min_strains = data['min_strains']

    fig, ax = plt.subplots(figsize=(14, 10))

    ax.plot(max_strains, loads, 'o-', linewidth=3, markersize=9,
            color='#E63946', label='Maximum', alpha=0.8, markeredgecolor='black')

    ax.plot(mean_strains, loads, 's-', linewidth=3, markersize=9,
            color='#457B9D', label='Mean', alpha=0.8, markeredgecolor='black')

    ax.plot(min_strains, loads, '^-', linewidth=3, markersize=9,
            color='#2A9D8F', label='Minimum', alpha=0.8, markeredgecolor='black')

    ax.fill_betweenx(loads, min_strains, max_strains, alpha=0.15, color='gray')

    ax.grid(True, linestyle='--', alpha=0.4, linewidth=1)
    ax.set_xlabel('Max Principal Strain', fontsize=18, fontweight='bold')
    ax.set_ylabel('Load (MPa)', fontsize=18, fontweight='bold')
    ax.set_title('Load-Strain Relationship (Max, Mean, Min)',
                 fontsize=20, fontweight='bold', pad=20)
    ax.tick_params(axis='both', which='major', labelsize=15)
    ax.legend(fontsize=15, loc='best', framealpha=0.95, edgecolor='black')

    for spine in ax.spines.values():
        spine.set_linewidth(2)

    plt.tight_layout()
    save_path = os.path.join(output_dir, '5_comparison_max_mean_min.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ 已保存: {save_path}")
    plt.close()


def plot_strain_types(data):
    """图6: 不同应变类型对比"""
    os.makedirs(output_dir, exist_ok=True)

    loads = data['loads']
    max_principal_strains = data['max_strains']
    mises_strains = data['mises_strains']

    fig, ax = plt.subplots(figsize=(14, 10))

    ax.plot(max_principal_strains, loads, 'o-', linewidth=3, markersize=10,
            color='#E63946', label='Max Principal Strain', alpha=0.8, markeredgecolor='black')

    ax.plot(mises_strains, loads, 's-', linewidth=3, markersize=10,
            color='#457B9D', label='Mises Strain', alpha=0.8, markeredgecolor='black')

    ax.grid(True, linestyle='--', alpha=0.4, linewidth=1)
    ax.set_xlabel('Strain', fontsize=18, fontweight='bold')
    ax.set_ylabel('Load (MPa)', fontsize=18, fontweight='bold')
    ax.set_title('Load-Strain Relationship (Different Strain Types)',
                 fontsize=20, fontweight='bold', pad=20)
    ax.tick_params(axis='both', which='major', labelsize=15)
    ax.legend(fontsize=15, loc='best', framealpha=0.95, edgecolor='black')

    for spine in ax.spines.values():
        spine.set_linewidth(2)

    plt.tight_layout()
    save_path = os.path.join(output_dir, '6_strain_types_comparison.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ 已保存: {save_path}")
    plt.close()


def plot_combined_normal_log(data):
    """图7: 普通坐标和对数坐标并排对比"""
    os.makedirs(output_dir, exist_ok=True)

    loads = data['loads']
    max_strains = data['max_strains']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))

    # 左图：普通坐标
    ax1.plot(max_strains, loads, 'o', markersize=8,
             color='#2E86AB', alpha=0.7, markeredgecolor='black', markeredgewidth=1)

    poly_func, _, poly_r2 = fit_polynomial(max_strains, loads, degree=7)
    strain_fit = np.linspace(max_strains.min(), max_strains.max(), 1000)
    load_fit = poly_func(strain_fit)

    ax1.plot(strain_fit, load_fit, '-', linewidth=3,
             color='#E63946', label=f'7th Order Poly (R²={poly_r2:.6f})', alpha=0.8)

    ax1.grid(True, linestyle='--', alpha=0.4)
    ax1.set_xlabel('Max Principal Strain (ε)', fontsize=16, fontweight='bold')
    ax1.set_ylabel('Load (MPa)', fontsize=16, fontweight='bold')
    ax1.set_title('Normal Coordinates', fontsize=18, fontweight='bold')
    ax1.legend(fontsize=13, framealpha=0.95)

    # 右图：对数坐标
    mask = (max_strains > 0) & (loads > 0)
    max_strains_filtered = max_strains[mask]
    loads_filtered = loads[mask]

    ax2.loglog(max_strains_filtered, loads_filtered, 'o', markersize=8,
               color='#2E86AB', alpha=0.7, markeredgecolor='black', markeredgewidth=1)

    log_strain = np.log10(max_strains_filtered)
    log_load = np.log10(loads_filtered)
    log_coeffs = np.polyfit(log_strain, log_load, 7)
    log_poly_func = np.poly1d(log_coeffs)

    log_strain_fit = np.linspace(log_strain.min(), log_strain.max(), 1000)
    log_load_fit = log_poly_func(log_strain_fit)
    strain_fit_log = 10 ** log_strain_fit
    load_fit_log = 10 ** log_load_fit

    log_load_pred = log_poly_func(log_strain)
    r_squared_log = 1 - np.sum((log_load - log_load_pred)**2) / np.sum((log_load - np.mean(log_load))**2)

    ax2.loglog(strain_fit_log, load_fit_log, '-', linewidth=3,
               color='#E63946', label=f'7th Order Poly (R²={r_squared_log:.6f})', alpha=0.8)

    ax2.grid(True, which='both', linestyle='--', alpha=0.4)
    ax2.set_xlabel('Max Principal Strain (ε)', fontsize=16, fontweight='bold')
    ax2.set_ylabel('Load (MPa)', fontsize=16, fontweight='bold')
    ax2.set_title('Log-Log Coordinates', fontsize=18, fontweight='bold')
    ax2.legend(fontsize=13, framealpha=0.95)

    plt.tight_layout()
    save_path = os.path.join(output_dir, '7_combined_normal_loglog.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ 已保存: {save_path}")
    plt.close()


def save_fitting_results(poly_coeffs, poly_r2, log_coeffs, log_r2):
    """保存拟合结果（中文+详细表达式）"""
    os.makedirs(output_dir, exist_ok=True)

    txt_path = os.path.join(output_dir, 'fitting_functions.txt')

    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("载荷-应变关系拟合函数\n")
        f.write("=" * 80 + "\n\n")

        f.write("1. 普通坐标 - 7次多项式拟合\n")
        f.write("-" * 80 + "\n")
        f.write(f"拟合优度 R² = {poly_r2:.10f}\n\n")

        # 完整表达式
        expr = generate_polynomial_expression(poly_coeffs, 'ε')
        f.write("拟合函数:\n")
        f.write(f"{expr}\n\n")

        f.write("其中:\n")
        f.write("  ε = 应变 (Strain)\n")
        f.write("  Load = 载荷 (MPa)\n\n")

        f.write("系数详细列表:\n")
        for i, coeff in enumerate(poly_coeffs):
            power = len(poly_coeffs) - 1 - i
            f.write(f"  ε^{power} 系数: {coeff:.15e}\n")
        f.write("\n\n")

        f.write("2. 对数坐标 - 对数空间7次多项式拟合\n")
        f.write("-" * 80 + "\n")
        f.write(f"拟合优度 R² = {log_r2:.10f}\n\n")

        # 对数空间表达式
        log_expr = generate_polynomial_expression(log_coeffs, 'log₁₀(ε)')
        f.write("拟合函数（对数形式）:\n")
        f.write(f"log₁₀(Load) = {log_expr.replace('Load = ', '')}\n\n")

        f.write("或写成:\n")
        f.write(f"Load = 10^[{log_expr.replace('Load = ', '')}]\n\n")

        f.write("系数详细列表:\n")
        for i, coeff in enumerate(log_coeffs):
            power = len(log_coeffs) - 1 - i
            f.write(f"  [log₁₀(ε)]^{power} 系数: {coeff:.15e}\n")
        f.write("\n\n")

        f.write("=" * 80 + "\n")
        f.write("说明:\n")
        f.write("  - R² 越接近 1 表示拟合越好\n")
        f.write("  - 普通坐标用于小应变范围，对数坐标用于大应变范围\n")
        f.write("  - 系数采用科学计数法，精度15位有效数字\n")
        f.write("=" * 80 + "\n")

    print(f"✓ 拟合函数已保存: {txt_path}")


def save_data_to_csv(data):
    """保存原始数据到CSV"""
    os.makedirs(output_dir, exist_ok=True)

    csv_path = os.path.join(output_dir, 'load_strain_data.csv')

    with open(csv_path, 'w', encoding='utf-8') as f:
        f.write('载荷(MPa),最大应变,平均应变,最小应变,Mises应变\n')
        for i in range(len(data['loads'])):
            f.write(f"{data['loads'][i]:.2f},{data['max_strains'][i]:.8f},"
                   f"{data['mean_strains'][i]:.8f},{data['min_strains'][i]:.8f},"
                   f"{data['mises_strains'][i]:.8f}\n")

    print(f"✓ 数据已保存: {csv_path}")


def print_fitting_functions(poly_coeffs, poly_r2, log_coeffs, log_r2):
    """在控制台打印拟合函数"""

    print("\n" + "=" * 80)
    print("拟合函数表达式")
    print("=" * 80)

    print("\n【普通坐标 - 7次多项式】")
    print(f"R² = {poly_r2:.10f}")
    print("\n完整表达式:")
    expr = generate_polynomial_expression(poly_coeffs, 'ε')
    print(f"  {expr}")

    print("\n系数:")
    for i, coeff in enumerate(poly_coeffs):
        power = len(poly_coeffs) - 1 - i
        print(f"  ε^{power}: {coeff:.10e}")

    print("\n" + "-" * 80)
    print("\n【对数坐标 - 对数空间7次多项式】")
    print(f"R² = {log_r2:.10f}")
    print("\n对数形式:")
    log_expr = generate_polynomial_expression(log_coeffs, 'log₁₀(ε)')
    print(f"  log₁₀(Load) = {log_expr.replace('Load = ', '')}")

    print("\n系数:")
    for i, coeff in enumerate(log_coeffs):
        power = len(log_coeffs) - 1 - i
        print(f"  [log₁₀(ε)]^{power}: {coeff:.10e}")

    print("\n" + "=" * 80)


def main():
    """主程序"""
    print("=" * 80)
    print(" " * 15 + "载荷-应变关系曲线绘制")
    print(" " * 12 + "（7次多项式拟合 + 多张图表）")
    print("=" * 80)

    try:
        # 加载数据
        samples = load_samples_data()
        data = extract_strain_data(samples)

        print("\n" + "=" * 80)
        print("开始生成图表...")
        print("-" * 80)

        # 生成所有图表
        print("\n1. 普通坐标 - 仅多项式...")
        poly_coeffs, poly_r2 = plot_normal_single(data)

        print("2. 普通坐标 - 多项式+样条...")
        plot_normal_with_spline(data)

        print("3. 对数坐标 - 仅多项式...")
        log_coeffs, log_r2 = plot_loglog_single(data)

        print("4. 对数坐标 - 多项式+样条...")
        plot_loglog_with_spline(data)

        print("5. 最大值、平均值、最小值对比...")
        plot_comparison_max_mean_min(data)

        print("6. 不同应变类型对比...")
        plot_strain_types(data)

        print("7. 普通&对数坐标并排对比...")
        plot_combined_normal_log(data)

        # 保存结果
        save_fitting_results(poly_coeffs, poly_r2, log_coeffs, log_r2)
        save_data_to_csv(data)

        print("\n" + "=" * 80)
        print("✓ 所有图表生成完成！")
        print("=" * 80)

        print(f"\n所有文件已保存到: {output_dir}/")
        print("\n生成的图表:")
        print("  1. 1_normal_polynomial.png - 普通坐标（7次多项式）")
        print("  2. 2_normal_poly_spline.png - 普通坐标（多项式+样条）")
        print("  3. 3_loglog_polynomial.png - 对数坐标（7次多项式）")
        print("  4. 4_loglog_poly_spline.png - 对数坐标（多项式+样条）")
        print("  5. 5_comparison_max_mean_min.png - 最大/平均/最小值对比")
        print("  6. 6_strain_types_comparison.png - 不同应变类型对比")
        print("  7. 7_combined_normal_loglog.png - 并排对比")
        print("\n数据文件:")
        print("  - fitting_functions.txt - 拟合函数详细表达式")
        print("  - load_strain_data.csv - 原始数据")

        # 在控制台打印拟合函数
        print_fitting_functions(poly_coeffs, poly_r2, log_coeffs, log_r2)

    except FileNotFoundError as e:
        print(f"\n❌ 错误: {e}")
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n用户中断")
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()