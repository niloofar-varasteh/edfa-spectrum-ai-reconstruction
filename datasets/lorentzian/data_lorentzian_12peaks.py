import numpy as np
import matplotlib.pyplot as plt
import os
import json
from sklearn.model_selection import train_test_split

"""
EDFA 吸收截面光谱数据生成脚本
描述: 基于洛伦兹多峰拟合模型，生成不同基质的掺铒光纤光谱数据。
      包含数据增强（噪声注入、波长漂移）以用于深度学习模型训练。
"""

# ==========================================
# 1. 全局配置与常量 (Configuration)
# ==========================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "dataset_output_labor(lorentzian_12p)") # 输出文件夹
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# 仿真参数
NUM_SAMPLES = 10000        # 总生成样本数
NUM_PEAKS = 12           # 洛伦兹峰数量
WAVELENGTH_START = 1450    # 起始波长 (nm)
WAVELENGTH_END = 1650      # 终止波长 (nm)
POINTS = 401               # 采样点数

# 归一化缩放因子 (用于反归一化验证)
MAX_AMP_SCALE = 2.0
MAX_WIDTH_SCALE = 40.0
WL_RANGE = WAVELENGTH_END - WAVELENGTH_START

# ==========================================
# 2. 物理模型函数 (Physics Models)
# ==========================================
def lorentzian(wavelength, amp, center, width):
    """
    计算单个洛伦兹峰形状
    :param width: 限制最小宽度防止除零错误
    """
    width = np.maximum(width, 1e-6)
    return amp * (width**2 / ((wavelength - center)**2 + width**2))

def generate_spectrum_vectorized(wavelengths, params_array):
    """
    向量化生成总光谱 (叠加所有子峰)
    """
    total_spectrum = np.zeros_like(wavelengths)
    for i in range(params_array.shape[0]):
        amp, center, width = params_array[i]
        total_spectrum += lorentzian(wavelengths, amp, center, width)
    return total_spectrum

# ==========================================
# 3. 光纤参数库 (Fiber Library)
# =========================================
def get_fiber_library():
    """
    数据源: 
      1. MP980: 最小二乘法拟合参数 (Base Params)。数值即为 HWHM，不除以2。
      2. Reference_Typ1: 来自 EDF_cross_sections.txt 的 Typ1 数据。
      3. Reference_Typ2 (Ge-Silica, 窄带)
      4. Reference_Typ3: 来自 EDF_cross_sections.txt 的 Typ3 数据。
    
    参数定义:
      - centers: 峰值波长 (nm)
      - widths_fwhm: 全半高宽 (FWHM, nm)。注意: 代码后续会除以2转换为HWHM。
      - amps: 峰值强度 (归一化或绝对值)
    """

    # -----------------------------------------------------------------------
    # 1. Target_MP980 (absorption_OFS_MP980.csv)
    # -----------------------------------------------------------------------
    # 它的主峰在 1528nm 附近，是训练集最重要的部分。
    target_mp980_params = np.array([
        [0.0925, 1465.00, 17.7892],
        [0.2090, 1481.58, 18.4144],
        [0.1932, 1497.57, 16.5780],
        [0.2101, 1513.67, 14.1118],
        [0.6486, 1527.23, 8.2706],
        [0.2042, 1532.30, 4.7898],
        [0.1382, 1541.50, 6.1533],
        [0.1360, 1546.97, 7.3523],
        [0.1168, 1554.25, 7.8760],
        [0.1158, 1561.22, 8.9252],
        [0.0301, 1570.00, 9.7465],
        [0.0138, 1591.86, 13.7489],
    ])
    # -----------------------------------------------------------------------
    # 2. Reference_Typ1 (辅助数据 - 典型 Silica 参考，源自 txt 文件 EDF_cross_sections.txt)
    # -----------------------------------------------------------------------
    # 数据来源: EDF_cross_sections.txt -> "typ1"
    # 主峰在 1533.7nm，形状与 MP980 不同，用于增加 AI 的泛化能力
    reference_typ1_params = np.array([
        [0.0353, 1454.24, 13.2226],  # Amp, Center, Width
        [0.0584, 1471.12, 17.0985],  # Amp, Center, Width
        [0.1097, 1487.10, 15.8118],  # Amp, Center, Width
        [0.0983, 1499.83, 13.4866],  # Amp, Center, Width
        [0.1302, 1511.52, 10.2651],  # Amp, Center, Width
        [0.1468, 1518.88, 7.7243],  # Amp, Center, Width
        [0.8736, 1533.45, 6.6413],  # Amp, Center, Width
        [0.1603, 1547.85, 4.5174],  # Amp, Center, Width
        [0.2903, 1553.25, 6.6877],  # Amp, Center, Width
        [0.0330, 1560.00, 4.3854],  # Amp, Center, Width
        [0.0455, 1565.00, 13.8952],  # Amp, Center, Width
        [0.0132, 1588.26, 7.1916],  # Amp, Center, Width
    ])
    # -----------------------------------------------------------------------
    # 3. Reference_Typ2
    # -----------------------------------------------------------------------
    
    reference_typ2_params = np.array([
        [0.0000, 1446.24, 9.4456],  # Amp, Center, Width
        [0.0000, 1472.11, 29.8410],  # Amp, Center, Width
        [0.2043, 1479.91, 13.4986],  # Amp, Center, Width
        [0.2356, 1497.21, 12.4378],  # Amp, Center, Width
        [0.2386, 1512.59, 11.0552],  # Amp, Center, Width
        [0.0000, 1525.05, 27.9326],  # Amp, Center, Width
        [0.8399, 1532.08, 9.9279],  # Amp, Center, Width
        [0.0000, 1545.01, 25.7421],  # Amp, Center, Width
        [0.1619, 1546.84, 7.0626],  # Amp, Center, Width
        [0.2756, 1557.00, 9.1925],  # Amp, Center, Width
        [0.0000, 1571.04, 16.6577],  # Amp, Center, Width
        [0.0000, 1587.01, 1.5000],  # Amp, Center, Width
    ])

    # -----------------------------------------------------------------------
    # 3. Reference_Typ3 (辅助数据 - 典型 Fluoride/ZBLAN 参考)
    # -----------------------------------------------------------------------
    # 数据来源: EDF_cross_sections.txt -> "typ3"
    # 宽带平坦谱，用于防止 AI 过拟合尖峰特征
    reference_typ3_params = np.array([
        [0.0524, 1459.23, 12.8082],  # Amp, Center, Width
        [0.1442, 1475.00, 12.8753],  # Amp, Center, Width
        [0.2899, 1490.00, 14.2252],  # Amp, Center, Width
        [0.2707, 1506.72, 13.3222],  # Amp, Center, Width
        [0.4062, 1524.87, 8.4099],  # Amp, Center, Width
        [0.4633, 1530.89, 6.6712],  # Amp, Center, Width
        [0.2248, 1537.79, 6.6581],  # Amp, Center, Width
        [0.0000, 1545.09, 32.3325],  # Amp, Center, Width
        [0.1991, 1546.84, 6.5425],  # Amp, Center, Width
        [0.2412, 1557.00, 10.0587],  # Amp, Center, Width
        [0.0000, 1565.35, 17.2373],  # Amp, Center, Width
        [0.0000, 1585.79, 2.8198],  # Amp, Center, Width
    ])


    # --- 宽度单位统一 (全宽转半宽) ---
    # MP980 已经是半宽，不动
    # Typ1, Typ2, Typ3 是半宽

    # --- 构建库字典 ---
    fiber_lib = {
        "Target_MP980": {  
            "num_peaks": NUM_PEAKS,
            "params":  target_mp980_params,
            "noise_scale": 0.6,        # ~9% 幅度波动，模拟批次差异
            "wl_shift_limit": 0.5      # 波长极稳定，物理性质决定
        },

        "Reference_Typ1": { 
            "num_peaks": NUM_PEAKS,
            "params": reference_typ1_params,
            # 参考数据的波动可以大一点，覆盖更多可能性
            "noise_scale": 1.3,   # ~21% 波动，覆盖不同硅酸盐效率
            "wl_shift_limit": 2.0 # 允许较大的红移波动
        },
        "Reference_Typ2": {
            "num_peaks": NUM_PEAKS,
            "params":  reference_typ2_params,
            "noise_scale": 1.0,
            "wl_shift_limit": 1.0
        },
        "Reference_Typ3": { 
            "num_peaks": NUM_PEAKS,
            "params": reference_typ3_params,
            "noise_scale": 1.1,
            "wl_shift_limit": 1.5
        }
    }
    
    return fiber_lib

# ==========================================
# 4. 主程序入口 (Main Execution)
# ==========================================
if __name__ == "__main__":
    print(f"开始生成数据集，样本总数: {NUM_SAMPLES} ...")
    
    # 生成波长轴
    wl = np.linspace(WAVELENGTH_START, WAVELENGTH_END, POINTS)
    
    # 初始化数据容器
    X_data, y_data, y_raw_data, scalers, labels = [], [], [], [], []
    
    # 获取光纤库
    fiber_lib = get_fiber_library()
    fiber_keys = list(fiber_lib.keys())

    # 计算逻辑: 目标占 0.6，剩下 3 个参考光纤平分 0.4 (即每个 0.1333)
    target_prob = 0.6
    ref_prob = (1.0 - target_prob) / (len(fiber_keys) - 1)
    weights = [target_prob if 'Target' in k else ref_prob for k in fiber_keys]
    # 再次归一化防止浮点误差
    p = np.array(weights) / np.sum(weights)

    print(f"采样概率分布: {dict(zip(fiber_keys, np.round(p, 2)))}")
    # 开始循环生成样本
    for i in range(NUM_SAMPLES):
        # 1. 随机采样光纤类型
        # 让 MP980 占 60% :
        choice_key = np.random.choice(fiber_keys, p=p)
        config = fiber_lib[choice_key]
        base_params = config["params"]
        n_scale = config["noise_scale"]
        wl_limit = config["wl_shift_limit"]
        
        labels.append(choice_key)
        
        # 2. 参数微扰 (Data Augmentation)
        # 引入随机噪声以模拟实验误差和样本多样性
        current_params = np.zeros((NUM_PEAKS, 3))
        for k in range(NUM_PEAKS):
            base_amp, base_cen, base_wid = base_params[k]
            
            # 幅度噪声：受 noise_scale 控制
            current_params[k, 0] = base_amp * (1 + np.random.normal(0, 0.15 * n_scale))
            # 中心波长漂移：受 wl_shift_limit 限制，保持光谱拓扑特征
            current_params[k, 1] = base_cen + np.random.normal(0, wl_limit * 0.5)
            # 宽度变化
            current_params[k, 2] = base_wid * (1 + np.random.normal(0, 0.10 * n_scale))
            
        # 排序并取绝对值，确保物理意义
        current_params = np.abs(current_params)
        current_params = current_params[current_params[:, 1].argsort()]

        # 3. 生成纯净光谱
        clean_spectrum = generate_spectrum_vectorized(wl, current_params)
        
        # 4. 注入环境噪声 (System Noise)
        # 模拟探测器底噪和散粒噪声
        noise_level = np.random.uniform(0.001, 0.02)
        max_clean = np.max(clean_spectrum) if np.max(clean_spectrum) > 0 else 1.0
        
        signal_noise = np.random.normal(0, noise_level * np.abs(clean_spectrum))
        floor_noise = np.random.normal(0, 0.005 * max_clean, clean_spectrum.shape)
        
        noisy_spectrum = np.maximum(clean_spectrum + signal_noise + floor_noise, 0.0)
        
        # 5. 幅度归一化 (Normalization)
        max_val = np.max(noisy_spectrum) if np.max(noisy_spectrum) > 0 else 1.0
        noisy_spectrum /= max_val
        scalers.append(max_val)
        
        # 6. 标签归一化 (Labels)
        y_normalized = current_params.copy()
        y_normalized[:, 0] /= MAX_AMP_SCALE
        y_normalized[:, 1] = (y_normalized[:, 1] - WAVELENGTH_START) / WL_RANGE
        y_normalized[:, 2] /= MAX_WIDTH_SCALE
        
        # 收集数据
        X_data.append(noisy_spectrum)
        y_data.append(y_normalized.flatten()) 
        y_raw_data.append(current_params.flatten())

    # 转换为 Numpy 数组
    X_data = np.array(X_data, dtype=np.float64)
    y_data = np.array(y_data, dtype=np.float64)
    labels = np.array(labels)
    scalers = np.array(scalers, dtype=np.float64)
    y_raw_data = np.array(y_raw_data, dtype=np.float64)

    # 划分数据集 (Train/Validation Split)
    print("正在划分训练集与验证集...")
    X_train, X_val, y_train, y_val, y_raw_train, y_raw_val, s_train, s_val, l_train, l_val = \
        train_test_split(X_data, y_data, y_raw_data, scalers, labels, test_size=0.2, random_state=42)
    
    # 保存数据文件
    print(f"正在保存二进制数据文件至: {OUTPUT_DIR}")
    np.save(os.path.join(OUTPUT_DIR, 'train_X.npy'), X_train)
    np.save(os.path.join(OUTPUT_DIR, 'train_y.npy'), y_train)
    np.save(os.path.join(OUTPUT_DIR, 'train_labels.npy'), l_train)
    np.save(os.path.join(OUTPUT_DIR, 'val_X.npy'), X_val)
    np.save(os.path.join(OUTPUT_DIR, 'val_y.npy'), y_val)
    np.save(os.path.join(OUTPUT_DIR, 'val_labels.npy'), l_val)
    np.save(os.path.join(OUTPUT_DIR, 'scalers_val.npy'), s_val)
    np.save(os.path.join(OUTPUT_DIR, 'val_y_raw.npy'), y_raw_val)

    # ----------------------------------------------------
    # 保存配置文件 (Dataset Configuration) - 关键步骤
    # ----------------------------------------------------
    print("正在生成数据集配置文件...")
    config = {
        "dataset_name": "EDFA_Lorentzian_12Peaks",
        "version": "1.0",
        "simulation_parameters": {
            "num_samples": NUM_SAMPLES,
            "num_peaks": NUM_PEAKS,
            "wavelength_start": WAVELENGTH_START,
            "wavelength_end": WAVELENGTH_END,
            "points": POINTS
        },
        "normalization": {
            "max_amp_scale": MAX_AMP_SCALE,
            "max_width_scale": MAX_WIDTH_SCALE,
            "method": "Global Fixed Scaling for Y, Sample-wise Max Scaling for X"
        },
        "class_names": fiber_keys
    }
    
    with open(os.path.join(OUTPUT_DIR, 'dataset_config.json'), 'w') as f:
        json.dump(config, f, indent=4)

    # ==========================================
    # 5. 验证绘图 (Verification Plots)
    # ==========================================
    plot_dir = os.path.join(OUTPUT_DIR, 'verification_plots')
    if not os.path.exists(plot_dir): os.makedirs(plot_dir)
    
    unique_types = np.unique(l_val)
    colors = plt.cm.viridis(np.linspace(0, 1, NUM_PEAKS))
    
    print(f"生成验证图表至: {plot_dir}")
    for ftype in unique_types:
        # 选取该类型的第一个样本进行可视化
        idx = np.where(l_val == ftype)[0][0]
        
        plt.figure(figsize=(10, 6))
        
        # 绘制带噪声的输入光谱
        plt.plot(wl, X_val[idx], 'k.', alpha=0.3, label='Noisy Input')
        
        # 还原拟合曲线
        y_p = y_val[idx].reshape(-1, 3).copy()
        y_p[:, 0] *= MAX_AMP_SCALE
        y_p[:, 1] = y_p[:, 1] * WL_RANGE + WAVELENGTH_START
        y_p[:, 2] *= MAX_WIDTH_SCALE
        
        fit_curve = generate_spectrum_vectorized(wl, y_p) / s_val[idx]
        plt.plot(wl, fit_curve, 'r-', linewidth=2, label='Total Fit')
        
        # 绘制子峰
        for k in range(NUM_PEAKS):
            sub = lorentzian(wl, *y_p[k]) / s_val[idx]
            plt.plot(wl, sub, '--', color=colors[k], alpha=0.6)
            
        plt.title(f"Fiber Type: {ftype}")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(plot_dir, f"Check_{ftype}.png"))
        plt.close()
        
    print("所有任务已完成。")