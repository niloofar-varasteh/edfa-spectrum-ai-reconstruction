import numpy as np
import matplotlib.pyplot as plt
import os
import json
from sklearn.model_selection import train_test_split

"""
EDFA 吸收截面光谱数据生成脚本 (Physics-Informed)
描述: 基于真实物理实验参数（Miniscalco/HFT Dataset）生成不同基质的掺铒光纤光谱。
      包含 L22(Silicate), L28(Phosphate), F88(Fluoride) 等典型拓扑结构。
"""

# ==========================================
# 1. 全局配置与常量 (Configuration)
# ==========================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "dataset_output_labor(gaussian_12p)")
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# 仿真参数
NUM_SAMPLES = 10000        # 总生成样本数
NUM_PEAKS = 12            # 洛伦兹峰数量
WAVELENGTH_START = 1450    # 起始波长 (nm)
WAVELENGTH_END = 1650      # 终止波长 (nm)
POINTS = 401               # 采样点数

# 归一化缩放因子 (用于反归一化验证)
MAX_AMP_SCALE = 2.0
MAX_WIDTH_SCALE = 40.0
WL_RANGE = WAVELENGTH_END - WAVELENGTH_START

# ==========================================
# 2. 物理模型: 高斯函数 (Gaussian Model)
# ==========================================
def gaussian(wavelength, amp, center, width):
    """
    计算单个高斯峰形状
    Formula: A * exp(-ln(2) * ((x-c)/w)^2)
    :param width: HWHM (半高半宽)
    """
    width = np.maximum(width, 1e-6)
    return amp * np.exp(-np.log(2) * ((wavelength - center) / width)**2)

def generate_spectrum_vectorized(wavelengths, params_array):
    """
    向量化生成总光谱
    """
    total_spectrum = np.zeros_like(wavelengths)
    for i in range(params_array.shape[0]):
        amp, center, width = params_array[i]
        total_spectrum += gaussian(wavelengths, amp, center, width)
    return total_spectrum

# ==========================================
# 3. 光纤参数库 
# ==========================================
def get_fiber_library():
    #  MP980 - 高斯 12 峰 (演进版)
    target_mp980_params = np.array([
    [0.1047, 1452.16, 13.7974],
    [0.1841, 1471.86, 14.3480],
    [0.4389, 1497.09, 19.3385],
    [0.1609, 1511.31, 8.3357],
    [0.0432, 1515.10, 4.0567],
    [0.9280, 1529.25, 9.2089],
    [0.0718, 1540.44, 2.7173],
    [0.1615, 1544.27, 4.0837],
    [0.2187, 1549.43, 6.4892],
    [0.2980, 1559.09, 10.0221],
    [0.0692, 1575.78, 8.9247],
    [0.0621, 1592.66, 14.1121],
])
    # 零填充辅助函数
    def pad_12(p8):
        padding = np.array([[0.0, 1410.0, 10.0], [0.0, 1430.0, 10.0], [0.0, 1620.0, 10.0], [0.0, 1640.0, 10.0]])
        return np.vstack([p8, padding])

    # 📚 参考光纤 (补齐至 12 峰)
    typ1_8p = np.array([[0.03, 1450.0, 15.0], [0.12, 1475.0, 25.0], [0.20, 1501.0, 20.0], [0.38, 1525.0, 14.0], [0.63, 1533.7, 5.0], [0.48, 1550.0, 9.0], [0.11, 1565.0, 10.0], [0.06, 1585.0, 15.0]])
    typ2_8p = np.array([[0.05, 1462.0, 15.0], [0.20, 1482.0, 17.5], [0.24, 1499.0, 18.0], [0.43, 1522.0, 17.0], [0.42, 1532.0, 6.5], [0.40, 1547.0, 15.0], [0.15, 1562.0, 15.0], [0.00, 1570.0, 5.0]])
    typ3_8p = np.array([[0.03, 1440.0, 20.0], [0.31, 1482.0, 25.0], [0.17, 1492.0, 14.5], [0.37, 1515.0, 14.5], [0.74, 1530.0, 8.25], [0.28, 1544.0, 8.5], [0.30, 1555.0, 12.5], [0.07, 1570.0, 17.5]])

    fiber_lib = {
        "Target_MP980":   {"params": target_mp980_params, "noise_scale": 0.6, "wl_shift_limit": 0.5},
        "Reference_Typ1": {"params": pad_12(typ1_8p), "noise_scale": 1.3, "wl_shift_limit": 2.0},
        "Reference_Typ2": {"params": pad_12(typ2_8p), "noise_scale": 1.0, "wl_shift_limit": 1.0},
        "Reference_Typ3": {"params": pad_12(typ3_8p), "noise_scale": 1.1, "wl_shift_limit": 1.5}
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
    
    # 采样权重: 60% Target, 40% References
    target_prob = 0.60
    ref_prob = (1.0 - target_prob) / (len(fiber_keys) - 1)
    weights = [target_prob if 'Target' in k else ref_prob for k in fiber_keys]
    p = np.array(weights) / np.sum(weights)

    print(f"采样分布: {dict(zip(fiber_keys, np.round(p, 2)))}")

    # 开始循环生成样本
    for i in range(NUM_SAMPLES):
        # 1. 随机采样光纤类型
        choice_key = np.random.choice(fiber_keys, p=p)
        config = fiber_lib[choice_key]
        
        # [修复 Bug] 这里的 keys 必须与 get_fiber_library 返回的一致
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
        "dataset_name": "EDFA_Gaussian_12peaks",
        "version": "2.0_PhysicsInformed",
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
        try:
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
                sub = gaussian(wl, *y_p[k]) / s_val[idx]
                plt.plot(wl, sub, '--', color=colors[k], alpha=0.6)
                
            plt.title(f"Fiber Type: {ftype}")
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.savefig(os.path.join(plot_dir, f"Check_{ftype}.png"))
            plt.close()
        except IndexError:
            print(f"警告: 验证集中未找到类型 {ftype} 的样本，跳过绘图。")
            
    print("所有任务已完成。")