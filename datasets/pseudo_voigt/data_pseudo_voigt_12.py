import numpy as np
import matplotlib.pyplot as plt
import os
import json
from sklearn.model_selection import train_test_split

"""
EDFA 吸收截面光谱数据生成脚本 (Pseudo-Voigt, 12 Peaks)
描述: 基于 Pseudo-Voigt 模型，生成带混合加宽机制的 12 峰 EDFA 光谱数据集。
"""

# ==========================================
# 1. 全局配置与常量
# ==========================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "dataset_output_pseudo_voigt_12p") 
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

NUM_SAMPLES = 10000        
NUM_PEAKS = 12             # 【修改处 1】峰数量改为 12
WAVELENGTH_START = 1450    
WAVELENGTH_END = 1650      
POINTS = 401               

# 归一化缩放因子 
MAX_AMP_SCALE = 2.0
MAX_WIDTH_SCALE = 40.0
WL_RANGE = WAVELENGTH_END - WAVELENGTH_START
# 注意：Eta 不需要 Scale，因为它本身就是 0~1

# ==========================================
# 2. 物理模型 (Pseudo-Voigt)
# ==========================================
def gaussian(x, amp, center, width):
    w = np.maximum(width, 1e-6)
    return amp * np.exp(-np.log(2) * ((x - center) / w)**2)

def lorentzian(x, amp, center, width):
    w = np.maximum(width, 1e-6)
    return amp * (w**2 / ((x - center)**2 + w**2))

def pseudo_voigt(x, amp, center, width, eta):
    eta = np.clip(eta, 0.0, 1.0)
    return eta * lorentzian(x, amp, center, width) + (1 - eta) * gaussian(x, amp, center, width)

def generate_spectrum_vectorized(wavelengths, params_array):
    total_spectrum = np.zeros_like(wavelengths)
    for i in range(params_array.shape[0]):
        # 【修改处 2】解包 4 个参数
        amp, center, width, eta = params_array[i] 
        total_spectrum += pseudo_voigt(wavelengths, amp, center, width, eta)
    return total_spectrum

# ==========================================
# 3. 光纤参数库 (12 峰参数)
# ==========================================
def get_fiber_library():
    
    target_mp980_params = np.array([
    [0.0789, 1459.49, 21.0924, 0.1390],  # Amp, Cen, Wid, Eta
    [0.0553, 1474.99, 21.2980, 0.8413],  # Amp, Cen, Wid, Eta
    [0.0008, 1482.34, 26.6653, 0.3833],  # Amp, Cen, Wid, Eta
    [0.3706, 1495.91, 26.2230, 0.0306],  # Amp, Cen, Wid, Eta
    [0.3228, 1522.24, 13.7420, 0.6880],  # Amp, Cen, Wid, Eta
    [0.2494, 1525.00, 5.9002, 0.9556],  # Amp, Cen, Wid, Eta
    [0.4223, 1531.03, 5.3780, 0.0000],  # Amp, Cen, Wid, Eta
    [0.0911, 1540.25, 4.2208, 1.0000],  # Amp, Cen, Wid, Eta
    [0.1554, 1543.89, 6.3936, 0.6160],  # Amp, Cen, Wid, Eta
    [0.2604, 1554.10, 12.3679, 0.0001],  # Amp, Cen, Wid, Eta
    [0.0607, 1571.09, 18.9912, 0.4205],  # Amp, Cen, Wid, Eta
    [0.0266, 1594.82, 32.3961, 0.2992],  # Amp, Cen, Wid, Eta
    ])



    reference_typ1_params = np.array([
        [0.03, 1450.0, 15.00, 0.0000],  # Amp, Cen, Wid(HWHM), Eta
        [0.12, 1475.0, 25.00, 0.0000],  
        [0.20, 1501.0, 20.00, 0.0000],  
        [0.38, 1525.0, 14.00, 0.0000],  
        [0.63, 1533.7, 5.00,  0.0000],  
        [0.48, 1550.0, 9.00,  0.0000],  
        [0.11, 1565.0, 10.00, 0.0000],  
        [0.06, 1585.0, 15.00, 0.0000],  
        [0.00, 1420.0, 10.00, 0.0000],  
        [0.00, 1430.0, 10.00, 0.0000],
        [0.00, 1590.0, 10.00, 0.0000],  
        [0.00, 1600.0, 10.00, 0.0000],
    ])

    reference_typ2_params = np.array([
        [0.05, 1462.0, 15.00, 0.0000],  
        [0.20, 1482.0, 17.50, 0.0000],  
        [0.24, 1499.0, 18.00, 0.0000],  
        [0.43, 1522.0, 17.00, 0.0000],  
        [0.42, 1532.0, 6.50,  0.0000],  
        [0.40, 1547.0, 15.00, 0.0000],  
        [0.15, 1562.0, 15.00, 0.0000],  
        [0.00, 1570.0, 5.00,  0.0000],  # txt 中此处振幅未给，默认0
        [0.00, 1420.0, 10.00, 0.0000],  
        [0.00, 1430.0, 10.00, 0.0000],
        [0.00, 1590.0, 10.00, 0.0000],  
        [0.00, 1600.0, 10.00, 0.0000],
    ])

    reference_typ3_params = np.array([
        [0.03, 1440.0, 20.00, 0.0000],  
        [0.31, 1482.0, 25.00, 0.0000],  
        [0.17, 1492.0, 14.50, 0.0000],  
        [0.37, 1515.0, 14.50, 0.0000],  
        [0.74, 1530.0, 8.25,  0.0000],  
        [0.28, 1544.0, 8.50,  0.0000],  
        [0.30, 1555.0, 12.50, 0.0000],  
        [0.07, 1570.0, 17.50, 0.0000],  
        [0.00, 1420.0, 10.00, 0.0000],  
        [0.00, 1430.0, 10.00, 0.0000],
        [0.00, 1590.0, 10.00, 0.0000],  
        [0.00, 1600.0, 10.00, 0.0000],
    ])
    # ------------------------------------------------------------- 

    fiber_lib = {
        "Target_MP980": { 
            "params": target_mp980_params,
            "noise_scale": 0.6,        
            "wl_shift_limit": 0.5      
        },
        "Reference_Typ1": { 
            "params": reference_typ1_params,
            "noise_scale": 1.3,   
            "wl_shift_limit": 2.0 
        },
        "Reference_Typ2": {
            "params": reference_typ2_params,
            "noise_scale": 1.0,
            "wl_shift_limit": 1.0
        },
        "Reference_Typ3": { 
            "params": reference_typ3_params,
            "noise_scale": 1.1,
            "wl_shift_limit": 1.5
        }
    }
    return fiber_lib

# ==========================================
# 4. 主程序 (数据生成)
# ==========================================
if __name__ == "__main__":
    print(f"开始生成数据集，样本总数: {NUM_SAMPLES} ...")
    
    wl = np.linspace(WAVELENGTH_START, WAVELENGTH_END, POINTS)
    X_data, y_data, y_raw_data, scalers, labels = [], [], [], [], []
    
    fiber_lib = get_fiber_library()
    fiber_keys = list(fiber_lib.keys())
    
    target_prob = 0.60
    ref_prob = (1.0 - target_prob) / (len(fiber_keys) - 1)
    weights = [target_prob if 'Target' in k else ref_prob for k in fiber_keys]
    p = np.array(weights) / np.sum(weights)

    for i in range(NUM_SAMPLES):
        choice_key = np.random.choice(fiber_keys, p=p)
        config = fiber_lib[choice_key]
        base_params = config["params"]
        n_scale = config["noise_scale"]
        wl_limit = config["wl_shift_limit"]
        
        labels.append(choice_key)
        
        # 分配 4 个参数的空间 (NUM_PEAKS, 4)
        current_params = np.zeros((NUM_PEAKS, 4))
        
        # 全局物理扰动
        width_factor = np.random.uniform(0.8, 1.2)
        host_shift = np.random.uniform(-1.0, 1.0)
        conc_factor = np.random.uniform(0.8, 1.5)
        shape_distortion = 0.05

        for k in range(NUM_PEAKS):
            base_amp, base_cen, base_wid, base_eta = base_params[k]
            
            amp_noise = np.clip(np.random.normal(1.0, shape_distortion), 0.5, 1.5)
            current_params[k, 0] = base_amp * conc_factor * amp_noise
            current_params[k, 1] = base_cen + host_shift + np.random.normal(0, 0.4)
            current_params[k, 2] = base_wid * width_factor * np.random.normal(1.0, 0.1)
            
            # 【核心修改】Eta 的扰动，并严格限制在 [0, 1] 之间
            eta_noise = np.random.normal(0, 0.03 * n_scale)
            current_params[k, 3] = np.clip(base_eta + eta_noise, 0.0, 1.0)
            
        current_params = np.abs(current_params)
        current_params = current_params[current_params[:, 1].argsort()]

        clean_spectrum = generate_spectrum_vectorized(wl, current_params)
        
        # 注入噪声
        noise_level = np.random.uniform(0.001, 0.02)
        max_clean = np.max(clean_spectrum) if np.max(clean_spectrum) > 0 else 1.0
        signal_noise = np.random.normal(0, noise_level * np.abs(clean_spectrum))
        floor_noise = np.random.normal(0, 0.005 * max_clean, clean_spectrum.shape)
        
        noisy_spectrum = np.maximum(clean_spectrum + signal_noise + floor_noise, 0.0)
        
        max_val = np.max(noisy_spectrum) if np.max(noisy_spectrum) > 0 else 1.0
        noisy_spectrum /= max_val
        scalers.append(max_val)
        
        # 【修改处 4】Y 的归一化，跳过 Eta
        y_normalized = current_params.copy()
        y_normalized[:, 0] /= MAX_AMP_SCALE
        y_normalized[:, 1] = (y_normalized[:, 1] - WAVELENGTH_START) / WL_RANGE
        y_normalized[:, 2] /= MAX_WIDTH_SCALE
        # 注意：y_normalized[:, 3] 已经是 0~1 的 Eta，无需缩放！
        
        X_data.append(noisy_spectrum)
        y_data.append(y_normalized.flatten()) # 此时展平后是 10*4=40 个特征
        y_raw_data.append(current_params.flatten())

    X_data = np.array(X_data, dtype=np.float64)
    y_data = np.array(y_data, dtype=np.float64)
    labels = np.array(labels)
    scalers = np.array(scalers, dtype=np.float64)
    y_raw_data = np.array(y_raw_data, dtype=np.float64)

    X_train, X_val, y_train, y_val, y_raw_train, y_raw_val, s_train, s_val, l_train, l_val = \
        train_test_split(X_data, y_data, y_raw_data, scalers, labels, test_size=0.2, random_state=42)
    
    print(f"正在保存二进制数据文件至: {OUTPUT_DIR}")
    np.save(os.path.join(OUTPUT_DIR, 'train_X.npy'), X_train)
    np.save(os.path.join(OUTPUT_DIR, 'train_y.npy'), y_train) # 这里的 y 现在是 (_, 40) 维！
    np.save(os.path.join(OUTPUT_DIR, 'train_labels.npy'), l_train)
    np.save(os.path.join(OUTPUT_DIR, 'val_X.npy'), X_val)
    np.save(os.path.join(OUTPUT_DIR, 'val_y.npy'), y_val)
    np.save(os.path.join(OUTPUT_DIR, 'val_labels.npy'), l_val)
    np.save(os.path.join(OUTPUT_DIR, 'scalers_val.npy'), s_val)
    np.save(os.path.join(OUTPUT_DIR, 'val_y_raw.npy'), y_raw_val)

    config = {
        "dataset_name": "EDFA_PseudoVoigt_10Peaks",
        "simulation_parameters": {"num_peaks": NUM_PEAKS},
        "normalization": {"max_amp": MAX_AMP_SCALE, "max_width": MAX_WIDTH_SCALE}
    }
    with open(os.path.join(OUTPUT_DIR, 'dataset_config.json'), 'w') as f:
        json.dump(config, f, indent=4)

    # ==========================================
    # 5. 验证绘图
    # ==========================================
    plot_dir = os.path.join(OUTPUT_DIR, 'verification_plots')
    if not os.path.exists(plot_dir): os.makedirs(plot_dir)
    
    unique_types = np.unique(l_val)
    colors = plt.cm.viridis(np.linspace(0, 1, NUM_PEAKS))
    
    print(f"生成验证图表至: {plot_dir}")
    for ftype in unique_types:
        try:
            idx = np.where(l_val == ftype)[0][0]
            
            plt.figure(figsize=(10, 6))
            plt.plot(wl, X_val[idx], 'k.', alpha=0.3, label='Noisy Input')
            
            # 【修改处 5】画图反归一化时重塑为 (-1, 4)
            y_p = y_val[idx].reshape(-1, 4).copy()
            y_p[:, 0] *= MAX_AMP_SCALE
            y_p[:, 1] = y_p[:, 1] * WL_RANGE + WAVELENGTH_START
            y_p[:, 2] *= MAX_WIDTH_SCALE
            
            fit_curve = generate_spectrum_vectorized(wl, y_p) / s_val[idx]
            plt.plot(wl, fit_curve, 'r-', linewidth=2, label='Total Fit')
            
            for k in range(NUM_PEAKS):
                # 传入 4 个参数给 pseudo_voigt
                sub = pseudo_voigt(wl, *y_p[k]) / s_val[idx]
                plt.plot(wl, sub, '--', color=colors[k], alpha=0.6, label=f"Peak {k+1}")
                
            plt.title(f"Fiber Type: {ftype}")
            plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize='small')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(plot_dir, f"Check_{ftype}.png"))
            plt.close()
        except Exception as e:
            print(f"Error plotting {ftype}: {e}")
            
    print("任务完成")