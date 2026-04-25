import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit, dual_annealing

# ==========================================
# 1. 定义物理模型
# ==========================================

# A. 目标模型：高斯 (用于合成标准截面)
# txt 里的参数是高斯的，且宽度是 FWHM，公式里用 HWHM = FWHM / 2
def gaussian(x, amp, center, width_hwhm):
    return amp * np.exp(-np.log(2) * ((x - center) / width_hwhm)**2)

# B. 拟合模型：洛伦兹 (我们要生成的 AI 参数)
def lorentzian(x, amp, center, width_hwhm):
    # 防止宽度为0
    width_hwhm = np.maximum(width_hwhm, 1e-6)
    return amp * (width_hwhm**2 / ((x - center)**2 + width_hwhm**2))

# 多峰洛伦兹函数 (8个峰叠加) - 用于 curve_fit
def multi_lorentzian(x, *params):
    y = np.zeros_like(x)
    for i in range(0, len(params), 3):
        a = params[i]
        c = params[i+1]
        w = params[i+2]
        y += lorentzian(x, a, c, w)
    return y

# 目标函数 - 用于 dual_annealing (计算 MSE)
def objective_func(params, x, y_target):
    y_pred = multi_lorentzian(x, *params)
    # 返回均方误差
    return np.mean((y_target - y_pred)**2)

# ==========================================
# 2. 原始数据 (来自 EDF_cross_sections.txt)
#    这些是高斯参数！
# ==========================================
raw_data = {
    "Reference_Typ1": {
        "centers": [1450.0, 1475.0, 1501.0, 1525.0, 1533.7, 1550.0, 1565.0, 1585.0],
        "fwhms":   [30.0, 50.0, 40.0, 28.0, 10.0, 18.0, 20.0, 30.0],
        "amps":    [0.03, 0.12, 0.20, 0.38, 0.63, 0.48, 0.11, 0.06]
    },
    "Reference_Typ2": {
        "centers": [1462.0, 1482.0, 1499.0, 1522.0, 1532.0, 1547.0, 1562.0, 1570.0],
        "fwhms":   [30.0, 35.0, 36.0, 34.0, 13.0, 30.0, 30.0, 10.0],
        "amps":    [0.05, 0.20, 0.24, 0.43, 0.42, 0.40, 0.15, 0.0] 
    },
    "Reference_Typ3": {
        "centers": [1440.0, 1482.0, 1492.0, 1515.0, 1530.0, 1544.0, 1555.0, 1570.0],
        "fwhms":   [40.0, 50.0, 29.0, 29.0, 16.5, 17.0, 25.0, 35.0],
        "amps":    [0.03, 0.31, 0.17, 0.37, 0.74, 0.28, 0.30, 0.07]
    }
}

# ==========================================
# 3. 核心处理逻辑 (两阶段优化)
# ==========================================
def process_fiber(name, data):
    print(f"\n{'='*20} Processing {name} {'='*20}")
    
    # --- A. 合成目标截面 (Synthesize Ground Truth) ---
    # 利用 txt 里的高斯参数，画出那条需要被模仿的曲线
    x_wl = np.linspace(1440, 1600, 500) # 采样点
    y_target = np.zeros_like(x_wl)
    
    centers_gt = data['centers']
    fwhms_gt = data['fwhms']
    amps_gt = data['amps']
    
    for c, f, a in zip(centers_gt, fwhms_gt, amps_gt):
        # 注意：这里用 Gaussian 函数生成目标
        # 且 txt 给的是 FWHM，这里要除以 2 变成 HWHM
        y_target += gaussian(x_wl, a, c, f / 2.0)

    # --- B. 配置参数边界 (Bounds) ---
    # Global Optimization 需要明确的搜索范围
    bounds = []
    # 针对 8 个峰，每个峰有 (Amp, Center, Width) 3个参数
    for c in centers_gt:
        bounds.append((0.0, 1.5))       # Amp范围
        bounds.append((c - 15, c + 15)) # Center范围 (在原位置附近搜索)
        bounds.append((0.5, 60.0))      # Width范围 (HWHM)

    # --- C. 第一阶段：全局优化 (Dual Annealing) ---
    print(f" [Stage 1] Global Optimization (Dual Annealing)...")
    print("   这可能需要几秒钟，正在寻找最佳初始值...")
    
    # 这是一个比较耗时的操作，maxiter越高越准
    result_global = dual_annealing(
        objective_func, 
        bounds=bounds, 
        args=(x_wl, y_target), 
        maxiter=500,  # 迭代次数，可根据速度调整
        seed=42
    )
    
    p0_from_global = result_global.x
    print(f"   全局搜索 MSE: {result_global.fun:.6e}")

    # --- D. 第二阶段：局部微调 (Curve Fit) ---
    print(f"🔧 [Stage 2] Local Refinement (Curve Fit)...")
    
    # 为了 curve_fit 的 bounds 格式，我们需要转换一下
    lower_bounds = [b[0] for b in bounds]
    upper_bounds = [b[1] for b in bounds]
    
    popt, _ = curve_fit(
        multi_lorentzian, 
        x_wl, 
        y_target, 
        p0=p0_from_global, # 接力：使用全局搜索的结果作为起点
        bounds=(lower_bounds, upper_bounds),
        maxfev=100000
    )
    
    # 计算最终误差
    y_final = multi_lorentzian(x_wl, *popt)
    mse_final = np.mean((y_target - y_final)**2)
    print(f"✅ Final Fit Converged! MSE: {mse_final:.6e}")

    # --- E. 格式化输出代码 ---
    reshaped = popt.reshape(-1, 3)
    
    print(f"\n# --- 复制下面的代码到 data_lorentzian_labor.py ---")
    print(f"# {name} Optimized Parameters (Dual-Stage Fit)")
    
    # 输出 Amps
    print(f"typ_amps    = np.array([", end="")
    print(", ".join([f"{row[0]:.4f}" for row in reshaped]) + "])")
    
    # 输出 Centers
    print(f"typ_centers = np.array([", end="")
    print(", ".join([f"{row[1]:.2f}" for row in reshaped]) + "])")
    
    # 输出 Widths
    print(f"typ_widths  = np.array([", end="")
    print(", ".join([f"{row[2]:.4f}" for row in reshaped]) + "])")
    print("# 注意：这里的宽度已经是拟合好的 HWHM，无需再除以 2")
    print("# ----------------------------------------------")

    # (可选) 简单的可视化检查
    # plt.figure()
    # plt.plot(x_wl, y_target, 'k-', label='Gaussian Target')
    # plt.plot(x_wl, y_final, 'r--', label='Lorentzian Fit')
    # plt.title(name)
    # plt.show()

# ==========================================
# 4. 执行程序
# ==========================================
if __name__ == "__main__":
    for name, data in raw_data.items():
        process_fiber(name, data)