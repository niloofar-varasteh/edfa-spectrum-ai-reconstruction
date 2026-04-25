import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit, dual_annealing

# ==========================================
# 1. 物理模型
# ==========================================
def gaussian(x, amp, center, width_hwhm):
    w = np.maximum(width_hwhm, 1e-6)
    return amp * np.exp(-np.log(2) * ((x - center) / w)**2)

def lorentzian(x, amp, center, width_hwhm):
    w = np.maximum(width_hwhm, 1e-6)
    return amp * (w**2 / ((x - center)**2 + w**2))

def multi_lorentzian(x, *params):
    y = np.zeros_like(x)
    for i in range(0, len(params), 3):
        a, c, w = params[i], params[i+1], params[i+2]
        y += lorentzian(x, a, c, w)
    return y

def objective_func(params, x, y_target):
    y_pred = multi_lorentzian(x, *params)
    return np.mean((y_target - y_pred)**2)

# ==========================================
# 2. 原始数据源 ( Typ1-3)
# ==========================================

#  Reference Typ1-3 高斯参数
txt_ref_data = {
    "Reference_Typ1": {"c": [1450, 1475, 1501, 1525, 1533.7, 1550, 1565, 1585], "w": [30, 50, 40, 28, 10, 18, 20, 30], "a": [0.03, 0.12, 0.20, 0.38, 0.63, 0.48, 0.11, 0.06]},
    "Reference_Typ2": {"c": [1462, 1482, 1499, 1522, 1532, 1547, 1562, 1570], "w": [30, 35, 36, 34, 13, 30, 30, 10], "a": [0.05, 0.20, 0.24, 0.43, 0.42, 0.40, 0.15, 0.0]},
    "Reference_Typ3": {"c": [1440, 1482, 1492, 1515, 1530, 1544, 1555, 1570], "w": [40, 50, 29, 29, 16.5, 17, 25, 35], "a": [0.03, 0.31, 0.17, 0.37, 0.74, 0.28, 0.30, 0.07]}
}
x_ref = np.linspace(1440, 1600, 500)

# ==========================================
# 3. 拟合
# ==========================================
def perform_fitting(name, x_target, y_target, approx_centers, peak_type_str):
    print(f"\n  ➤ 正在拟合: {name} ... ", end="", flush=True)
    
    bounds = []
    for c in approx_centers:
        bounds.append((0.0, 1.5))       
        bounds.append((c -10,c+10))
        bounds.append((1.5, 35.0))     #宽度下限提高到 1.5！

    # Stage 1: Dual Annealing
    result_global = dual_annealing(
        objective_func, bounds=bounds, args=(x_target, y_target), maxiter=500, seed=42
    )
    
    # Stage 2: Curve Fit
    lower_bounds = [b[0] for b in bounds]
    upper_bounds = [b[1] for b in bounds]
    popt, _ = curve_fit(
        multi_lorentzian, x_target, y_target, p0=result_global.x,
        bounds=(lower_bounds, upper_bounds), maxfev=100000
    )
    
    reshaped_params = np.reshape(popt, (-1, 3))
    sorted_params = reshaped_params[reshaped_params[:, 1].argsort()]
    
    mse = np.mean((y_target - multi_lorentzian(x_target, *popt))**2)
    print(f"完成! (MSE: {mse:.2e})")
    
    # 打印为可直接复制的 Numpy 数组格式
    print(f"    {name.lower()}_params = np.array([")
    for p in sorted_params:
        print(f"        [{p[0]:.4f}, {p[1]:.2f}, {p[2]:.4f}],  # Amp, Center, Width")
    print("    ])")

# ==========================================
# 4. 统一运行入口
# ==========================================
if __name__ == "__main__":
    
    # 定义要提取的配置
    configs = {
        "8 PEAKS CONFIGURATION": [1480, 1500, 1528, 1532, 1542, 1547, 1555, 1565], # 8峰的锚点
        "10 PEAKS CONFIGURATION": [1460, 1480, 1500, 1515, 1528, 1532, 1542, 1547, 1555, 1575],
        "12 PEAKS CONFIGURATION": [1450, 1465, 1480, 1500, 1515, 1528, 1532, 1542, 1547, 1555, 1570, 1585]
    }

    for config_name, approx_centers in configs.items():
        print(f"\n{'='*60}")
        print(f" {config_name}")
        print(f"{'='*60}")
        
        
        # 拟合 Typ1, Typ2, Typ3
        for ref_name, data in txt_ref_data.items():
            # 先生成平滑的高斯目标曲线
            y_ref_target = np.zeros_like(x_ref)
            for c, fwhm, a in zip(data['c'], data['w'], data['a']):
                y_ref_target += gaussian(x_ref, a, c, fwhm / 2.0)
            
            # 再用多峰洛伦兹去硬拟合它
            perform_fitting(ref_name, x_ref, y_ref_target, approx_centers, config_name)

    print("\n✅ 所有洛伦兹基准参数提取完毕！请将对应的数组复制到文件中")