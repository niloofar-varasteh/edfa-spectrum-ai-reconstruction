import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit, dual_annealing

# ==========================================
# 1. 物理模型 (Pseudo-Voigt)
# ==========================================
def gaussian(x, amp, center, width_hwhm):
    w = np.maximum(width_hwhm, 1e-6)
    return amp * np.exp(-np.log(2) * ((x - center) / w)**2)

def lorentzian(x, amp, center, width_hwhm):
    w = np.maximum(width_hwhm, 1e-6)
    return amp * (w**2 / ((x - center)**2 + w**2))

def pseudo_voigt(x, amp, center, width_hwhm, eta):
    """
    eta: 洛伦兹比例因子 (0 到 1)。eta=1 是纯洛伦兹，eta=0 是纯高斯。
    """
    eta = np.clip(eta, 0.0, 1.0) # 强制限制在物理意义范围内
    return eta * lorentzian(x, amp, center, width_hwhm) + (1 - eta) * gaussian(x, amp, center, width_hwhm)

def multi_pseudo_voigt(x, *params):
    # 现在每个峰有 4 个参数：amp, center, width, eta
    y = np.zeros_like(x)
    for i in range(0, len(params), 4):
        a = params[i]
        c = params[i+1]
        w = params[i+2]
        e = params[i+3]
        y += pseudo_voigt(x, a, c, w, e)
    return y

def objective_func(params, x, y_target):
    y_pred = multi_pseudo_voigt(x, *params)
    return np.mean((y_target - y_pred)**2)

# ==========================================
# 2. 数据源
# ==========================================

# A. 原始 Git 数据 (Target_MP980)
raw_data_str = """
979.0;1.8e-25
980.0;1.8e-25
981.0;1.8e-25
1451.41; 6.68909857e-26
1454.92; 7.93227320e-26
1457.68; 8.90458856e-26
1461.57; 1.04225911e-25
1465.46; 1.19902015e-25
1469.35; 1.35280472e-25
1473.24; 1.50063634e-25
1477.69; 1.65519260e-25
1483.24; 1.81352707e-25
1489.35; 1.93664492e-25
1495.46; 2.01872349e-25
1501.58; 2.09133145e-25
1507.41; 2.20586263e-25
1511.86; 2.36282210e-25
1514.91; 2.52950474e-25
1516.99; 2.68012973e-25
1518.12; 2.79329329e-25
1519.10; 2.90027245e-25
1519.91; 3.00918222e-25
1521.23; 3.23868578e-25
1522.40; 3.42831796e-25
1522.94; 3.54695963e-25
1523.97; 3.73400448e-25
1524.72; 3.88857278e-25
1525.94; 4.06723252e-25
1526.78; 4.15321244e-25
1527.39; 4.19536743e-25
1528.01; 4.21190845e-25
1528.84; 4.21410298e-25
1529.50; 4.19536743e-25
1529.92; 4.15789633e-25
1530.28; 4.12169099e-25
1531.27; 4.01569147e-25
1531.77; 3.97484761e-25
1532.28; 3.85912336e-25
1532.63; 3.78132555e-25
1532.90; 3.70450020e-25
1535.47; 3.08698004e-25
1535.99; 2.95763339e-25
1536.48; 2.88856274e-25
1536.79; 2.80885285e-25
1537.14; 2.76390219e-25
1537.61; 2.69993591e-25
1538.00; 2.64936733e-25
1538.80; 2.58923268e-25
1539.75; 2.52683577e-25
1540.68; 2.47432224e-25
1541.58; 2.43227320e-25
1542.32; 2.39166206e-25
1543.02; 2.34984574e-25
1543.75; 2.31386425e-25
1544.36; 2.27670274e-25
1545.58; 2.19619505e-25
1546.40; 2.15243378e-25
1547.14; 2.10446402e-25
1548.11; 2.04157189e-25
1549.91; 1.94194846e-25
1552.97; 1.79100807e-25
1556.30; 1.63937318e-25
1559.36; 1.48218220e-25
1561.86; 1.32973704e-25
1564.08; 1.18215346e-25
1566.30; 1.03804243e-25
1568.81; 8.84902768e-26
1571.86; 7.28406296e-26
1575.75; 5.69247533e-26
1581.03; 4.34607111e-26
1587.14; 3.41163817e-26
1593.25; 2.78657830e-26
1599.36; 2.27516568e-26
1608.81; 1.69430196e-26
1614.92; 1.40223723e-26
1621.42; 1.18427220e-26
1627.14; 9.50647871e-27
1633.26; 7.95038467e-27
1639.37; 6.25804940e-27
1645.48; 5.18314188e-27
1649.37; 4.62421900e-27
"""

# B. txt 里的高斯参数 (Typ1, Typ2, Typ3)
txt_ref_data = {
    "Reference_Typ1": {
        "centers": [1450.0, 1475.0, 1501.0, 1525.0, 1533.7, 1550.0, 1565.0, 1585.0],
        "fwhms":   [30.0, 50.0, 40.0, 28.0, 10.0, 18.0, 20.0, 30.0],
        "amps":    [0.03, 0.12, 0.20, 0.38, 0.63, 0.48, 0.11, 0.06]
    },
    "Reference_Typ2": {
        "centers": [1462.0, 1482.0, 1499.0, 1522.0, 1532.0, 1547.0, 1562.0, 1600.0], # 补全为 8 个峰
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
# 3. 核心拟合执行函数
# ==========================================
def perform_fitting(name, x_target, y_target, approx_centers):
    print(f"\n" + "="*50)
    print(f"开始处理: {name}")
    print("="*50)
    
    # 设定边界 (Bounds): 每个峰现在有 4 个参数 (Amp, Center, Width, Eta)
    bounds = []
    for c in approx_centers:
        bounds.append((0.0, 1.5))       # Amp
        bounds.append((c - 10, c + 10)) # Center (±15nm)
        bounds.append((1.5, 35.0))      # Width (HWHM)
        bounds.append((0.0, 1.0))       # Eta (0~1)

    print("  [阶段 1] 全局优化 (Dual Annealing) 中")
    result_global = dual_annealing(
        objective_func,
        bounds=bounds,
        args=(x_target, y_target),
        maxiter=1000,
        seed=42
    )
    print(f"  --> 全局搜索 MSE: {result_global.fun:.6e}")

    print("  [阶段 2] 局部微调 (Curve Fit)...")
    lower_bounds = [b[0] for b in bounds]
    upper_bounds = [b[1] for b in bounds]
    
    popt, _ = curve_fit(
        multi_pseudo_voigt,
        x_target,
        y_target,
        p0=result_global.x,
        bounds=(lower_bounds, upper_bounds),
        maxfev=150000
    )
    
    y_final = multi_pseudo_voigt(x_target, *popt)
    mse_final = np.mean((y_target - y_final)**2)
    print(f"  --> 最终微调 MSE: {mse_final:.6e}")

    # 格式化输出参数
    reshaped_params = np.reshape(popt, (-1, 4))
    # 按照中心波长 (第二列，即索引1) 排序，极其重要！
    sorted_params = reshaped_params[reshaped_params[:, 1].argsort()]

    print(f"\n {name} 参数提取成功！")
    print(f"{name.lower()}_params = np.array([")
    for p in sorted_params:
        print(f"    [{p[0]:.4f}, {p[1]:.2f}, {p[2]:.4f}, {p[3]:.4f}],  # Amp, Cen, Wid, Eta")
    print("])")

 # 可视化 
    plt.figure(figsize=(10, 6))
    plt.plot(x_target, y_target, 'k.', label='Target / Raw Data', alpha=0.3)
    plt.plot(x_target, y_final, 'r-', linewidth=2, label=f'Pseudo-Voigt Total (MSE: {mse_final:.2e})')
    
    # 循环画出每一个分解出来的子峰 
    for i, p in enumerate(sorted_params):
        sub_peak = pseudo_voigt(x_target, *p)
        # 用虚线画出，并标注中心波长
        plt.plot(x_target, sub_peak, '--', alpha=0.6, label=f'Peak {i+1}: {p[1]:.1f}nm')

    plt.title(f"Pseudo-Voigt Fit & Decomposition: {name}")
    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Normalized Absorption")
    # 图例放外侧防止遮挡
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize='small')
    plt.grid(True, linestyle=':', alpha=0.5)
    plt.tight_layout()
    plt.show(block=False)
## ==========================================
# 4. 运行主程序
# ==========================================
if __name__ == "__main__":
    plt.ion() # 开启交互模式，图表连续弹出
    
    # 统一设定要拟合的峰数量 (10 峰) 
    approx_centers_10 = [1460, 1480, 1500, 1515, 1528, 1532, 1542, 1547, 1555, 1575]
    
    # 如果你想做 12 峰，就注释掉上面那行，取消注释下面这行：
    # approx_centers_12 = [1450, 1465, 1480, 1500, 1515, 1528, 1532, 1542, 1547, 1555, 1570, 1585]
    
    # 我们当前使用的中心列表 (修改这里即可切换 10峰 / 12峰)
    current_approx_centers = approx_centers_10
    
    # ------------------------------------
    # 处理 1：原始 Git 数据 (Target_MP980)
    # ------------------------------------
    wl_list, abs_list = [], []
    for line in raw_data_str.strip().split('\n'):
        parts = line.split(';')
        wl, val = float(parts[0]), float(parts[1])
        if wl > 1400: # 过滤掉 980nm 的泵浦
            wl_list.append(wl)
            abs_list.append(val)
    
    x_mp980 = np.array(wl_list)
    y_mp980 = np.array(abs_list)
    y_mp980_norm = y_mp980 / np.max(y_mp980) # 归一化
    
    # 扩充10 个中心波长
    perform_fitting("Target_MP980", x_mp980, y_mp980_norm, current_approx_centers)

    # ------------------------------------
    # 处理 2：文献高斯参考数据 (Typ1, Typ2, Typ3)
    # ------------------------------------
    x_ref = np.linspace(1440, 1600, 500) # 生成高斯曲线的虚拟横坐标
    
    for name, data in txt_ref_data.items():
        y_ref_target = np.zeros_like(x_ref)
        centers_gt = data['centers']
        fwhms_gt = data['fwhms']
        amps_gt = data['amps']
        
        # 依然用原来的 8 个物理参数合成那条标准曲线 (Ground Truth 不变)
        for c, f, a in zip(centers_gt, fwhms_gt, amps_gt):
            y_ref_target += gaussian(x_ref, a, c, f / 2.0)
            
        # 用 10 个峰去拟合这条曲线
        perform_fitting(name, x_ref, y_ref_target, current_approx_centers)

    print("\n所有任务执行完毕！")
    plt.show(block=True) # 保持图表显示