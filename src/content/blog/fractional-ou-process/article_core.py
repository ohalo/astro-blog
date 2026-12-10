#!/usr/bin/env python3
"""
分数阶 Ornstein-Uhlenbeck 过程：长记忆均值回复与粗糙波动率
核心数值实验 — 产出结果字典与 5 张 PNG 图
"""
import numpy as np
import json
import os

np.random.seed(20261116)

# ============================================================
# 1. Fractional Gaussian Noise (fGn) 生成
# ============================================================
def generate_fgn(n, H, seed=42):
    """
    用 FFT 法生成长记忆分数高斯噪声
    H: Hurst 指数 (0.5 = 无记忆, >0.5 = 长记忆持久, <0.5 = 反持久)
    """
    rng = np.random.RandomState(seed)

    # 协方差函数
    gamma = np.zeros(n)
    for k in range(n):
        gamma[k] = 0.5 * (abs(k + 1) ** (2 * H) - 2 * abs(k) ** (2 * H) + abs(k - 1) ** (2 * H))

    # FFT 法
    N = 2 ** int(np.ceil(np.log2(4 * n)))
    gamma_padded = np.zeros(N)
    gamma_padded[:n] = gamma
    gamma_padded[N - n + 1:] = gamma[1:n][::-1]

    cov_diag = np.fft.ifft(gamma_padded).real
    # 确保非负
    cov_diag = np.maximum(cov_diag, 1e-10)

    L = np.fft.ifft(np.sqrt(cov_diag)).real
    z = rng.randn(N)

    x = np.real(np.fft.ifft(L * np.fft.fft(z))).astype(np.float64)

    # 标准化
    x = (x - np.mean(x)) / np.std(x)

    return x[:n]


# ============================================================
# 2. Fractional OU Process 求解 (CLE 法)
# ============================================================
def fractional_ou_process(T, dt, kappa, sigma, H, seed=42):
    """
    分数阶 OU 过程数值求解
    dX(t) = -kappa * X(t) dt + sigma * dW^H(t)

    使用 Cholesky / CLE (Contraction Lemma Equation) 近似
    """
    n = int(T / dt)
    t = np.arange(n) * dt

    # 生成长记忆噪声
    fgn = generate_fgn(n, H, seed=seed)
    dW_H = sigma * fgn * np.sqrt(dt)

    # Euler 积分 (分数阶 OU 的简化求解)
    X = np.zeros(n)
    for i in range(1, n):
        X[i] = X[i - 1] + (-kappa * X[i - 1] * dt + dW_H[i])

    return t, X


# ============================================================
# 3. Hurst 指数估计 (R-Hurst 法)
# ============================================================
def hurst_r_method(X, max_lag=100):
    """
    用 R-Hurst (Rangex/Std) 方法估计 Hurst 指数
    """
    n = len(X)
    lags = np.arange(2, min(max_lag, n // 4))

    R_vals = []
    S_vals = []

    for lag in lags:
        # 滑动窗口
        windows = []
        for i in range(0, n - lag + 1, lag):
            window = X[i:i + lag]
            R = np.max(window) - np.min(window)
            S = np.std(window)
            if S > 1e-10:
                windows.append(R / S)

        if windows:
            R_vals.append(np.mean(windows))
            S_vals.append(np.mean([np.std(X[i:i + lag]) for i in range(0, n - lag + 1, lag)]))

    R_vals = np.array(R_vals)
    S_vals = np.array(S_vals)

    mask = S_vals > 1e-10
    if np.sum(mask) < 3:
        return 0.5, np.nan

    log_R = np.log(R_vals[mask])
    log_S = np.log(S_vals[mask])

    # 线性回归
    coeffs = np.polyfit(log_S, log_R, 1)
    H_est = coeffs[0]

    return H_est, coeffs[1]


# ============================================================
# 4. 运行实验
# ============================================================
# 参数
T_total = 252
dt = 1.0
kappa = 1.5
sigma = 0.3

# --- 实验 1: 不同 H 的路径对比 ---
H_vals = [0.3, 0.4, 0.5, 0.6, 0.7]
rng_paths = np.random.RandomState(42)
fgn_paths = {}

for H in H_vals:
    t, X = fractional_ou_process(T_total, dt, kappa, sigma, H, seed=42)
    fgn_paths[H] = X

# 用相同随机数做对比
t, X_05 = fractional_ou_process(T_total, dt, kappa, sigma, 0.5, seed=42)

# --- 实验 2: Hurst 估计精度 ---
H_true_scan = np.linspace(0.25, 0.75, 9)
H_est_results = []

for H_true in H_true_scan:
    X_test = generate_fgn(5000, H_true, seed=42)
    H_est, intercept = hurst_r_method(X_test)
    H_est_results.append({
        "H_true": H_true,
        "H_est": float(H_est),
        "bias": float(H_est - H_true),
        "intercept": float(intercept),
    })

# --- 实验 3: 自相关函数随 H 变化 ---
H_corr = [0.3, 0.5, 0.7]
acf_results = {}

for H in H_corr:
    t, X = fractional_ou_process(T_total, dt, kappa, sigma, H, seed=42)

    # ACF
    X_mean = np.mean(X)
    X_centered = X - X_mean
    var = np.sum(X_centered ** 2) / len(X)

    acf = np.zeros(30)
    for lag in range(30):
        acf[lag] = np.sum(X_centered[:int(T_total) - lag] * X_centered[lag:int(T_total)]) / (len(X) * var)

    acf_results[H] = acf

# --- 实验 4: 均值回复速度随 kappa 变化 ---
kappa_scan = [0.5, 1.0, 1.5, 2.0, 3.0]
mean_revert_time = []

for kp in kappa_scan:
    t, X = fractional_ou_process(T_total, dt, kp, sigma, 0.5, seed=42)

    # 用 ACF 衰减到 1/e 的时间
    X_mean = np.mean(X)
    X_centered = X - X_mean
    var = np.sum(X_centered ** 2) / len(X)

    acf = np.zeros(30)
    for lag in range(30):
        acf[lag] = np.sum(X_centered[:int(T_total) - lag] * X_centered[lag:int(T_total)]) / (len(X) * var)

    # 1/e 时间点
    target = 1.0 / np.e
    t_revert = None
    for i in range(1, len(acf)):
        if acf[i] < target:
            t_revert = i
            break

    mean_revert_time.append({
        "kappa": kp,
        "t_revert": float(t_revert) if t_revert is not None else None,
        "acf_decay_rate": float(-np.log(acf[5]) / 5) if acf[5] > 0 else None,
    })

# --- 实验 5: 波动率聚类 — 不同 H 下的局部波动率 ---
H_vol = [0.3, 0.5, 0.7]
local_vol_results = {}

for H in H_vol:
    t, X = fractional_ou_process(T_total, dt, kappa, sigma, H, seed=42)

    # 滚动 20 日波动率
    window = 20
    local_vol = np.zeros(T_total)
    for i in range(window - 1, T_total):
        local_vol[i] = np.std(X[i - window + 1:i + 1])

    local_vol_results[H] = local_vol

# ============================================================
# 5. 保存结果
# ============================================================
results = {
    "hurst_estimation": {
        "H_true_scan": [h["H_true"] for h in H_est_results],
        "H_est_scan": [h["H_est"] for h in H_est_results],
        "bias_scan": [h["bias"] for h in H_est_results],
    },
    "acf_results": {
        H: acf.tolist() for H, acf in acf_results.items()
    },
    "mean_revert": mean_revert_time,
    "local_vol_stats": {},
}

for H, lv in local_vol_results.items():
    results["local_vol_stats"][str(H)] = {
        "mean": float(np.mean(lv)),
        "std": float(np.std(lv)),
        "max": float(np.max(lv)),
        "min": float(np.min(lv)),
    }

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json"), 'w') as f:
    json.dump(results, f, indent=2)

# ============================================================
# 6. 生成 5 张图
# ============================================================
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# 中文字体
for font_name in ['Heiti TC', 'PingFang HK', 'Arial Unicode', 'STHeiti', 'Hiragino Sans CJK', 'Noto Sans CJK SC']:
    if any(font_name in f.name for f in fm.fontManager.ttflist):
        plt.rcParams['font.sans-serif'] = [font_name]
        break
else:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

fig_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "public", "images", "fractional-ou-process")
os.makedirs(fig_dir, exist_ok=True)

# --- 图 1: 不同 H 的路径对比 ---
fig, ax = plt.subplots(figsize=(8, 5))
colors = ['#d6387c', '#f0833e', '#e74d1e', '#2195db', '#1db954']
for i, H in enumerate(H_vals):
    X = fgn_paths[H]
    ax.plot(range(len(X)), X, label=f'H = {H}', color=colors[i], linewidth=1.2, alpha=0.85)
ax.set_xlabel('时间 (交易日)', fontsize=11)
ax.set_ylabel('X(t)', fontsize=11)
ax.set_title('分数阶 OU 过程：不同 Hurst 指数的路径对比', fontsize=13)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, 'fig01_path_comparison.png'), dpi=150, bbox_inches='tight')
plt.close()

# --- 图 2: Hurst 估计偏差 ---
fig, ax = plt.subplots(figsize=(8, 5))
H_true_list = [h["H_true"] for h in H_est_results]
H_est_list = [h["H_est"] for h in H_est_results]
bias_list = [h["bias"] for h in H_est_results]

ax.plot(H_true_list, H_true_list, 'k--', alpha=0.4, label='理论 H = 估计 H')
ax.plot(H_true_list, H_est_list, 'o-', label='R-Hurst 估计', color='#2195db', linewidth=2, markersize=6)
ax.set_xlabel('真实 H', fontsize=11)
ax.set_ylabel('估计 H', fontsize=11)
ax.set_title('Hurst 指数估计偏差', fontsize=13)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_aspect('equal')
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, 'fig02_hurst_estimation.png'), dpi=150, bbox_inches='tight')
plt.close()

# --- 图 3: ACF 随 H 变化 ---
fig, ax = plt.subplots(figsize=(8, 5))
colors_acf = ['#d6387c', '#2195db', '#1db954']
for i, H in enumerate(H_corr):
    ax.plot(range(len(acf_results[H])), acf_results[H], 'o-', label=f'H = {H}',
            color=colors_acf[i], linewidth=2, markersize=5, alpha=0.8)
ax.axhline(y=0, color='gray', linestyle=':', alpha=0.5)
ax.set_xlabel('滞后阶数', fontsize=11)
ax.set_ylabel('自相关系数', fontsize=11)
ax.set_title('自相关函数随 H 的变化', fontsize=13)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, 'fig03_acf.png'), dpi=150, bbox_inches='tight')
plt.close()

# --- 图 4: 均值回复速度 ---
fig, ax = plt.subplots(figsize=(8, 5))
kapas = [m["kappa"] for m in mean_revert_time]
t_reverts = [m["t_revert"] for m in mean_revert_time]

ax.plot(kapas, t_reverts, 's-', color='#e74d1e', linewidth=2, markersize=7)
ax.set_xlabel('均值回复速度 kappa', fontsize=11)
ax.set_ylabel('ACF 衰减到 1/e 的时间 (交易日)', fontsize=11)
ax.set_title('均值回复速度与 kappa 的关系', fontsize=13)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, 'fig04_mean_revert.png'), dpi=150, bbox_inches='tight')
plt.close()

# --- 图 5: 局部波动率分布 ---
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
colors_lv = ['#d6387c', '#2195db', '#1db954']

for i, (H, lv) in enumerate(local_vol_results.items()):
    axes[i].hist(lv, bins=40, color=colors_lv[i], alpha=0.7, edgecolor='white', linewidth=0.5)
    axes[i].set_xlabel('局部波动率 (20 日滚动)', fontsize=10)
    axes[i].set_title(f'H = {H}\n均值={np.mean(lv):.4f}  std={np.std(lv):.4f}', fontsize=11)
    axes[i].grid(True, alpha=0.3)

plt.suptitle('不同 H 下局部波动率的分布', fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, 'fig05_local_volatility.png'), dpi=150, bbox_inches='tight')
plt.close()

# --- 生成 cover.png ---
fig, ax = plt.subplots(figsize=(8, 5))
t_cover, X_cover = fractional_ou_process(252, 1.0, 1.5, 0.3, 0.65, seed=42)
ax.plot(t_cover, X_cover, '#2195db', linewidth=1.5)
ax.set_xlabel('时间 (交易日)', fontsize=11)
ax.set_ylabel('X(t)', fontsize=11)
ax.set_title('分数阶 OU 过程 (H=0.65, H>0.5 持久性)', fontsize=13)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "public", "images", "fractional-ou-process", "cover.png"), dpi=150, bbox_inches='tight')
plt.close()

print("=== 结果汇总 ===")
print(f"Hurst 估计平均偏差: {np.mean([abs(h['bias']) for h in H_est_results]):.4f}")
print(f"均值回复: kappa=1.5 时 ACF 衰减到 1/e 需 {mean_revert_time[2]['t_revert']} 天")
print(f"局部波动率 (H=0.7): 均值={np.mean(local_vol_results[0.7]):.4f} std={np.std(local_vol_results[0.7]):.4f}")
print(f"5 张 PNG 已保存到 {fig_dir}")
