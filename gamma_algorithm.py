"""
長城角度 Bot — Gamma 版核心演算法
=================================
演算法名稱：保零窮舉法

流程：
  1. Greedy 分類（每根植體取最近一日長城角度）
  2. 旋轉優化（所有支台齒 360° 旋轉，最小化 max pairwise）
  3. 若 max pairwise > 3.25°，啟動窮舉：
     - 有 0° 植體時：鎖定 raw 角度最小的那根（最接近 index）, 其餘每根 ±一格候選
     - 用 residual-range 篩選前 50 組合後精算，取最優解
"""

import numpy as np
import itertools
from scipy.optimize import minimize

# ─── 常數 ────────────────────────────────────────────────────────────────────
CHANGCHENG_ANGLES   = [0, 7.5, 15, 22.5, 30, 37.5]
THRESHOLD_ENUM      = 3.25   # max pairwise 超過此值才啟動窮舉（度）
MAX_RESIDUAL        = 7.5    # |raw - θ| 上限（度）
OPTIM_TRIALS_GREEDY = 30     # greedy 旋轉優化的隨機起始數
OPTIM_TRIALS_ENUM   = 10     # 窮舉每個候選組合的起始數
TOP_K_COMBOS        = 50     # residual-range 篩選後精算的組合數

# ─── 基礎函數 ─────────────────────────────────────────────────────────────────

def classify_greedy(raw_deg: float) -> float:
    return min(CHANGCHENG_ANGLES, key=lambda a: abs(a - raw_deg))

def compute_abutment_axis(impl_ax, idx_ax, theta_deg: float, phi_deg: float) -> np.ndarray:
    impl_ax = np.asarray(impl_ax, dtype=float); impl_ax /= np.linalg.norm(impl_ax)
    idx_ax  = np.asarray(idx_ax,  dtype=float); idx_ax  /= np.linalg.norm(idx_ax)
    perp = idx_ax - np.dot(idx_ax, impl_ax) * impl_ax
    pn   = np.linalg.norm(perp)
    if pn < 1e-6:
        perp = np.array([1,0,0]) if abs(impl_ax[0]) < 0.9 else np.array([0,1,0])
        perp = perp - np.dot(perp, impl_ax) * impl_ax
        perp /= np.linalg.norm(perp)
    else:
        perp /= pn
    rad      = np.radians(theta_deg)
    baseline = np.cos(rad) * impl_ax + np.sin(rad) * perp
    phi = np.radians(phi_deg); ax = impl_ax
    abut = (baseline * np.cos(phi)
            + np.cross(ax, baseline) * np.sin(phi)
            + ax * np.dot(ax, baseline) * (1 - np.cos(phi)))
    return abut / np.linalg.norm(abut)

def pairwise_max_angle(abut_axes) -> float:
    n = len(abut_axes); mx = 0.0
    for i in range(n):
        for j in range(i+1, n):
            dot = float(np.clip(abs(np.dot(abut_axes[i], abut_axes[j])), 0, 1))
            mx  = max(mx, np.degrees(np.arccos(dot)))
    return mx

def optimize_rotations(impl_axes, idx_ax, theta_degs, n_trials=OPTIM_TRIALS_GREEDY):
    n = len(impl_axes)
    def obj(phis):
        return pairwise_max_angle([compute_abutment_axis(impl_axes[k], idx_ax, theta_degs[k], phis[k])
                                   for k in range(n)])
    best_val = float('inf'); best_phis = np.zeros(n)
    for t in range(n_trials):
        init = np.zeros(n) if t == 0 else np.random.uniform(0, 360, n)
        res  = minimize(obj, init, method='Nelder-Mead',
                        options={'xatol': 0.2, 'fatol': 0.02, 'maxiter': 50000})
        if res.fun < best_val: best_val = res.fun; best_phis = res.x
    best_axes = [compute_abutment_axis(impl_axes[k], idx_ax, theta_degs[k], best_phis[k])
                 for k in range(n)]
    return best_val, best_phis, best_axes

# ─── 保零窮舉法主入口 ─────────────────────────────────────────────────────────

def select_abutment_angles(impl_axes, idx_ax, raw_angles):
    """
    保零窮舉法：自動選出最佳支台齒角度組合。

    Returns dict:
      angles       : list[float] — 每根植體選用的一日長城角度
      max_pairwise : float       — 最終 max pairwise（度）
      method       : str         — 'greedy' 或 'enumeration'
      phis         : np.ndarray  — 最佳旋轉角（供 STL 輸出）
      abut_axes    : list[array] — 每根支台齒最終軸向
    """
    np.random.seed(42)
    n = len(impl_axes)

    # Step 1：Greedy + 旋轉優化
    greedy  = [classify_greedy(r) for r in raw_angles]
    max_ang, phis, abut_axes = optimize_rotations(impl_axes, idx_ax, greedy,
                                                   n_trials=OPTIM_TRIALS_GREEDY)
    if max_ang <= THRESHOLD_ENUM:
        return {'angles': greedy, 'max_pairwise': max_ang,
                'method': 'greedy', 'phis': phis, 'abut_axes': abut_axes}

    # Step 2：保零窮舉法
    # 找出 greedy=0° 的植體
    zero_indices = [k for k in range(n) if greedy[k] == 0]

    # 鎖定最接近 index 的 0° 植體（raw 角度最小）
    locked = set()
    if zero_indices:
        most_zero = min(zero_indices, key=lambda k: raw_angles[k])
        locked.add(most_zero)

    # 建立每根植體的候選角度
    candidates_per = []
    for k in range(n):
        g  = greedy[k]
        gi = CHANGCHENG_ANGLES.index(g)
        if k in locked:
            candidates_per.append([0.0])          # 鎖定，只有 0°
        else:
            cands = []
            for di in (-1, 0, 1):
                ni = gi + di
                if 0 <= ni < len(CHANGCHENG_ANGLES):
                    theta = CHANGCHENG_ANGLES[ni]
                    if abs(raw_angles[k] - theta) <= MAX_RESIDUAL:
                        cands.append(theta)
            candidates_per.append(sorted(set(cands)) if cands else [g])

    # Residual-range 快速排序，取前 TOP_K_COMBOS 精算
    all_combos = list(itertools.product(*candidates_per))
    def residual_range(combo):
        res = [raw_angles[k] - combo[k] for k in range(n)]
        return max(res) - min(res)
    sorted_combos = sorted(all_combos, key=residual_range)[:TOP_K_COMBOS]

    best = {'angles': greedy, 'max_pairwise': max_ang,
            'method': 'greedy', 'phis': phis, 'abut_axes': abut_axes}
    for combo in sorted_combos:
        combo = list(combo)
        val, p, axes = optimize_rotations(impl_axes, idx_ax, combo,
                                           n_trials=OPTIM_TRIALS_ENUM)
        if val < best['max_pairwise']:
            best = {'angles': combo, 'max_pairwise': val,
                    'method': 'enumeration', 'phis': p, 'abut_axes': axes}

    return best
