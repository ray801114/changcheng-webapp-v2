"""
長城角度 Bot — Gamma 版核心演算法（Gamma-2：加入「支台齒與 INDEX 夾角上限」）
=================================
演算法名稱：保零窮舉法

流程：
  1. Greedy 分類（每根植體取最近一日長城角度）
  2. 旋轉優化（所有支台齒 360° 旋轉，最小化 max pairwise；
     並要求每根支台齒與 INDEX 的夾角 ≤ MAX_INDEX_DEV）
  3. 若 max pairwise > 3.25°，或任何支台齒與 INDEX 夾角 > MAX_INDEX_DEV，啟動窮舉：
     - 有 0° 植體時：鎖定 raw 角度最小的那根（最接近 index）, 其餘每根 ±一格候選
     - 用 residual-range 篩選前 50 組合後精算，
       優先取「符合 INDEX 夾角上限」的解，其中 max pairwise 最小者
"""

import numpy as np
import itertools
from scipy.optimize import minimize

# ─── 常數 ────────────────────────────────────────────────────────────────────
CHANGCHENG_ANGLES   = [0, 7.5, 15, 22.5, 30, 37.5]
THRESHOLD_ENUM      = 3.25   # max pairwise 超過此值才啟動窮舉（度）
MAX_RESIDUAL        = 7.5    # |raw - θ| 上限（度）
MAX_INDEX_DEV       = 5.0    # 每根支台齒與 INDEX 的夾角上限（度）
_INDEX_MARGIN       = 0.05   # 優化時內縮，避免剛好壓在 5.00x
INDEX_PENALTY       = 20.0   # 超出上限的懲罰權重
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

def max_index_deviation(abut_axes, idx_ax) -> float:
    """所有支台齒軸與 INDEX 軸的最大夾角（度）。"""
    idx = np.asarray(idx_ax, dtype=float); idx = idx / np.linalg.norm(idx)
    mx = 0.0
    for a in abut_axes:
        dot = float(np.clip(abs(np.dot(a, idx)), 0, 1))
        mx = max(mx, np.degrees(np.arccos(dot)))
    return mx

def _score(abut_axes, idx_ax) -> float:
    pw  = pairwise_max_angle(abut_axes)
    dev = max_index_deviation(abut_axes, idx_ax)
    over = max(0.0, dev - (MAX_INDEX_DEV - _INDEX_MARGIN))
    return pw + INDEX_PENALTY * over

def optimize_rotations(impl_axes, idx_ax, theta_degs, n_trials=OPTIM_TRIALS_GREEDY):
    n = len(impl_axes)
    def obj(phis):
        return _score([compute_abutment_axis(impl_axes[k], idx_ax, theta_degs[k], phis[k])
                       for k in range(n)], idx_ax)
    best_val = float('inf'); best_phis = np.zeros(n)
    for t in range(n_trials):
        init = np.zeros(n) if t == 0 else np.random.uniform(0, 360, n)
        res  = minimize(obj, init, method='Nelder-Mead',
                        options={'xatol': 0.2, 'fatol': 0.02, 'maxiter': 50000})
        if res.fun < best_val: best_val = res.fun; best_phis = res.x
    best_axes = [compute_abutment_axis(impl_axes[k], idx_ax, theta_degs[k], best_phis[k])
                 for k in range(n)]
    return best_val, best_phis, best_axes

def _pack(angles, phis, axes, idx_ax, method):
    pw  = float(pairwise_max_angle(axes))
    dev = float(max_index_deviation(axes, idx_ax))
    return {'angles': list(angles), 'max_pairwise': pw, 'method': method,
            'phis': phis, 'abut_axes': axes,
            'max_index_dev': dev, 'index_ok': bool(dev <= MAX_INDEX_DEV + 1e-6)}

def _better(a, b):
    """a 是否優於 b：先看是否符合 INDEX 上限；符合者比 pairwise，不符合者比偏離量。"""
    ka = (0, a['max_pairwise']) if a['index_ok'] else (1, a['max_index_dev'])
    kb = (0, b['max_pairwise']) if b['index_ok'] else (1, b['max_index_dev'])
    return ka < kb

# ─── 保零窮舉法主入口 ─────────────────────────────────────────────────────────

def select_abutment_angles(impl_axes, idx_ax, raw_angles):
    """
    保零窮舉法：自動選出最佳支台齒角度組合。

    Returns dict:
      angles        : list[float] — 每根植體選用的一日長城角度
      max_pairwise  : float       — 最終 max pairwise（度）
      method        : str         — 'greedy' 或 'enumeration'
      phis          : np.ndarray  — 最佳旋轉角（供 STL 輸出）
      abut_axes     : list[array] — 每根支台齒最終軸向
      max_index_dev : float       — 支台齒與 INDEX 的最大夾角（度）
      index_ok      : bool        — 是否所有支台齒與 INDEX 夾角 ≤ MAX_INDEX_DEV
    """
    np.random.seed(42)
    n = len(impl_axes)

    # Step 1：Greedy + 旋轉優化
    greedy  = [classify_greedy(r) for r in raw_angles]
    _, phis, abut_axes = optimize_rotations(impl_axes, idx_ax, greedy,
                                            n_trials=OPTIM_TRIALS_GREEDY)
    best = _pack(greedy, phis, abut_axes, idx_ax, 'greedy')
    if best['max_pairwise'] <= THRESHOLD_ENUM and best['index_ok']:
        return best

    # Step 2：保零窮舉法
    zero_indices = [k for k in range(n) if greedy[k] == 0]
    locked = set()
    if zero_indices:
        most_zero = min(zero_indices, key=lambda k: raw_angles[k])
        locked.add(most_zero)

    candidates_per = []
    for k in range(n):
        g  = greedy[k]
        gi = CHANGCHENG_ANGLES.index(g)
        if k in locked:
            candidates_per.append([0.0])
        else:
            cands = []
            for di in (-1, 0, 1):
                ni = gi + di
                if 0 <= ni < len(CHANGCHENG_ANGLES):
                    theta = CHANGCHENG_ANGLES[ni]
                    if abs(raw_angles[k] - theta) <= MAX_RESIDUAL:
                        cands.append(theta)
            candidates_per.append(sorted(set(cands)) if cands else [g])

    all_combos = list(itertools.product(*candidates_per))
    def residual_range(combo):
        res = [raw_angles[k] - combo[k] for k in range(n)]
        return max(res) - min(res)
    # 事前篩選：支台齒與 INDEX 的最小夾角為 |raw - θ|（φ 轉到最佳時），
    # 任何一根 |raw - θ| > MAX_INDEX_DEV 的組合不可能符合上限，先剔除。
    feasible = [c for c in all_combos
                if all(abs(raw_angles[k] - c[k]) <= MAX_INDEX_DEV for k in range(n))]
    pool = feasible if feasible else all_combos   # 全部不可能時退回原池（結果會標示超過上限）
    sorted_combos = sorted(pool, key=residual_range)[:TOP_K_COMBOS]

    for combo in sorted_combos:
        combo = list(combo)
        _, p, axes = optimize_rotations(impl_axes, idx_ax, combo,
                                        n_trials=OPTIM_TRIALS_ENUM)
        cand = _pack(combo, p, axes, idx_ax, 'enumeration')
        if _better(cand, best):
            best = cand

    return best
