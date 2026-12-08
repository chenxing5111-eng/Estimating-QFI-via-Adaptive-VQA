# -*- coding: utf-8 -*-
"""
固定 HEA 第一阶段 VQSL 的初始化梯度方差实验
===========================================================
对应审稿人1第(2)条：分析固定硬件高效线路的梯度方差随深度 L 的变化。

实验设置：
  - A=4 比特、R=4 比特，初态 |0>^8
  - HEA 第 l 层：在每个比特依次施加 Rot(phi, theta, omega)，
    再施加环形 CNOT：0->1, 1->2, ..., 7->0（与用户原 PennyLane 代码一致）
  - 纯化损失：C_HS = Tr[(Tr_R |psi(theta)><psi(theta)| - rho_target)^2]
  - L=(4,6,8,10,12,14)
  - P=(0.75,0.80,0.85,0.90,0.95)
  - 每组 1000 次 *参数随机初始化*，只计算初始梯度，不进行梯度下降
  - 参数 theta ~ N(0, 0.05^2)，固定种子复现
  - 目标态与原稿「精确 QFI 为 2.x」的历史基准一致

梯度计算：采用精确态矢量 + 伴随反向传播（adjoint differentiation），
不使用有限差分来生成正式结果；有限差分只用于程序启动时的正确性自检。
Numba 对状态矢量计算进行 JIT 加速，更适合 30,000 次梯度采样。
数学上与 PennyLane qml.grad(c_hs) 相同；如已安装 PennyLane，可
开启 VERIFY_PENNYLANE=True，对照原始 QNode 自动微分。

依赖：pip install numpy numba matplotlib
可选对照：pip install pennylane

输出：
  fixed_HEA_HS_gradient_results/
    gradient_variance_summary.csv   每个(P,L)一行，30行
    gradient_variance_vs_depth.pdf/.png   SCI 用五纯度曲线
    normalized_gradient_rms_vs_depth.pdf/.png   辅助指标曲线
    run_info.json                   配置及重现说明
    P_0.75/L_04/
       gradients.npz                (R,24L) 原始梯度（压缩）
       per_parameter_variance.csv   每个参数的梯度方差
       per_initialization.csv       每次初始化的 RMS、范数、HS 损失
    ...

可续跑：已经生成且参数配置匹配的完整分组文件会自动跳过；
如需重新计算，请将 OVERWRITE_EXISTING 改为 True。
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from numba import njit

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ============================================================
# 0. 全部可修改参数
# ============================================================
N_A = 4
N_R = 4
N = N_A + N_R
DIM_A = 1 << N_A
DIM_R = 1 << N_R
DIM = 1 << N

DEPTHS = (4, 6, 8, 10, 12, 14,16)
PURITIES = (0.75, 0.80, 0.85, 0.90, 0.95)
NUM_INITIALIZATIONS = 1000
INIT_STD = 0.05
SEED_TARGET = 42
SEED_INIT_BASE = 20261127

# True: 重新计算所有组合；False: 读取已算完且配置一致的组
OVERWRITE_EXISTING = False
# 保存完整的梯度矩阵，以便复查和后续统计；总计几十 MB
SAVE_RAW_GRADIENTS = True
PRINT_EVERY = 100

# 程序启动时运行梯度数值差分正确性校验（推荐保持 True）
VERIFY_FINITE_DIFFERENCE = True
# 可选：用原 PennyLane 线路验证一组参数的整个梯度，需安装 pennylane
VERIFY_PENNYLANE = False

OUTPUT_DIR = Path(__file__).resolve().parent / 'fixed_HEA_HS_gradient_results'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# 1. 创建与历史 2.x QFI 基准一致的目标态
# ============================================================
def historical_random_pure_state():
    """沿用原实验的 RandomState(42)，以及生成随机态之前的一次 randint 消耗。

    这种特定历史随机流复现此前五种纯度的精确 QFI，而非每个纯度另起新纯态。
    """
    rng = np.random.RandomState(SEED_TARGET)
    rng.randint(0, 10_000_000)
    v = rng.randn(DIM_A) + 1j * rng.randn(DIM_A)
    return np.asarray(v / np.linalg.norm(v), dtype=np.complex128)


PURE_VECTOR = historical_random_pure_state()
PURE_PROJECTOR = np.outer(PURE_VECTOR, PURE_VECTOR.conj())


def target_density_matrix(purity: float) -> np.ndarray:
    if not 1.0 / DIM_A <= purity <= 1.0:
        raise ValueError(f'目标态纯度须在 [{1.0/DIM_A}, 1] 之间。')
    p_mix = math.sqrt((DIM_A * purity - 1.0) / (DIM_A - 1.0))
    rho = p_mix * PURE_PROJECTOR + (1.0 - p_mix) * np.eye(DIM_A) / DIM_A
    actual_purity = float(np.real(np.trace(rho @ rho)))
    if abs(actual_purity - purity) > 1e-12:
        raise RuntimeError('目标态纯度计算不正确。')
    return np.ascontiguousarray(rho.astype(np.complex128))


def make_generator() -> np.ndarray:
    z = np.diag([1.0, -1.0])
    H = np.zeros((DIM_A, DIM_A), dtype=complex)
    for k in range(N_A):
        op = np.array([[1.0]], dtype=complex)
        for i in range(N_A):
            op = np.kron(op, z if i == k else np.eye(2))
        H += 0.5 * op
    return H


def exact_qfi_spectral(rho: np.ndarray, H: np.ndarray) -> float:
    values, vectors = np.linalg.eigh(rho)
    h_mat = vectors.conj().T @ H @ vectors
    denom = values[:, None] + values[None, :]
    w = np.divide((values[:, None] - values[None, :]) ** 2, denom,
                  out=np.zeros_like(denom), where=denom > 1e-12)
    return float(np.real(np.sum(2.0 * w * np.abs(h_mat) ** 2)))


# 只用于核对是否与原来「2点几 QFI」历史目标态一致，不参与梯度计算
REFERENCE_QFI = {
    0.75: 2.2475714141891405,
    0.80: 2.339403790,
    0.85: 2.428274501,
    0.90: 2.514453755,
    0.95: 2.598172930,
}

# ============================================================
# 2. 编译与 PennyLane 相同的 HEA：Rot(phi,theta,omega) + ring-CNOT
# ============================================================
# type: 0=RZ, 1=RY, 2=CNOT

def circuit_spec(depth: int):
    types = []
    targets = []
    controls = []
    param_ids = []
    for layer in range(depth):
        for wire in range(N):
            for q, gate_type in enumerate((0, 1, 0)):
                types.append(gate_type)
                targets.append(wire)
                controls.append(-1)
                param_ids.append(layer * (N * 3) + wire * 3 + q)
        for control in range(N):
            types.append(2)
            targets.append((control + 1) % N)
            controls.append(control)
            param_ids.append(-1)
    return (
        np.asarray(types, dtype=np.int32),
        np.asarray(targets, dtype=np.int32),
        np.asarray(controls, dtype=np.int32),
        np.asarray(param_ids, dtype=np.int32),
    )


def cnot_index_table():
    """perm[c,i] 使得 CNOT(c -> (c+1) mod 8) |i> = |perm[c,i]>。"""
    perms = np.empty((N, DIM), dtype=np.int32)
    for control in range(N):
        target = (control + 1) % N
        control_bit = 1 << (N - 1 - control)
        target_bit = 1 << (N - 1 - target)
        for basis in range(DIM):
            perms[control, basis] = (basis ^ target_bit) if (basis & control_bit) else basis
    return perms


CNOT_PERMS = cnot_index_table()

# ============================================================
# 3. Numba 加速：精确态矢量前向传播 + 精确伴随反向求导
# ============================================================
@njit(cache=False)
def loss_and_gradient(theta, rho_target, gate_types, wires, controls,
                      param_ids, cnot_perms):
    """输入一维 theta，返回 (full_HS_squared, dC_HS/dtheta)。

    理论：rho_A=Tr_R |psi><psi|，dC/dpsi* = 2[(rho_A-rho_t) ⊗ I_R]|psi>。
    反向逐门传播此伴随向量，得到所有角度参数的精确实梯度。
    """
    nops = len(gate_types)
    states = np.empty((nops, DIM), dtype=np.complex128)
    psi = np.zeros(DIM, dtype=np.complex128)
    psi[0] = 1.0 + 0.0j

    # forward pass: 逐个存下施门之后的态矢量
    for k in range(nops):
        gate_type = gate_types[k]
        wire = wires[k]
        new_state = np.empty(DIM, dtype=np.complex128)

        if gate_type == 2:
            perm = cnot_perms[controls[k]]
            for i in range(DIM):
                new_state[i] = psi[perm[i]]  # CNOT 是自反置换
        else:
            angle = theta[param_ids[k]]
            c = np.cos(0.5 * angle)
            s = np.sin(0.5 * angle)
            bit = 1 << (N - 1 - wire)
            if gate_type == 0:  # RZ(angle)
                phase0 = c - 1.0j * s
                phase1 = c + 1.0j * s
                for i in range(DIM):
                    new_state[i] = (phase0 if (i & bit) == 0 else phase1) * psi[i]
            else:               # RY(angle)
                for i in range(DIM):
                    if (i & bit) == 0:
                        j = i ^ bit
                        new_state[i] = c * psi[i] - s * psi[j]
                        new_state[j] = s * psi[i] + c * psi[j]
        states[k, :] = new_state
        psi = new_state

    # reshape |psi> to 16x16 matrix A, with wires [0,1,2,3] = system A
    A = psi.reshape((DIM_A, DIM_R))
    rho_A = A @ A.conj().T
    drho = rho_A - rho_target
    loss = float(np.real(np.trace(drho @ drho)))

    # lambda_end = 2 ((rho_A - rho_target) ⊗ I_R) |psi>
    lam = (2.0 * (drho @ A)).reshape(DIM)
    grads = np.zeros(len(theta), dtype=np.float64)

    # reverse pass: dC/dparam = 2 Re <lambda_after | dU/dparam |psi_before>
    for k in range(nops - 1, -1, -1):
        gate_type = gate_types[k]
        wire = wires[k]
        old_lam = np.empty(DIM, dtype=np.complex128)

        if gate_type == 2:
            perm = cnot_perms[controls[k]]
            for i in range(DIM):
                old_lam[i] = lam[perm[i]]
        else:
            angle = theta[param_ids[k]]
            c = np.cos(0.5 * angle)
            s = np.sin(0.5 * angle)
            bit = 1 << (N - 1 - wire)
            g = 0.0
            if gate_type == 0:  # RZ; derivative = (-i/2) Z |psi_after>
                phase0_inv = c + 1.0j * s
                phase1_inv = c - 1.0j * s
                for i in range(DIM):
                    after = states[k, i]
                    deriv = (-0.5j if (i & bit) == 0 else 0.5j) * after
                    g += 2.0 * np.real(np.conj(lam[i]) * deriv)
                    old_lam[i] = (phase0_inv if (i & bit) == 0 else phase1_inv) * lam[i]
            else:               # RY; derivative = (-i/2) Y |psi_after>
                for i in range(DIM):
                    if (i & bit) == 0:
                        j = i ^ bit
                        after_i = states[k, i]
                        after_j = states[k, j]
                        deriv_i = -0.5 * after_j
                        deriv_j = 0.5 * after_i
                        g += 2.0 * np.real(np.conj(lam[i]) * deriv_i
                                            + np.conj(lam[j]) * deriv_j)
                        old_lam[i] = c * lam[i] + s * lam[j]
                        old_lam[j] = -s * lam[i] + c * lam[j]
            grads[param_ids[k]] = g
        lam = old_lam

    return loss, grads

# ============================================================
# 4. 梯度校验（绝对必要：确保没有把门顺序、RZ/RY导数写错）
# ============================================================
def validate_finite_differences():
    depth = 2
    types, wires, controls, pids = circuit_spec(depth)
    rho = target_density_matrix(0.85)
    rng = np.random.default_rng(125)
    theta = rng.normal(0.0, 0.18, size=24 * depth)
    value, grad = loss_and_gradient(theta, rho, types, wires, controls,
                                    pids, CNOT_PERMS)
    h = 1e-6
    worst = 0.0
    for j in rng.choice(theta.size, size=12, replace=False):
        plus = theta.copy()
        minus = theta.copy()
        plus[j] += h
        minus[j] -= h
        f_plus = loss_and_gradient(plus, rho, types, wires, controls,
                                   pids, CNOT_PERMS)[0]
        f_minus = loss_and_gradient(minus, rho, types, wires, controls,
                                    pids, CNOT_PERMS)[0]
        numerical = (f_plus - f_minus) / (2.0 * h)
        worst = max(worst, abs(numerical - grad[j]))
    print(f'[自检] HS={value:.12g}, 12个分量最大有限差分偏差={worst:.3e}')
    if not np.isfinite(worst) or worst > 1e-6:
        raise RuntimeError('伴随梯度与数值差分不一致，请勿用于正式实验。')


def validate_against_pennylane():
    try:
        import pennylane as qml
        from pennylane import numpy as pnp
    except ImportError as exc:
        raise RuntimeError('开启 VERIFY_PENNYLANE=True 时需要 pip install pennylane') from exc
    depth = 2
    rho = target_density_matrix(0.85)
    device = qml.device('default.qubit', wires=N)

    @qml.qnode(device, interface='autograd', diff_method='backprop')
    def reduced_density_matrix(theta):
        for layer in range(depth):
            for w in range(N):
                qml.Rot(theta[layer, w, 0], theta[layer, w, 1],
                        theta[layer, w, 2], wires=w)
            for w in range(N):
                qml.CNOT(wires=[w, (w + 1) % N])
        return qml.density_matrix(wires=range(N_A))

    rho_const = pnp.array(rho, requires_grad=False)

    def c_hs_pl(params):
        chi = reduced_density_matrix(params)
        return pnp.real(pnp.trace((chi - rho_const) @ (chi - rho_const)))

    theta = np.random.default_rng(167).normal(0, 0.05, size=(depth, N, 3))
    val_pl = float(c_hs_pl(pnp.array(theta, requires_grad=True)))
    grad_pl = np.asarray(qml.grad(c_hs_pl)(pnp.array(theta, requires_grad=True)))
    types, wires, controls, pids = circuit_spec(depth)
    val_fast, grad_fast = loss_and_gradient(theta.reshape(-1), rho, types,
                                            wires, controls, pids, CNOT_PERMS)
    v_err = abs(val_pl - val_fast)
    g_err = np.max(np.abs(grad_pl.reshape(-1) - grad_fast))
    print(f'[PennyLane对照] HS偏差={v_err:.3e}, 最大梯度偏差={g_err:.3e}')
    if v_err > 1e-8 or g_err > 1e-7:
        raise RuntimeError('PennyLane 与快速伴随算法不一致，检查 Rot 定义及门序。')

# ============================================================
# 5. 输出工具
# ============================================================
def write_csv(path: Path, rows, fields):
    with path.open('w', newline='', encoding='utf-8-sig') as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summary_from_raw(gradients: np.ndarray, losses: np.ndarray, purity: float,
                     depth: int, rho_hash: str, elapsed_seconds: float):
    R, m = gradients.shape
    if R < 2:
        raise ValueError('梯度方差至少需要2次初始化。')
    if not np.isfinite(gradients).all() or not np.isfinite(losses).all():
        raise RuntimeError(f'P={purity}, L={depth}: 结果中存在 NaN 或 Inf。')
    per_parameter_var = np.var(gradients, axis=0, ddof=1)
    per_parameter_mean = np.mean(gradients, axis=0)
    per_sample_squared_norm = np.sum(gradients ** 2, axis=1)
    per_sample_rms = np.sqrt(per_sample_squared_norm / m)
    mean_var = float(per_parameter_var.mean())
    rms_grad = float(np.sqrt(np.mean(per_sample_squared_norm) / m))
    summary = {
        'purity': purity,
        'depth_L': depth,
        'num_qubits_total': N,
        'num_parameters': m,
        'num_initializations': R,
        'init_std': INIT_STD,
        'target_rho_sha256': rho_hash,
        'mean_parameter_gradient_variance': mean_var,
        'median_parameter_gradient_variance': float(np.median(per_parameter_var)),
        'max_parameter_gradient_variance': float(np.max(per_parameter_var)),
        'mean_parameter_gradient': float(np.mean(per_parameter_mean)),
        'gradient_rms': rms_grad,
        'mean_per_run_gradient_rms': float(np.mean(per_sample_rms)),
        'std_per_run_gradient_rms': float(np.std(per_sample_rms, ddof=1)),
        'mean_hs_initial': float(np.mean(losses)),
        'std_hs_initial': float(np.std(losses, ddof=1)),
        'elapsed_seconds': float(elapsed_seconds),
    }
    return summary, per_parameter_var, per_parameter_mean, per_sample_rms


def plot_summary(summary_rows):
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for purity in PURITIES:
        rows = sorted([r for r in summary_rows if abs(r['purity'] - purity) < 1e-9],
                      key=lambda r: r['depth_L'])
        if rows:
            ax.plot([r['depth_L'] for r in rows],
                    [max(r['mean_parameter_gradient_variance'], 1e-300) for r in rows],
                    marker='o', linewidth=1.75, markersize=5, label=f'P = {purity:.2f}')
    ax.set_xlabel(r'HEA depth $L$', fontsize=14)
    ax.set_ylabel(r'Mean gradient variance', fontsize=14)
    ax.set_yscale('log')
    ax.set_xticks(DEPTHS)
    ax.tick_params(labelsize=12)
    ax.grid(alpha=0.22, which='both', linestyle='--')
    ax.legend(fontsize=10, frameon=False)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / 'gradient_variance_vs_depth.pdf', bbox_inches='tight')
    fig.savefig(OUTPUT_DIR / 'gradient_variance_vs_depth.png', dpi=300, bbox_inches='tight')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for purity in PURITIES:
        rows = sorted([r for r in summary_rows if abs(r['purity'] - purity) < 1e-9],
                      key=lambda r: r['depth_L'])
        if rows:
            ax.plot([r['depth_L'] for r in rows], [max(r['gradient_rms'], 1e-300) for r in rows],
                    marker='s', linewidth=1.75, markersize=5, label=f'P = {purity:.2f}')
    ax.set_xlabel(r'HEA depth $L$', fontsize=14)
    ax.set_ylabel(r'RMS gradient per parameter', fontsize=14)
    ax.set_yscale('log')
    ax.set_xticks(DEPTHS)
    ax.tick_params(labelsize=12)
    ax.grid(alpha=0.22, which='both', linestyle='--')
    ax.legend(fontsize=10, frameon=False)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / 'normalized_gradient_rms_vs_depth.pdf', bbox_inches='tight')
    fig.savefig(OUTPUT_DIR / 'normalized_gradient_rms_vs_depth.png', dpi=300, bbox_inches='tight')
    plt.close(fig)


# ============================================================
# 6. 运行 5*6*1000 组随机初始化梯度
# ============================================================
def main():
    print('=' * 78)
    print('固定HEA 第一阶段 HS 梯度方差实验（只计算随机初始梯度，不训练）')
    print(f'DEPTHS={DEPTHS}  PURITIES={PURITIES}  R={NUM_INITIALIZATIONS}')
    print(f'参数分布：N(0, {INIT_STD}^2)；目标态 seed={SEED_TARGET}')
    print(f'输出目录：{OUTPUT_DIR}')
    print('=' * 78)

    H = make_generator()
    target_states = {}
    target_hashes = {}
    for purity in PURITIES:
        rho = target_density_matrix(purity)
        qfi = exact_qfi_spectral(rho, H)
        expected = REFERENCE_QFI.get(purity)
        if expected is not None and not np.isclose(qfi, expected, atol=1e-6, rtol=0):
            raise RuntimeError(f'历史目标态不匹配：P={purity}, 实际QFI={qfi}, 预期={expected}')
        rho_hash = hashlib.sha256(rho.tobytes()).hexdigest()
        target_states[purity] = rho
        target_hashes[purity] = rho_hash
        print(f'[参考核对] P={purity:.2f}, Tr(rho^2)={np.real(np.trace(rho@rho)):.9f}, '
              f'QFI_exact={qfi:.9f}, rho SHA256={rho_hash[:16]}...')
        np.savez_compressed(OUTPUT_DIR / f'target_state_P{purity:.2f}.npz',
                            rho=rho, psi=PURE_VECTOR, purity=purity,
                            qfi_exact=qfi, rho_sha256=rho_hash)

    config = {
        'description': 'Fixed HEA stage-1 HS initial-gradient variance experiment',
        'A_qubits': N_A, 'R_qubits': N_R,
        'depths': DEPTHS, 'purities': PURITIES,
        'n_initializations': NUM_INITIALIZATIONS,
        'init_distribution': f'normal(0, {INIT_STD})',
        'target_state_seed': SEED_TARGET,
        'target_state_rng_alignment': 'legacy RandomState(42) with one randint before randn',
        'init_seed_base': SEED_INIT_BASE,
        'ansatz': '8-qubit Rot(phi,theta,omega) on each wire + ring CNOT for each layer',
        'loss': 'Tr[(Tr_R |psi><psi| - rho_target)^2]',
        'gradient': 'exact adjoint statevector, Numba accelerated',
        'variance': 'ddof=1 across independent initializations; averaged over 24L parameters',
    }
    (OUTPUT_DIR / 'run_info.json').write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')

    print('\n>>> 正在编译梯度计算程序并自检...')
    if VERIFY_FINITE_DIFFERENCE:
        validate_finite_differences()
    else:
        ty, wi, co, pi = circuit_spec(2)
        loss_and_gradient(np.zeros(48), target_states[PURITIES[0]],
                          ty, wi, co, pi, CNOT_PERMS)
    if VERIFY_PENNYLANE:
        validate_against_pennylane()

    total_groups = len(PURITIES) * len(DEPTHS)
    all_rows = []
    global_t0 = time.perf_counter()
    group_no = 0

    for purity in PURITIES:
        rho = target_states[purity]
        rho_hash = target_hashes[purity]
        for depth in DEPTHS:
            group_no += 1
            out = OUTPUT_DIR / f'P_{purity:.2f}' / f'L_{depth:02d}'
            out.mkdir(parents=True, exist_ok=True)
            archive = out / 'group_result.npz'
            print(f'\n[{group_no:02d}/{total_groups}] P={purity:.2f}, L={depth}, '
                  f'参数数={24*depth}, R={NUM_INITIALIZATIONS}')

            if archive.exists() and not OVERWRITE_EXISTING:
                with np.load(archive, allow_pickle=False) as stored:
                    same = (
                        int(stored['depth_L']) == depth and
                        abs(float(stored['purity']) - purity) < 1e-12 and
                        int(stored['R']) == NUM_INITIALIZATIONS and
                        abs(float(stored['init_std']) - INIT_STD) < 1e-15 and
                        str(stored['rho_hash']) == rho_hash and
                        int(stored['seed_base']) == SEED_INIT_BASE
                    )
                    if same:
                        summary = json.loads(str(stored['summary_json']))
                        print('  已有完整匹配结果，自动跳过。')
                        all_rows.append(summary)
                        write_csv(OUTPUT_DIR / 'gradient_variance_summary.csv',
                                  all_rows, list(all_rows[0].keys()))
                        continue
                    else:
                        raise RuntimeError(f'{archive} 的参数与本次设置不一致；'
                                           '请修改输出目录或设置 OVERWRITE_EXISTING=True。')

            types, wires, controls, param_ids = circuit_spec(depth)
            # 同一(P,L)的全部1000次参数来自一个独立且固定的随机数流
            group_seed = SEED_INIT_BASE + int(round(purity * 100)) * 1000 + depth
            rng = np.random.default_rng(group_seed)
            n_params = 24 * depth
            grad_matrix = np.empty((NUM_INITIALIZATIONS, n_params), dtype=np.float64)
            hs_losses = np.empty(NUM_INITIALIZATIONS, dtype=np.float64)

            t0 = time.perf_counter()
            for r in range(NUM_INITIALIZATIONS):
                theta = rng.normal(0.0, INIT_STD, size=n_params)
                loss, grad = loss_and_gradient(theta, rho, types, wires,
                                               controls, param_ids, CNOT_PERMS)
                grad_matrix[r] = grad
                hs_losses[r] = loss
                if (r + 1) % PRINT_EVERY == 0 or r + 1 == NUM_INITIALIZATIONS:
                    print(f'  初始化 {r+1:4d}/{NUM_INITIALIZATIONS}, '
                          f'当前 HS={loss:.6e}, 已用时 {time.perf_counter()-t0:.1f}s',
                          flush=True)

            elapsed = time.perf_counter() - t0
            summary, var_g, mean_g, sample_rms = summary_from_raw(
                grad_matrix, hs_losses, purity, depth, rho_hash, elapsed)

            parameter_rows = []
            for j in range(n_params):
                parameter_rows.append({
                    'parameter_index': j,
                    'layer': j // 24 + 1,
                    'wire': (j % 24) // 3,
                    'Rot_component': ('phi', 'theta', 'omega')[j % 3],
                    'gradient_mean': float(mean_g[j]),
                    'gradient_sample_variance': float(var_g[j]),
                })
            write_csv(out / 'per_parameter_variance.csv', parameter_rows,
                      list(parameter_rows[0].keys()))

            sample_rows = []
            for r in range(NUM_INITIALIZATIONS):
                sample_rows.append({
                    'initialization_index': r + 1,
                    'C_HS': float(hs_losses[r]),
                    'gradient_l2_norm': float(np.linalg.norm(grad_matrix[r])),
                    'gradient_rms': float(sample_rms[r]),
                })
            write_csv(out / 'per_initialization.csv', sample_rows,
                      list(sample_rows[0].keys()))

            if SAVE_RAW_GRADIENTS:
                np.savez_compressed(out / 'gradients.npz',
                                    gradients=grad_matrix, hs_losses=hs_losses,
                                    sample_rms=sample_rms, purity=purity,
                                    depth_L=depth, group_seed=group_seed)

            np.savez_compressed(
                archive,
                depth_L=depth, purity=purity, R=NUM_INITIALIZATIONS,
                init_std=INIT_STD, rho_hash=rho_hash, seed_base=SEED_INIT_BASE,
                summary_json=json.dumps(summary, ensure_ascii=False),
            )
            all_rows.append(summary)
            write_csv(OUTPUT_DIR / 'gradient_variance_summary.csv',
                      all_rows, list(all_rows[0].keys()))
            print(f'  => 平均梯度方差={summary["mean_parameter_gradient_variance"]:.8e}, '
                  f'每参数梯度RMS={summary["gradient_rms"]:.8e}')

    plot_summary(all_rows)

    print('\n' + '=' * 78)
    print(f'已完成 {len(all_rows)}/{total_groups} 组，共 {len(all_rows)*NUM_INITIALIZATIONS} 次初始化')
    print(f'总耗时 {time.perf_counter()-global_t0:.1f} s')
    print('汇总CSV:', OUTPUT_DIR / 'gradient_variance_summary.csv')
    print('主图PDF:', OUTPUT_DIR / 'gradient_variance_vs_depth.pdf')
    print('辅助PDF:', OUTPUT_DIR / 'normalized_gradient_rms_vs_depth.pdf')
    print('=' * 78)


if __name__ == '__main__':
    main()
