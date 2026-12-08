# -*- coding: utf-8 -*-
"""
基于用户原始 4+4 比特 VQSL-VFE 基准代码的线路深度消融实验（修复设备初始化随机数消耗）。

不改变基准核心算法：
  (1) 目标态: rho = p |psi><psi| + (1-p) I/16；先模拟 default.qubit
      seed="global" 对全局 RNG 的 randint(0,10000000) 消耗，再产生 randn
  (2) VQSL: Rot + 环形 CNOT；C_HS = Tr(chi^2)-2Tr(chi rho)
  (3) VFE : 8 层 StronglyEntanglingLayers；损失 = -sqrt(P(all-zero))
  (4) 物理演化: U_x = expm(-i*x*H1)，qml.QubitUnitary(U_x)
  (5) Adam 学习率与原代码一致，VQSL 默认训练 600 次、取最优 checkpoint；
      VFE 600 次 x 4 重启。所有实验从同一规则重置基准随机数流。

绘图（每完成一组就更新，Ctrl+C 后可以断点续跑）：
  qfi_vs_depth.pdf/.png             L vs 近似 QFI / 精确 QFI（每个纯度单独子图）
  qfi_absolute_error_vs_depth.*     L vs 最终VFE估计QFI的绝对误差
  vqsl_cost_vs_depth.*              L vs 原始一阶段损失 C_HS（负数为正常）
  hs_error_vs_depth.*               L vs HS 距离平方（非负，对数坐标）
  total_time_vs_depth.*             L vs 总运行时间
  raw_results.csv / summary_results.csv / recommended_depths.csv

安装: pip install pennylane numpy scipy pandas matplotlib

使用示例：
  python VQSL_VFE_QFI_depth_sweep_baseline.py --mode smoke
  python VQSL_VFE_QFI_depth_sweep_baseline.py --mode full
  python VQSL_VFE_QFI_depth_sweep_baseline.py --mode full --purities 0.85 --depths 8 --output test_085_8L
  python VQSL_VFE_QFI_depth_sweep_baseline.py --mode robust
  python VQSL_VFE_QFI_depth_sweep_baseline.py --plot-only --output VQSL_VFE_QFI_depth_results_full
  python VQSL_VFE_QFI_depth_sweep_baseline.py --reference-only --purities 0.85

警告：
  QFI_FD = 8(1-F_root)/x^2 是小 x 下的近似；精确 QFI 通过谱分解单独求得。
  HS 很小不能保证 VFE 收敛；可能出现 QFI 误差抵消。
  full 默认每个 (纯度, 深度) 只运行一次；论文统计建议使用 robust。
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import expm, sqrtm, eigh

try:
    import pennylane as qml
    from pennylane import numpy as pnp
except ImportError:
    qml = None
    pnp = None


@dataclass
class ExperimentConfig:
    num_qubits_A: int = 4
    num_qubits_R: int = 4
    purities: tuple = (0.75, 0.80, 0.85, 0.90, 0.95)
    depths: tuple = (2, 4, 6, 8, 10, 11, 12, 14, 16)
    vfe_depth: int = 8
    x_time: float = 0.1

    # 与基准代码一致；smoke 仅用于检查接口，不能用于论文
    vqsl_epochs: int = 400
    vfe_epochs: int = 600
    vfe_restarts: int = 2
    lr_vqsl: float = 0.1
    lr_vfe: float = 0.1
    monitor_every: int = 50

    target_seeds: tuple = (42,)
    init_seeds: tuple = (42,)
    hs_threshold: float = 1e-4
    qfi_rel_threshold_percent: float = 1.0

    @property
    def total_qubits(self):
        return self.num_qubits_A + self.num_qubits_R

    @property
    def dim(self):
        return 2 ** self.num_qubits_A


def comma_floats(s):
    return tuple(float(x.strip()) for x in str(s).split(",") if x.strip())


def comma_ints(s):
    return tuple(int(x.strip()) for x in str(s).split(",") if x.strip())


def parse_args():
    p = argparse.ArgumentParser(description="VQSL-VFE baseline circuit-depth sweep")
    p.add_argument("--mode", choices=("full", "robust", "smoke"), default="full")
    p.add_argument("--purities", type=comma_floats, default=None,
                   help="Comma-separated, e.g. 0.75,0.80,0.85,0.90,0.95")
    p.add_argument("--depths", type=comma_ints, default=None,
                   help="Comma-separated, e.g. 2,4,6,8,10,11,12,14,16")
    p.add_argument("--target-seeds", type=comma_ints, default=None)
    p.add_argument("--init-seeds", type=comma_ints, default=None)
    p.add_argument("--vqsl-epochs", type=int, default=None)
    p.add_argument("--vfe-epochs", type=int, default=None)
    p.add_argument("--vfe-restarts", type=int, default=None)
    p.add_argument("--output", type=str, default=None)
    p.add_argument("--no-resume", action="store_true",
                   help="Clear previously saved CSV/config in the output folder")
    p.add_argument("--plot-only", action="store_true",
                   help="Regenerate figures from existing raw_results.csv")
    p.add_argument("--reference-only", action="store_true",
                   help="Check the deterministic target states and exact QFI without PennyLane")
    return p.parse_args()


def make_config(args):
    cfg = ExperimentConfig()
    if args.mode == "smoke":
        cfg.purities = (0.85,)
        cfg.depths = (8,)
        cfg.vqsl_epochs = 2
        cfg.vfe_epochs = 2
        cfg.vfe_restarts = 1
        cfg.monitor_every = 1
    elif args.mode == "robust":
        cfg.target_seeds = (42, 43, 44)
        cfg.init_seeds = (42, 43)
    for name, argname in (
        ("purities", "purities"), ("depths", "depths"),
        ("target_seeds", "target_seeds"), ("init_seeds", "init_seeds"),
        ("vqsl_epochs", "vqsl_epochs"), ("vfe_epochs", "vfe_epochs"),
        ("vfe_restarts", "vfe_restarts"),
    ):
        value = getattr(args, argname)
        if value is not None:
            setattr(cfg, name, value)

    # 即使只传了 --purities 0.85 或 --depths 8，也必须保持为元组
    cfg.purities = tuple(float(x) for x in cfg.purities)
    cfg.depths = tuple(int(x) for x in cfg.depths)
    cfg.target_seeds = tuple(int(x) for x in cfg.target_seeds)
    cfg.init_seeds = tuple(int(x) for x in cfg.init_seeds)
    if not all((cfg.purities, cfg.depths, cfg.target_seeds, cfg.init_seeds)):
        raise ValueError("Purities, depths, target seeds, init seeds cannot be empty")
    if cfg.num_qubits_A != 4 or cfg.num_qubits_R != 4:
        raise ValueError("This script preserves the original 4+4-qubit benchmark")
    if any(not (1 / cfg.dim <= purity <= 1) for purity in cfg.purities):
        raise ValueError("Purity must be in [1/16, 1]")
    if any(depth < 1 for depth in cfg.depths):
        raise ValueError("Depths must be positive integers")
    if min(cfg.vqsl_epochs, cfg.vfe_epochs, cfg.vfe_restarts) < 1:
        raise ValueError("Epochs and VFE restarts must be >=1")
    return cfg


# ------------------------------------------------------------
# 1. 目标态与哈密顿量：逐行遵照基准代码的公式
# ------------------------------------------------------------
def generate_target_state(purity, target_seed, cfg):
    """返回 (rho, psi, rng_after_target_draws)。

    原始基准先执行 np.random.seed(42)，紧接着 qml.device("default.qubit", ...)；
    在用户当前的 PennyLane 版本，设备默认 seed="global"，会执行一次
    np.random.randint(0, high=10000000)。
    因此必须模拟这一步随机数消耗后，才生成目标态的实部和虚部。
    随后同一个 RNG 继续生成 VQSL / VFE 参数，才能复现原始代码。
    """
    rng = np.random.RandomState(int(target_seed))
    rng.randint(0, high=10_000_000)  # 修复：还原旧版 qml.device(...) 的 RNG 消耗
    psi_rand = rng.randn(cfg.dim) + 1j * rng.randn(cfg.dim)
    psi_rand = psi_rand / np.linalg.norm(psi_rand)
    mix_p = np.sqrt((cfg.dim * purity - 1) / (cfg.dim - 1))
    rho_pure = np.outer(psi_rand, psi_rand.conj())
    rho_maximally_mixed = np.eye(cfg.dim) / cfg.dim
    rho = mix_p * rho_pure + (1 - mix_p) * rho_maximally_mixed
    return rho, psi_rand, rng


def init_rng_same_as_baseline(target_seed, init_seed, cfg, target_rng):
    if int(init_seed) == int(target_seed):
        # 最严格的基准复现：直接使用目标态生成后继续的同一个随机流
        return target_rng
    # 额外重复实验：独立初始化种子也遵循旧版的设备 -> 目标态 -> 参数顺序
    rng = np.random.RandomState(int(init_seed))
    rng.randint(0, high=10_000_000)  # 模拟设备默认 seed="global"
    rng.randn(cfg.dim)
    rng.randn(cfg.dim)
    return rng


def build_H1(cfg):
    Z = np.array([[1, 0], [0, -1]])
    I = np.eye(2)
    H1 = np.zeros((cfg.dim, cfg.dim), dtype=complex)
    for i in range(cfg.num_qubits_A):
        op = np.eye(1)
        for j in range(cfg.num_qubits_A):
            op = np.kron(op, Z) if i == j else np.kron(op, I)
        H1 += 0.5 * op
    return H1


def root_fidelity(a, b):
    """Uhlmann 根保真度；使用稳定的 Hermitian 特征分解。"""
    a = np.asarray(a, dtype=complex)
    b = np.asarray(b, dtype=complex)
    a = (a + a.conj().T) / 2
    b = (b + b.conj().T) / 2
    lam, vec = eigh(a, check_finite=False)
    sqrt_a = (vec * np.sqrt(np.clip(lam.real, 0, None))) @ vec.conj().T
    middle = sqrt_a @ b @ sqrt_a
    middle = (middle + middle.conj().T) / 2
    middle_eigenvalues = eigh(middle, eigvals_only=True, check_finite=False)
    return float(np.clip(np.sqrt(np.clip(middle_eigenvalues.real, 0, None)).sum(), 0, 1))


def original_root_fidelity(rho, rho_1):
    """对照检查基准的 scipy.linalg.sqrtm 写法。"""
    sqrt_rho = sqrtm(rho)
    exact_temp = sqrt_rho @ rho_1 @ sqrt_rho
    return float(np.real(np.trace(sqrtm(exact_temp))))


def exact_qfi_sld(rho, H1):
    """F_Q = 2 sum_{ij} ((lambda_i-lambda_j)^2/(lambda_i+lambda_j)) |H_ij|^2."""
    eigvals, eigvecs = eigh(np.asarray(rho), check_finite=False)
    eigvals = np.clip(eigvals.real, 0, None)
    H_in_basis = eigvecs.conj().T @ H1 @ eigvecs
    li, lj = eigvals[:, None], eigvals[None, :]
    prefactor = np.zeros((len(eigvals), len(eigvals)), dtype=float)
    denom = li + lj
    np.divide(2 * (li - lj) ** 2, denom, out=prefactor, where=denom > 1e-12)
    return float(np.sum(prefactor * np.abs(H_in_basis)**2).real)


def classical_references(rho, H1, U_x, x_time):
    rho_1 = U_x @ rho @ U_x.conj().T
    fidelity_exact = root_fidelity(rho, rho_1)
    original_fidelity = original_root_fidelity(rho, rho_1)
    if abs(fidelity_exact - original_fidelity) > 2e-6:
        raise RuntimeError("Two independent root-fidelity formulas disagree")
    exact_qfi = exact_qfi_sld(rho, H1)
    qfi_finite_difference = 8 * (1 - fidelity_exact) / (x_time**2)
    return fidelity_exact, exact_qfi, qfi_finite_difference


# ------------------------------------------------------------
# 2. 两个量子线路：保持基准门排列和 QubitUnitary(U_x)
# ------------------------------------------------------------
def make_qnodes(cfg, L, U_x, dev):
    all_wires = tuple(range(cfg.total_qubits))
    system_wires = tuple(range(cfg.num_qubits_A))
    reference_wires = tuple(range(cfg.num_qubits_A, cfg.total_qubits))

    def ansatz_VQSL(params, wires):
        for layer in range(L):
            for i, w in enumerate(wires):
                qml.Rot(params[layer, i, 0], params[layer, i, 1],
                        params[layer, i, 2], wires=w)
            for i in range(len(wires)):
                qml.CNOT(wires=[wires[i], wires[(i + 1) % len(wires)]])

    def ansatz_VFE(params):
        qml.StronglyEntanglingLayers(params, wires=reference_wires)

    @qml.qnode(dev, interface="autograd", diff_method="backprop")
    def get_reduced_dm(params):
        ansatz_VQSL(params, all_wires)
        return qml.density_matrix(wires=system_wires)

    @qml.qnode(dev, interface="autograd", diff_method="backprop")
    def compute_uncompute_circuit(p_rho, params_VFE):
        ansatz_VQSL(p_rho, all_wires)
        qml.QubitUnitary(U_x, wires=system_wires)
        ansatz_VFE(params_VFE)
        qml.adjoint(ansatz_VQSL)(p_rho, all_wires)
        return qml.probs(wires=all_wires)

    return get_reduced_dm, compute_uncompute_circuit


def lr_schedule(cfg, epoch, stage):
    if stage == "VQSL":
        if epoch < int(cfg.vqsl_epochs * 0.6):
            return cfg.lr_vqsl
        if epoch < int(cfg.vqsl_epochs * 0.8):
            return 0.05
        return 0.01
    if epoch < int(cfg.vfe_epochs * 0.5):
        return cfg.lr_vfe
    if epoch < int(cfg.vfe_epochs * 0.8):
        return 0.05
    return 0.01


def train_vqsl(cfg, L, rho, get_reduced_dm, rng):
    """基准的 C_HS；完整训练600次，按真实 pre-update cost 选最优 checkpoint。"""
    target_rho = pnp.array(rho, requires_grad=False)
    target_purity = float(np.real(np.trace(rho @ rho)))

    # 基准的参数初始化: np.random.normal(0,0.05,size=(L,8,3))；设备种子随机消耗已在 rho 前模拟
    initial = rng.normal(0, 0.05, size=(L, cfg.total_qubits, 3))
    params = pnp.array(initial, requires_grad=True)
    opt = qml.AdamOptimizer(stepsize=cfg.lr_vqsl)

    def vqsl_cost(weights):
        chi_A = get_reduced_dm(weights)
        pur = pnp.real(pnp.trace(chi_A @ chi_A))
        over = pnp.real(pnp.trace(chi_A @ target_rho))
        return pur - 2.0 * over  # 精确保持用户基准公式

    first_cost = float(vqsl_cost(params))
    best_cost = first_cost
    best_epoch = 0
    best_params = np.array(initial, copy=True)
    t0 = time.perf_counter()

    print(f"    First Rot initial: {initial[0, 0, :]}")
    print(f"    Initial C_HS={first_cost:.10f}; initial HS^2={first_cost+target_purity:.10e}")

    for epoch in range(cfg.vqsl_epochs):
        opt.stepsize = lr_schedule(cfg, epoch, "VQSL")
        before_params = params
        params, pre_update_cost = opt.step_and_cost(vqsl_cost, params)
        pre_update_cost = float(pre_update_cost)
        # step_and_cost 返回的是更新前的损失，必须保存对应的更新前参数
        if pre_update_cost < best_cost:
            best_cost = pre_update_cost
            best_epoch = epoch
            best_params = np.array(before_params, copy=True)

        if ((epoch + 1) % cfg.monitor_every == 0
                or epoch == 0 or epoch + 1 == cfg.vqsl_epochs):
            print(f"    VQSL epoch {epoch+1:4d}/{cfg.vqsl_epochs}: "
                  f"HS^2(before)={pre_update_cost+target_purity:.9e}, "
                  f"best HS^2={best_cost+target_purity:.9e}", flush=True)

    # 最后一次更新后的 checkpoint 在 step_and_cost 中尚未计入
    final_cost = float(vqsl_cost(params))
    if final_cost < best_cost:
        best_cost = final_cost
        best_epoch = cfg.vqsl_epochs
        best_params = np.array(params, copy=True)

    best_hs = max(0.0, best_cost + target_purity)
    best_autograd = pnp.array(best_params, requires_grad=False)
    learned_rho = np.asarray(get_reduced_dm(best_autograd), dtype=complex)
    elapsed = time.perf_counter() - t0
    print(f"    VQSL best after {best_epoch} updates; "
          f"C_HS={best_cost:.10f}, HS^2={best_hs:.10e}", flush=True)
    return best_autograd, best_cost, best_hs, learned_rho, best_epoch, elapsed


def train_vfe(cfg, params_rho, compute_uncompute_circuit, rng):
    """保持原始损失 -sqrt(P0) 和 StronglyEntanglingLayers 的默认线路规则。"""
    shape = qml.StronglyEntanglingLayers.shape(
        n_layers=cfg.vfe_depth, n_wires=cfg.num_qubits_R)

    def vfe_cost(params_VFE):
        probs = compute_uncompute_circuit(params_rho, params_VFE)
        return -pnp.sqrt(probs[0])  # 保持用户原始损失：没有平方或额外平滑

    best_fidelity = -np.inf
    best_restart = -1
    best_epoch = -1
    t0 = time.perf_counter()

    for attempt in range(cfg.vfe_restarts):
        params = pnp.array(rng.normal(0, 0.05, size=shape), requires_grad=True)
        opt = qml.AdamOptimizer(stepsize=cfg.lr_vfe)
        current_best = float(-vfe_cost(params))
        if current_best > best_fidelity:
            best_fidelity = current_best
            best_restart, best_epoch = attempt + 1, 0
        for epoch in range(cfg.vfe_epochs):
            opt.stepsize = lr_schedule(cfg, epoch, "VFE")
            params, pre_update_cost = opt.step_and_cost(vfe_cost, params)
            fid = float(-pre_update_cost)
            if not np.isfinite(fid):
                raise FloatingPointError("Non-finite VFE loss encountered")
            current_best = max(current_best, fid)
            if fid > best_fidelity:
                best_fidelity = fid
                best_restart, best_epoch = attempt + 1, epoch
            if ((epoch + 1) % cfg.monitor_every == 0
                    or epoch == 0 or epoch + 1 == cfg.vfe_epochs):
                print(f"    VFE restart {attempt+1}/{cfg.vfe_restarts}, "
                      f"epoch {epoch+1:4d}/{cfg.vfe_epochs}: "
                      f"best root F={current_best:.9f}", flush=True)
        final_fid = float(-vfe_cost(params))
        if final_fid > best_fidelity:
            best_fidelity = final_fid
            best_restart, best_epoch = attempt + 1, cfg.vfe_epochs
        print(f"    VFE restart {attempt+1} finished, "
              f"best root F={max(current_best,final_fid):.9f}", flush=True)

    elapsed = time.perf_counter() - t0
    return float(np.clip(best_fidelity, 0, 1)), best_restart, best_epoch, elapsed


# ------------------------------------------------------------
# 3. 单项实验：保留VQSL训练与VFE训练顺序和同一连续随机流
# ------------------------------------------------------------
def run_case(cfg, purity, L, target_seed, init_seed, H1, U_x, dev):
    rho, psi, target_rng = generate_target_state(purity, target_seed, cfg)
    rng = init_rng_same_as_baseline(target_seed, init_seed, cfg, target_rng)
    f_exact, qfi_exact, qfi_fd_exact = classical_references(rho, H1, U_x, cfg.x_time)
    actual_purity = float(np.real(np.trace(rho @ rho)))

    print(f"    target rho[0,0]={rho[0,0]:.12f}; rho[0,1]={rho[0,1]:.12f}")
    print(f"    target purity={actual_purity:.9f}; exact root F={f_exact:.9f}")
    print(f"    exact QFI={qfi_exact:.9f}; exact FD QFI={qfi_fd_exact:.9f}")
    get_reduced_dm, compute_uncompute = make_qnodes(cfg, L, U_x, dev)
    t0 = time.perf_counter()

    params_rho, best_cost, hs, chi_A, best_epoch, vqsl_sec = train_vqsl(
        cfg, L, rho, get_reduced_dm, rng)
    f_vfe, best_restart, best_vfe_epoch, vfe_sec = train_vfe(
        cfg, params_rho, compute_uncompute, rng)
    elapsed = time.perf_counter() - t0

    rho_1_learned = U_x @ chi_A @ U_x.conj().T
    f_learned_exact = root_fidelity(chi_A, rho_1_learned)
    qfi_fd_learned_exact = 8 * (1 - f_learned_exact) / cfg.x_time**2
    qfi_learned_exact = exact_qfi_sld(chi_A, H1)
    qfi_vfe = 8 * (1 - f_vfe) / cfg.x_time**2
    qfi_abs_err = abs(qfi_vfe - qfi_exact)
    qfi_rel_err = 100 * qfi_abs_err / max(abs(qfi_exact), 1e-12)

    # signed decomposition: three terms sum to QFI_VFE - QFI_exact
    vfe_term = qfi_vfe - qfi_fd_learned_exact
    learning_term = qfi_fd_learned_exact - qfi_fd_exact
    finite_difference_term = qfi_fd_exact - qfi_exact

    result = {
        "purity": float(purity), "L_VQSL": int(L), "L_VFE": cfg.vfe_depth,
        "target_seed": int(target_seed), "init_seed": int(init_seed),
        "target_purity_actual": actual_purity,
        "VQSL_C_HS": best_cost,
        "VQSL_HS_error_squared": hs,
        "VQSL_best_epoch": best_epoch,
        "VFE_best_restart": best_restart,
        "VFE_best_epoch": best_vfe_epoch,
        "F_root_exact": f_exact,
        "F_root_learned_exact": f_learned_exact,
        "F_root_VFE": f_vfe,
        "F_root_VFE_optimization_gap": f_learned_exact - f_vfe,
        "QFI_exact": qfi_exact,
        "QFI_finite_difference_exact": qfi_fd_exact,
        "QFI_learned_exact": qfi_learned_exact,
        "QFI_finite_difference_learned": qfi_fd_learned_exact,
        "QFI_VFE": qfi_vfe,
        "QFI_absolute_error": qfi_abs_err,
        "QFI_relative_error_percent": qfi_rel_err,
        "QFI_signed_error_VFE": vfe_term,
        "QFI_signed_error_VQSL": learning_term,
        "QFI_signed_error_finite_difference": finite_difference_term,
        "VQSL_trainable_params": 3 * cfg.total_qubits * int(L),
        "VQSL_Rot_gates": cfg.total_qubits * int(L),
        "VQSL_CNOT_gates": cfg.total_qubits * int(L),
        "VFE_trainable_params": 3 * cfg.num_qubits_R * cfg.vfe_depth,
        "VQSL_seconds": vqsl_sec,
        "VFE_seconds": vfe_sec,
        "total_seconds": elapsed,
        "meets_HS_threshold": bool(hs <= cfg.hs_threshold),
        "meets_QFI_threshold": bool(qfi_rel_err <= cfg.qfi_rel_threshold_percent),
        "meets_both_thresholds": bool(hs <= cfg.hs_threshold and
                                     qfi_rel_err <= cfg.qfi_rel_threshold_percent),
    }
    print(f"    RESULT: L={L}, P={purity:.2f}, HS^2={hs:.8e}, "
          f"QFI_VFE={qfi_vfe:.8f}, exact_QFI={qfi_exact:.8f}, "
          f"relative_error={qfi_rel_err:.3f}%", flush=True)
    return result


# ------------------------------------------------------------
# 4. 统计、制图：全部使用真实计算结果；不做示意数据填补
# ------------------------------------------------------------
def summarize(raw):
    # pandas std(ddof=1), 单次运行时 fillna(0) 仅用于绘图，不是假装存在重复
    out = raw.groupby(["purity", "L_VQSL"], as_index=False).agg(
        n_runs=("QFI_VFE", "size"),
        qfi_vfe_mean=("QFI_VFE", "mean"),
        qfi_vfe_std=("QFI_VFE", "std"),
        qfi_exact_mean=("QFI_exact", "mean"),
        qfi_absolute_error_mean=("QFI_absolute_error", "mean"),
        qfi_absolute_error_std=("QFI_absolute_error", "std"),
        vqsl_c_hs_mean=("VQSL_C_HS", "mean"),
        vqsl_c_hs_std=("VQSL_C_HS", "std"),
        hs_error_mean=("VQSL_HS_error_squared", "mean"),
        hs_error_std=("VQSL_HS_error_squared", "std"),
        total_seconds_mean=("total_seconds", "mean"),
        total_seconds_std=("total_seconds", "std"),
        success_rate=("meets_both_thresholds", "mean"),
    )
    return out.sort_values(["purity", "L_VQSL"])


def set_chart_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11, "axes.labelsize": 12,
        "axes.titlesize": 12, "xtick.labelsize": 10,
        "ytick.labelsize": 10, "legend.fontsize": 10,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.unicode_minus": False,
    })


def save_figure(fig, outdir, stem):
    fig.savefig(outdir / (stem + ".pdf"), bbox_inches="tight")
    fig.savefig(outdir / (stem + ".png"), dpi=350, bbox_inches="tight")
    plt.close(fig)


def plot_lines(summary, cfg, outdir, y_col, std_col, ylabel, stem,
               log_y=False, show_zero=False):
    fig, ax = plt.subplots(figsize=(9.2, 5.5))
    for purity in cfg.purities:
        sub = summary[np.isclose(summary["purity"], purity)].sort_values("L_VQSL")
        if sub.empty:
            continue
        x = sub["L_VQSL"].to_numpy()
        y = sub[y_col].to_numpy()
        if log_y:
            y = np.maximum(y, 1e-14)
        line, = ax.plot(x, y, "-o", markersize=5, linewidth=1.8,
                        label=f"Purity = {purity:.2f}")
        if (sub["n_runs"] > 1).any():
            sd = sub[std_col].fillna(0).to_numpy()
            lower = y - sd
            upper = y + sd
            if log_y:
                lower = np.maximum(lower, 1e-14)
            ax.fill_between(x, lower, upper, color=line.get_color(), alpha=0.15)
    ax.set_xlabel("VQSL circuit depth $L$")
    ax.set_ylabel(ylabel)
    ax.set_xticks(cfg.depths)
    if log_y:
        ax.set_yscale("log")
    elif show_zero:
        ax.axhline(0, linewidth=0.7, alpha=0.45)
    ax.grid(alpha=0.23, linestyle="--")
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    save_figure(fig, outdir, stem)


def plot_qfi_per_purity(summary, cfg, outdir):
    # 一行/每个子图对应一种纯度，避免5种纯度、精确线和估计线过分重叠
    n = len(cfg.purities)
    fig, axes = plt.subplots(n, 1, figsize=(9.2, max(3.2, 2.35*n)), sharex=True,
                             squeeze=False)
    for i, purity in enumerate(cfg.purities):
        ax = axes[i, 0]
        sub = summary[np.isclose(summary["purity"], purity)].sort_values("L_VQSL")
        if sub.empty:
            ax.text(0.5, 0.5, "No completed runs", transform=ax.transAxes,
                    ha="center", va="center")
            continue
        x = sub["L_VQSL"].to_numpy()
        estimated = sub["qfi_vfe_mean"].to_numpy()
        exact = sub["qfi_exact_mean"].to_numpy()
        ax.plot(x, estimated, "o-", label=r"$F_Q^{\mathrm{VFE}}$")
        ax.plot(x, exact, "--", label=r"$F_Q^{\mathrm{exact}}$")
        if (sub["n_runs"] > 1).any():
            std = sub["qfi_vfe_std"].fillna(0).to_numpy()
            ax.fill_between(x, estimated-std, estimated+std, alpha=0.14)
        ax.set_ylabel(r"$F_Q$")
        ax.set_title(f"Purity = {purity:.2f}", loc="left")
        ax.grid(alpha=0.22, linestyle="--")
        if i == 0:
            ax.legend(frameon=False, loc="best")
    axes[-1, 0].set_xlabel("VQSL circuit depth $L$")
    axes[-1, 0].set_xticks(cfg.depths)
    fig.tight_layout()
    save_figure(fig, outdir, "qfi_vs_depth")


def export_results(rawfile, cfg, outdir):
    raw = pd.read_csv(rawfile)
    if raw.empty:
        return
    summ = summarize(raw)
    summ.to_csv(outdir / "summary_results.csv", index=False, float_format="%.12g")
    recommendations = []
    for purity in cfg.purities:
        sub = summ[np.isclose(summ["purity"], purity)]
        feasible = sub[sub["success_rate"] >= 1.0].sort_values("L_VQSL")
        # 只有已测试深度全部重复达到两个预设阈值时才推荐；未完成不推断
        recommendations.append({
            "purity": float(purity),
            "recommended_depth": (int(feasible.iloc[0]["L_VQSL"])
                                  if not feasible.empty else np.nan),
            "note": ("Lowest tested depth passing both thresholds in all recorded runs"
                     if not feasible.empty else "No tested depth passed both thresholds")
        })
    pd.DataFrame(recommendations).to_csv(outdir / "recommended_depths.csv", index=False)

    set_chart_style()
    plot_qfi_per_purity(summ, cfg, outdir)
    plot_lines(summ, cfg, outdir,
               "qfi_absolute_error_mean", "qfi_absolute_error_std",
               r"Absolute QFI error $|F_Q^{\mathrm{VFE}}-F_Q^{\mathrm{exact}}|$",
               "qfi_absolute_error_vs_depth")
    plot_lines(summ, cfg, outdir,
               "vqsl_c_hs_mean", "vqsl_c_hs_std",
               r"Original VQSL loss $\mathcal{C}_{\mathrm{HS}}$", "vqsl_cost_vs_depth")
    plot_lines(summ, cfg, outdir,
               "hs_error_mean", "hs_error_std",
               r"HS purification error $\|\chi_A-\rho\|_F^2$",
               "hs_error_vs_depth", log_y=True)
    plot_lines(summ, cfg, outdir,
               "total_seconds_mean", "total_seconds_std",
               "Total training time (s)", "total_time_vs_depth")
    print(f"    CSV and figures updated: {outdir.resolve()}", flush=True)


def config_snapshot(cfg):
    return {"config": asdict(cfg), "schema": "baseline-rot-ring-QubitUnitary-CHS-rootF-legacy-device-RNG-v2"}


def ensure_config(outdir, cfg, reset):
    outdir.mkdir(parents=True, exist_ok=True)
    configfile = outdir / "experiment_config.json"
    rawfile = outdir / "raw_results.csv"
    if reset:
        if rawfile.exists():
            rawfile.unlink()
        if configfile.exists():
            configfile.unlink()
    new_conf = config_snapshot(cfg)
    if configfile.exists():
        old_conf = json.loads(configfile.read_text(encoding="utf-8"))
        if old_conf != json.loads(json.dumps(new_conf)):
            raise ValueError(
                f"Existing experiment has different settings: {configfile}\n"
                "Choose a new --output folder, or use --no-resume to start anew."
            )
    else:
        configfile.write_text(json.dumps(new_conf, ensure_ascii=False, indent=2),
                              encoding="utf-8")
    return rawfile


def show_references(cfg):
    H1 = build_H1(cfg)
    U_x = expm(-1j * cfg.x_time * H1)
    print("Reference matching legacy qml.device default seed=global RNG consumption:")
    for seed in cfg.target_seeds:
        for purity in cfg.purities:
            rho, _, rng = generate_target_state(purity, seed, cfg)
            f, q, qfd = classical_references(rho, H1, U_x, cfg.x_time)
            print(f"seed={seed} purity={purity:.2f}: root F={f:.9f}, "
                  f"SLD QFI={q:.9f}, FD QFI={qfd:.9f}, "
                  f"rho[0,0]={rho[0,0]}")


def main():
    args = parse_args()
    cfg = make_config(args)
    if args.reference_only:
        show_references(cfg)
        return
    outdir = Path(args.output or ("VQSL_VFE_QFI_depth_results_" + args.mode))
    if args.plot_only:
        rawfile = outdir / "raw_results.csv"
        if not rawfile.exists():
            raise FileNotFoundError(f"Missing results CSV: {rawfile}")
        export_results(rawfile, cfg, outdir)
        return
    if qml is None:
        raise ImportError("PennyLane is required; install with: pip install pennylane")

    rawfile = ensure_config(outdir, cfg, args.no_resume)
    old = pd.read_csv(rawfile) if rawfile.exists() else pd.DataFrame()
    done = set()
    if not old.empty:
        for row in old.itertuples(index=False):
            done.add((round(float(row.purity), 8), int(row.L_VQSL),
                      int(row.target_seed), int(row.init_seed)))

    total = (len(cfg.purities) * len(cfg.depths)
             * len(cfg.target_seeds) * len(cfg.init_seeds))
    H1 = build_H1(cfg)
    U_x = expm(-1j * cfg.x_time * H1)
    dev = qml.device("default.qubit", wires=cfg.total_qubits)

    print("=" * 76)
    print("Original baseline VQSL-VFE depth sweep (4 system + 4 auxiliary qubits)")
    print(f"Purities: {cfg.purities}")
    print(f"VQSL depths: {cfg.depths}; VFE fixed depth: {cfg.vfe_depth}")
    print(f"VQSL epochs={cfg.vqsl_epochs}, VFE epochs={cfg.vfe_epochs}, "
          f"VFE restarts={cfg.vfe_restarts}")
    print("VQSL loss: Tr(chi^2)-2Tr(chi rho); VFE loss: -sqrt(P0)")
    print("Legacy RNG: device seed randint -> target real/imag -> VQSL -> VFE (each run reset)")
    print("No early stop; keep best VQSL checkpoint across full training budget")
    if cfg.vqsl_epochs != 600 or cfg.vfe_epochs != 600 or cfg.vfe_restarts != 4:
        print("WARNING: Non-baseline training budget selected; original baseline uses "
              "VQSL 600 epochs, VFE 600 epochs, and VFE 4 restarts.")
    print(f"Total jobs: {total}; previous completed jobs: {len(done)}")
    print("=" * 76, flush=True)

    task = 0
    try:
        for target_seed in cfg.target_seeds:
            for purity in cfg.purities:
                for L in cfg.depths:
                    for init_seed in cfg.init_seeds:
                        task += 1
                        key = (round(purity, 8), L, target_seed, init_seed)
                        if key in done:
                            print(f"[SKIP {task}/{total}] {key}")
                            continue
                        print("\n" + "-" * 76)
                        print(f"[RUN {task}/{total}] purity={purity:.2f}, L={L}, "
                              f"target_seed={target_seed}, init_seed={init_seed}", flush=True)
                        record = run_case(cfg, purity, L, target_seed, init_seed, H1, U_x, dev)
                        # 先落盘，再绘图；被 Ctrl+C 中断时只需重跑当前未完成的一组
                        pd.DataFrame([record]).to_csv(
                            rawfile, mode="a", index=False,
                            header=not rawfile.exists(), float_format="%.12g")
                        done.add(key)
                        export_results(rawfile, cfg, outdir)
    except KeyboardInterrupt:
        print("\nInterrupted. Completed runs are saved. Re-run with the same command to resume.")
        if rawfile.exists():
            export_results(rawfile, cfg, outdir)
        return

    if rawfile.exists():
        export_results(rawfile, cfg, outdir)
    print("\nAll requested experiments finished.")


if __name__ == "__main__":
    main()
