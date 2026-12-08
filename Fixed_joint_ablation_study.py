# -*- coding: utf-8 -*-
"""
固定 HEA + VFE 联合优化（不再追加独立 VFE/QFE 训练）

安装依赖：pip install pennylane scipy matplotlib

联合目标：
    L_joint(theta, phi) = C_HS(theta) - 0.05 * F_var(theta, phi) + 0.0001 * D

其中：
    C_HS = Tr[(chi_A(theta) - rho_0)^2]
    F_var = |<Psi(theta)|(U_delta^dagger ⊗ V_R(phi))|Psi(theta)>|

固定 HEA 的 D 取 VQSL 重复层数 L（常数）。它在联合训练期间不会影响梯度。
全程同时更新 theta、phi；完成联合训练后直接计算有限差分 QFI，
不执行冻结 theta、仅优化 phi 的额外 VFE 阶段。

输出：
    fixed_joint_qfi_convergence.pdf        当前迭代的 QFI 收敛曲线
    fixed_joint_loss_diagnostics.pdf       HS、联合损失、QFI 绝对误差
    fixed_joint_training_history.csv       每轮训练数据
    fixed_joint_checkpoints.csv            部分检查点的真实 QFI 诊断

注意：在固定 theta 下 F_var 尚未完全最大化时，8(1-F_var)/delta^2
不一定是最终真实态的 QFI；真实 QFI 仅用于训练外的数值检验。
"""

from pathlib import Path
import csv
import time

import pennylane as qml
from pennylane import numpy as np
import scipy.linalg
import matplotlib.pyplot as plt

# ============================================================
# 0. 系统、线路及联合优化超参数
# ============================================================
np.random.seed(42)

NUM_QUBITS_A = 4
NUM_QUBITS_R = 4
TOTAL_QUBITS = NUM_QUBITS_A + NUM_QUBITS_R
WIRES_A = list(range(NUM_QUBITS_A))
WIRES_R = list(range(NUM_QUBITS_A, TOTAL_QUBITS))

DESIRED_PURITY = 0.95
DELTA = 0.1

L = 6                          # 固定 HEA 的 VQSL 重复层数
VFE_LAYERS = 8                  # 第二线路的固定结构深度
JOINT_EPOCHS = 800             # 只进行一段联合训练
LR_JOINT = 0.1
LAMBDA = 0.05
ETA = 0.0001
D = L                           # D 的含义：固定 VQSL 重复层数；训练时为常数

HS_TARGET = 1e-3                # 只用于模型检查点的可行性判定和报告
PRINT_EVERY = 50
CHECKPOINT_EVERY = 50
EPS_FID = 1e-12

PLOT_X_MAX = JOINT_EPOCHS       # 画全部联合训练轮数
PLOT_Y_MIN = 0.0
PLOT_Y_MAX = None               # 不人为截断大于 64 的初期 QFI 估计

OUT_DIR = Path(__file__).resolve().parent
QFI_PDF_PATH = OUT_DIR / "fixed_joint_qfi_convergence.pdf"
DIAGNOSTIC_PDF_PATH = OUT_DIR / "fixed_joint_loss_diagnostics.pdf"
HISTORY_CSV_PATH = OUT_DIR / "fixed_joint_training_history.csv"
CHECKPOINT_CSV_PATH = OUT_DIR / "fixed_joint_checkpoints.csv"

DEV = qml.device("default.qubit", wires=TOTAL_QUBITS)


# ============================================================
# 1. 生成目标 rho_0、参数编码哈密顿量和严格精确 QFI
# ============================================================

def make_target_state(purity):
    dim = 2 ** NUM_QUBITS_A
    if not (1.0 / dim <= purity <= 1.0):
        raise ValueError(f"{NUM_QUBITS_A} 比特态要求 purity∈[{1/dim}, 1]。")

    mix_p = np.sqrt((dim * purity - 1.0) / (dim - 1.0))
    psi_rand = np.random.randn(dim) + 1j * np.random.randn(dim)
    psi_rand = psi_rand / np.linalg.norm(psi_rand)
    rho_pure = np.outer(psi_rand, psi_rand.conj())
    rho_mixed = np.eye(dim, dtype=complex) / dim
    rho0 = mix_p * rho_pure + (1.0 - mix_p) * rho_mixed
    return np.array(rho0, dtype=complex), float(mix_p)


def make_generator():
    z = np.array([[1, 0], [0, -1]], dtype=complex)
    identity = np.eye(2, dtype=complex)
    dim = 2 ** NUM_QUBITS_A
    h = np.zeros((dim, dim), dtype=complex)
    for j in range(NUM_QUBITS_A):
        term = np.eye(1, dtype=complex)
        for k in range(NUM_QUBITS_A):
            term = np.kron(term, z if k == j else identity)
        h = h + 0.5 * term
    return h


def root_fidelity_exact(rho_a, rho_b):
    """F_root(rho_a,rho_b)=Tr sqrt(sqrt(rho_a) rho_b sqrt(rho_a))."""
    sqrt_a = scipy.linalg.sqrtm(np.asarray(rho_a, dtype=complex))
    middle = sqrt_a @ np.asarray(rho_b, dtype=complex) @ sqrt_a
    middle = 0.5 * (middle + middle.conj().T)
    val = np.real(np.trace(scipy.linalg.sqrtm(middle)))
    return float(np.clip(val, 0.0, 1.0))


def qfi_delta_from_fidelity(fid, delta):
    fid = float(np.clip(np.real(fid), 0.0, 1.0))
    return 8.0 * (1.0 - fid) / (delta**2)


def exact_qfi_unitary(rho_mat, h_mat, eps=1e-12):
    """SLD-QFI = 2 sum_{ij} (l_i-l_j)^2/(l_i+l_j) |<i|H|j>|^2."""
    state = np.asarray(rho_mat, dtype=complex)
    state = 0.5 * (state + state.conj().T)
    eigvals, eigvecs = np.linalg.eigh(state)
    h_eig = eigvecs.conj().T @ np.asarray(h_mat, dtype=complex) @ eigvecs
    qfi = 0.0
    for i in range(len(eigvals)):
        for j in range(len(eigvals)):
            denom = eigvals[i] + eigvals[j]
            if denom > eps:
                qfi += 2.0 * float((eigvals[i] - eigvals[j])**2 / denom) * float(np.abs(h_eig[i, j])**2)
    return float(qfi)


RHO_0, MIX_P = make_target_state(DESIRED_PURITY)
TARGET_PURITY = float(np.real(np.trace(RHO_0 @ RHO_0)))
H1 = make_generator()
U_X = scipy.linalg.expm(-1j * DELTA * np.asarray(H1, dtype=complex))
RHO_1 = U_X @ np.asarray(RHO_0, dtype=complex) @ U_X.conj().T

FIDELITY_EXACT = root_fidelity_exact(RHO_0, RHO_1)
QFI_EXACT = exact_qfi_unitary(RHO_0, H1)
QFI_DELTA_EXACT = qfi_delta_from_fidelity(FIDELITY_EXACT, DELTA)

print("\n>>> 目标态与理论参考值")
print(f"系统 A={NUM_QUBITS_A} qubits, R={NUM_QUBITS_R} qubits, total={TOTAL_QUBITS}")
print(f"目标纯度={DESIRED_PURITY:.6f}; 实际纯度={TARGET_PURITY:.8f}; mix_p={MIX_P:.8f}")
print(f"HEA L={L}, VFE layers={VFE_LAYERS}, delta={DELTA}")
print(f"联合损失: C_HS - {LAMBDA}*F + {ETA}*D (D={D}, 固定常数)")
print(f"目标态根保真度: {FIDELITY_EXACT:.8f}")
print(f"目标态严格精确 QFI: {QFI_EXACT:.8f}")
print(f"目标态精确有限差分 QFI: {QFI_DELTA_EXACT:.8f}")
print(f"有限步长自身误差: {abs(QFI_DELTA_EXACT-QFI_EXACT):.6e}")


# ============================================================
# 2. VQSL 和 VFE 两条固定结构线路
# ============================================================

def ansatz_vqsl(theta):
    for layer in range(L):
        for w in range(TOTAL_QUBITS):
            qml.Rot(theta[layer, w, 0], theta[layer, w, 1], theta[layer, w, 2], wires=w)
        for w in range(TOTAL_QUBITS):
            qml.CNOT(wires=[w, (w + 1) % TOTAL_QUBITS])


def ansatz_vfe(phi):
    qml.StronglyEntanglingLayers(phi, wires=WIRES_R)


@qml.qnode(DEV, interface="autograd", diff_method="backprop")
def reduced_dm_qnode(theta):
    ansatz_vqsl(theta)
    return qml.density_matrix(wires=WIRES_A)


@qml.qnode(DEV, interface="autograd", diff_method="backprop")
def compute_uncompute_qnode(theta, phi):
    """P(00...0) = |<Psi(theta)|(U_X ⊗ V_R(phi))|Psi(theta)>|^2."""
    ansatz_vqsl(theta)
    qml.QubitUnitary(U_X, wires=WIRES_A)
    ansatz_vfe(phi)
    qml.adjoint(ansatz_vqsl)(theta)
    return qml.probs(wires=range(TOTAL_QUBITS))


# ============================================================
# 3. 完整 HS 误差、根重叠模与联合损失
# ============================================================

def c_hs(theta):
    chi_a = reduced_dm_qnode(theta)
    tr_chi2 = np.real(np.trace(chi_a @ chi_a))
    tr_chirho = np.real(np.trace(chi_a @ RHO_0))
    return tr_chi2 + TARGET_PURITY - 2.0 * tr_chirho


def f_var(theta, phi):
    probs = compute_uncompute_qnode(theta, phi)
    return np.sqrt(probs[0] + EPS_FID)  # 开平方得到重叠振幅的模


def joint_loss(theta, phi):
    return c_hs(theta) - LAMBDA * f_var(theta, phi) + ETA * D


def training_metrics(theta, phi):
    hs_val = float(c_hs(theta))
    fid_val = float(np.clip(float(f_var(theta, phi)), 0.0, 1.0))
    loss_val = hs_val - LAMBDA * fid_val + ETA * D
    qfi_val = qfi_delta_from_fidelity(fid_val, DELTA)
    return {
        "hs": hs_val,
        "fidelity": fid_val,
        "loss": loss_val,
        "qfi": qfi_val,
        "qfi_abs_error": abs(qfi_val - QFI_EXACT),
    }


def prepared_state_diagnostics(theta):
    """仅用于训练外的数值检验，不参与损失函数或模型选择。"""
    chi = np.asarray(reduced_dm_qnode(theta), dtype=complex)
    chi = 0.5 * (chi + chi.conj().T)
    chi = chi / np.trace(chi)
    chi_1 = U_X @ chi @ U_X.conj().T
    fid_chi = root_fidelity_exact(chi, chi_1)
    qfi_chi = exact_qfi_unitary(chi, H1)
    qfi_chi_delta = qfi_delta_from_fidelity(fid_chi, DELTA)
    hs_chi = float(np.real(np.trace((chi - np.asarray(RHO_0)) @ (chi - np.asarray(RHO_0)))))
    return {
        "hs_prepared": hs_chi,
        "fidelity_prepared_exact": fid_chi,
        "qfi_prepared_exact": qfi_chi,
        "qfi_prepared_delta_exact": qfi_chi_delta,
        "state_qfi_error": abs(qfi_chi - QFI_EXACT),
    }


# ============================================================
# 4. 联合训练：从头同时更新 theta 和 phi，不冻结、不额外优化VFE
# ============================================================

THETA_SHAPE = (L, TOTAL_QUBITS, 3)
PHI_SHAPE = qml.StronglyEntanglingLayers.shape(n_layers=VFE_LAYERS, n_wires=NUM_QUBITS_R)

theta = np.random.normal(0.0, 0.05, size=THETA_SHAPE, requires_grad=True)
phi = np.random.normal(0.0, 0.05, size=PHI_SHAPE, requires_grad=True)
opt = qml.AdamOptimizer(stepsize=LR_JOINT)

history = []
checkpoint_rows = []
best_feasible = None          # 保存满足 C_HS < HS_TARGET 的最小联合损失检查点
best_hs = None                # 如无可行点，退回 HS 最小的联合训练检查点


def consider_checkpoint(iteration, theta_now, phi_now, metrics):
    global best_feasible, best_hs
    candidate = {
        "iteration": iteration,
        "theta": np.array(theta_now, requires_grad=True),
        "phi": np.array(phi_now, requires_grad=True),
        "metrics": metrics.copy(),
    }
    if best_hs is None or metrics["hs"] < best_hs["metrics"]["hs"]:
        best_hs = candidate
    if metrics["hs"] < HS_TARGET:
        if best_feasible is None or metrics["loss"] < best_feasible["metrics"]["loss"]:
            best_feasible = candidate


def record_iteration(iteration, theta_now, phi_now, with_diagnostic=False):
    metrics = training_metrics(theta_now, phi_now)
    history.append({
        "iteration": iteration,
        "C_HS": metrics["hs"],
        "variational_root_fidelity": metrics["fidelity"],
        "joint_loss": metrics["loss"],
        "current_variational_qfi": metrics["qfi"],
        "exact_qfi": QFI_EXACT,
        "qfi_absolute_error": metrics["qfi_abs_error"],
        "hs_target_satisfied": int(metrics["hs"] < HS_TARGET),
    })
    consider_checkpoint(iteration, theta_now, phi_now, metrics)
    if with_diagnostic:
        diag = prepared_state_diagnostics(theta_now)
        checkpoint_rows.append({"iteration": iteration, **metrics, **diag})
    return metrics


print("\n>>> 固定HEA + VFE 从头联合优化启动")
print("只执行联合训练；无额外 VFE 重启阶段；无冻结 theta 阶段。")
start = time.time()
record_iteration(0, theta, phi, with_diagnostic=True)

for epoch in range(1, JOINT_EPOCHS + 1):
    if epoch == int(JOINT_EPOCHS * 0.6):
        opt.stepsize = LR_JOINT * 0.5
    if epoch == int(JOINT_EPOCHS * 0.8):
        opt.stepsize = LR_JOINT * 0.1

    (theta, phi), _ = opt.step_and_cost(joint_loss, theta, phi)

    metrics = record_iteration(
        epoch,
        theta,
        phi,
        with_diagnostic=(epoch % CHECKPOINT_EVERY == 0 or epoch == JOINT_EPOCHS),
    )
    if epoch == 1 or epoch % PRINT_EVERY == 0 or epoch == JOINT_EPOCHS:
        status = "达标" if metrics["hs"] < HS_TARGET else "未达标"
        print(
            f"Epoch {epoch:4d} | L_joint={metrics['loss']:+.8f} | "
            f"C_HS={metrics['hs']:.4e} ({status}) | "
            f"F_var={metrics['fidelity']:.8f} | "
            f"QFI={metrics['qfi']:.6f} | "
            f"Abs QFI error={metrics['qfi_abs_error']:.6f}"
        )

elapsed = time.time() - start

# 不用精确 QFI / 精确保真度选择训练结果，仅用于独立验证。
# 输出始终取自“联合训练轨迹”，而非单独冻结参数训练后的VFE结果。
if best_feasible is not None:
    selected = best_feasible
    selected_reason = "HS 达标的最小联合损失检查点"
else:
    selected = best_hs
    selected_reason = "未找到 HS 达标点，使用 HS 最小的联合训练检查点"
    print("\n⚠️ WARNING: 训练过程中 C_HS 从未低于 HS_TARGET；QFI 仅供诊断，不能声称纯化达标。")

theta_final = selected["theta"]
phi_final = selected["phi"]
final_metrics = training_metrics(theta_final, phi_final)
final_diag = prepared_state_diagnostics(theta_final)

# ============================================================
# 5. 输出训练数据（真实QFI只用于检验，不参与参数更新）
# ============================================================
with HISTORY_CSV_PATH.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
    writer.writeheader()
    writer.writerows(history)

with CHECKPOINT_CSV_PATH.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=list(checkpoint_rows[0].keys()))
    writer.writeheader()
    writer.writerows(checkpoint_rows)

# ============================================================
# 6. 图1：当前训练轮QFI（不是best-so-far），并显示精确参考值
# ============================================================
plt.figure(figsize=(6.2, 3.8))
plt.plot([r["iteration"] for r in history],
         [r["current_variational_qfi"] for r in history],
         linewidth=1.25, label="Variational QFI (joint training)")
plt.axhline(QFI_EXACT, linestyle="--", linewidth=1.2, label="Exact QFI")
plt.axvline(selected["iteration"], linestyle=":", linewidth=0.9,
            label=f"Selected epoch = {selected['iteration']}")
plt.xlabel("Iteration", fontsize=13)
plt.ylabel("QFI", fontsize=13)
plt.xlim(0, PLOT_X_MAX)
plt.ylim(bottom=PLOT_Y_MIN, top=PLOT_Y_MAX)
plt.grid(alpha=0.25, linewidth=0.5)
plt.legend(title=f"Purity = {TARGET_PURITY:.4f}", fontsize=9, title_fontsize=9)
plt.tight_layout()
plt.savefig(QFI_PDF_PATH, bbox_inches="tight")
plt.close()

# 图2：分别绘制独立子图以避免不同单位混用
fig, axes = plt.subplots(3, 1, figsize=(7.0, 8.4), sharex=True)
steps = [r["iteration"] for r in history]
axes[0].plot(steps, [r["C_HS"] for r in history], linewidth=1.1)
axes[0].axhline(HS_TARGET, linestyle="--", linewidth=1.0, label="HS threshold")
axes[0].set_ylabel(r"$C_{\mathrm{HS}}$")
axes[0].set_yscale("log")
axes[0].legend(fontsize=8)
axes[1].plot(steps, [r["joint_loss"] for r in history], linewidth=1.1)
axes[1].set_ylabel(r"$\mathcal{L}_{\mathrm{joint}}$")
axes[2].plot(steps, [r["qfi_absolute_error"] for r in history], linewidth=1.1)
axes[2].set_ylabel("Absolute QFI error")
axes[2].set_xlabel("Joint optimization iteration")
for ax in axes:
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.axvline(selected["iteration"], linestyle=":", linewidth=0.8)
fig.tight_layout()
fig.savefig(DIAGNOSTIC_PDF_PATH, bbox_inches="tight")
plt.close(fig)

# ============================================================
# 7. 仅直接输出联合优化获得的结果；不运行独立VFE阶段
# ============================================================
print("\n================ 联合优化最终结果 ================")
print(f"联合训练耗时                 : {elapsed:.2f} s")
print(f"联合损失权重 lambda, eta     : {LAMBDA}, {ETA}")
print(f"HEA 固定层数 L / 惩罚 D      : {L} / {D}")
print(f"选中检查点                   : {selected['iteration']} ({selected_reason})")
print(f"最终完整 HS 误差             : {final_metrics['hs']:.8e}")
print(f"最终联合损失                 : {final_metrics['loss']:.8f}")
print(f"联合优化的变分根保真度       : {final_metrics['fidelity']:.8f}")
print(f"目标态精确根保真度           : {FIDELITY_EXACT:.8f}")
print(f"目标态严格精确 QFI           : {QFI_EXACT:.8f}")
print(f"目标态精确有限差分 QFI       : {QFI_DELTA_EXACT:.8f}")
print(f"联合优化直接得到的 QFI       : {final_metrics['qfi']:.8f}")
print(f"QFI 绝对误差                 : {final_metrics['qfi_abs_error']:.8e}")
if QFI_EXACT > 1e-12:
    print(f"QFI 相对误差                 : {100*final_metrics['qfi_abs_error']/QFI_EXACT:.6f}%")
print(f"训练态严格精确 QFI           : {final_diag['qfi_prepared_exact']:.8f}")
print(f"训练态精确有限差分 QFI       : {final_diag['qfi_prepared_delta_exact']:.8f}")
print(f"训练态 QFI 与目标态 QFI 差    : {final_diag['state_qfi_error']:.8e}")
print(f"QFI 收敛 PDF                 : {QFI_PDF_PATH}")
print(f"损失诊断 PDF                 : {DIAGNOSTIC_PDF_PATH}")
print(f"联合训练 CSV                 : {HISTORY_CSV_PATH}")
print(f"检查点诊断 CSV               : {CHECKPOINT_CSV_PATH}")

if final_metrics["hs"] >= HS_TARGET:
    print("\n⚠️ 纯化精度未达标；不应将当前QFI视为对原始目标态的高精度估计。")
else:
    print("\n✓ 选中检查点满足HS阈值；请同时检查QFI误差、有限步长误差和VFE收敛情况。")
