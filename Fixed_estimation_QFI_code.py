import pennylane as qml
from pennylane import numpy as np
import scipy.linalg
import time
import csv
import matplotlib.pyplot as plt

# ==========================================
# 0. 全局超参数与系统设定
# ==========================================
np.random.seed(42)

num_qubits_A = 4  # 目标系统比特数
num_qubits_R = 4  # 辅助系统比特数
total_qubits = num_qubits_A + num_qubits_R

L = 12  # VQSL 的纯化线路深度
ITR_VQSL = 600  # 纯化最大迭代次数
LR_VQSL = 0.1  # 纯化初始学习率

ITR_VFE = 600  # VFE 规范对齐迭代次数
LR_VFE = 0.1  # VFE 初始学习率
num_restarts = 4  # 并发搜索分队数量

# --- QFI 收敛记录与绘图 ---
QFI_PDF_PATH = "80vqsl_vfe_exact_qfi_convergence.pdf"
QFI_CSV_PATH = "80vqsl_vfe_exact_qfi_convergence.csv"

# 论文图显示范围：只看前 200 轮，QFI 范围 0~16
PLOT_X_MAX = 600
PLOT_Y_MIN = 0
PLOT_Y_MAX = 64

# 开启反向传播 (backprop) 极速模式
dev = qml.device("default.qubit", wires=total_qubits)

# ==========================================
# 1. 物理态制备 (仅生成初态 rho，经典推导 rho_1 用于验证)
# ==========================================
print(">>> [阶段 1/3] 生成 4 比特可控纯度初始态 rho 及演化算符 U_x...")

dim = 2 ** num_qubits_A
desired_purity = 0.8

min_purity = 1.0 / dim
if desired_purity < min_purity:
    raise ValueError(f"4比特系统的纯度下限是 {min_purity}，不能低于此值！")

# 1. 生成初始态 rho
# rho = p |psi_rand><psi_rand| + (1-p) I/d
# 其中 p 由 desired_purity 反推，使得 Tr(rho^2)=desired_purity
mix_p = np.sqrt((dim * desired_purity - 1) / (dim - 1))

psi_rand = np.random.randn(dim) + 1j * np.random.randn(dim)
psi_rand = psi_rand / np.linalg.norm(psi_rand)
rho_pure = np.outer(psi_rand, psi_rand.conj())

rho_maximally_mixed = np.eye(dim) / dim
rho = mix_p * rho_pure + (1 - mix_p) * rho_maximally_mixed

# 2. 构造哈密顿量 H_1 = 1/2 sum_i Z_i
Z = np.array([[1, 0], [0, -1]])
I = np.eye(2)
H1 = np.zeros((dim, dim), dtype=complex)
for i in range(num_qubits_A):
    op = np.eye(1)
    for j in range(num_qubits_A):
        op = np.kron(op, Z) if i == j else np.kron(op, I)
    H1 += 0.5 * op

# 3. 提取演化算符 U_x
x_time = 0.1
delta_theta = x_time
U_x = scipy.linalg.expm(-1j * x_time * H1)


def uhlmann_fidelity_exact(rho_a, rho_b):
    """
    计算标准 Uhlmann fidelity:
        F(rho_a, rho_b) = Tr sqrt(sqrt(rho_a) rho_b sqrt(rho_a))

    注意这里采用的是未平方的 fidelity，与
        I_delta = 8 * (1 - F) / delta^2
    中的 F 保持一致。
    """
    sqrt_a = scipy.linalg.sqrtm(rho_a)
    temp = sqrt_a @ rho_b @ sqrt_a
    temp = (temp + temp.conj().T) / 2.0
    fid = np.real(np.trace(scipy.linalg.sqrtm(temp)))
    return float(np.clip(fid, 0.0, 1.0))


def qfi_delta_from_fidelity(fid, delta):
    """
    有限差分/截断 QFI:
        I_delta(theta; rho_theta) = 8 * (1 - F(rho_theta, rho_{theta+delta})) / delta^2
    """
    fid = float(np.real(fid))
    fid = float(np.clip(fid, 0.0, 1.0))
    return 8.0 * (1.0 - fid) / (delta ** 2)


def exact_qfi_unitary(rho_mat, H_mat, eps=1e-12):
    """
    精确计算酉参数化混合态的 SLD-QFI:

        rho_theta = exp(-i theta H) rho exp(i theta H)

        F_Q = 2 * sum_{i,j}
              (lambda_i - lambda_j)^2 / (lambda_i + lambda_j)
              * |<i|H|j>|^2

    其中 rho = sum_i lambda_i |i><i|。
    """
    # 数值对称化，避免微小非厄米误差影响本征分解
    rho_h = (rho_mat + rho_mat.conj().T) / 2.0

    eigvals, eigvecs = np.linalg.eigh(rho_h)
    H_eig = eigvecs.conj().T @ H_mat @ eigvecs

    qfi = 0.0
    for i in range(len(eigvals)):
        for j in range(len(eigvals)):
            denom = eigvals[i] + eigvals[j]
            if denom > eps:
                coeff = 2.0 * (eigvals[i] - eigvals[j]) ** 2 / denom
                qfi += coeff * np.abs(H_eig[i, j]) ** 2

    return float(np.real(qfi))


# 4. 仅在经典层面计算 rho_1，用于最后比对算法精度
rho_1 = U_x @ rho @ U_x.conj().T
exact_fidelity = uhlmann_fidelity_exact(rho, rho_1)

# 严格精确 QFI：由谱分解公式计算，不依赖 x_time
exact_qfi = exact_qfi_unitary(rho, H1)

# 精确有限差分 QFI：由精确 Uhlmann fidelity 计算，依赖 x_time，仅作为诊断
exact_qfi_delta = qfi_delta_from_fidelity(exact_fidelity, delta_theta)

actual_purity = np.real(np.trace(rho @ rho))
print(f"设定系统: {num_qubits_A}Q (系统) + {num_qubits_R}Q (辅助) | 满秩 Rank = 16")
print(f"目标态类型: random pure state + maximally mixed state")
print(f"depolarizing 权重 mix_p: {mix_p:.8f}")
print(f"目标纯度: {desired_purity:.6f} | 实际纯度: {actual_purity:.6f}")
print(f"演化时间 x_time / delta_theta = {delta_theta}")
print(f"理论精确保真度 (Uhlmann 公式): {exact_fidelity:.8f}")
print(f"严格精确 QFI F_Q: {exact_qfi:.8f}")
print(f"精确有限差分 QFI I_delta，仅作诊断: {exact_qfi_delta:.8f}")
print(f"|F_Q - I_delta|: {abs(exact_qfi - exact_qfi_delta):.8e}")


# ==========================================
# 2. VQSL: 变分量子态学习 (仅需纯化一个态！)
# ==========================================
def ansatz_VQSL(params, wires):
    """纯化架构：U3(Rot) 门 + 环形 CNOT"""
    for layer in range(L):
        for i, w in enumerate(wires):
            qml.Rot(params[layer, i, 0], params[layer, i, 1], params[layer, i, 2], wires=w)
        for i in range(len(wires)):
            qml.CNOT(wires=[wires[i], wires[(i + 1) % len(wires)]])


@qml.qnode(dev, interface="autograd", diff_method="backprop")
def get_reduced_dm(params):
    ansatz_VQSL(params, range(total_qubits))
    return qml.density_matrix(wires=range(num_qubits_A))


def train_purification(target_rho, state_name):
    print(f"\n>>> [阶段 2/3] 开始训练纯化态: {state_name}")

    def vqsl_cost(params):
        chi_A = get_reduced_dm(params)
        pur = np.real(np.trace(chi_A @ chi_A))
        over = np.real(np.trace(chi_A @ target_rho))
        return pur - 2.0 * over

    target_purity_val = np.real(np.trace(target_rho @ target_rho))

    max_restarts = 1
    best_params = None
    best_hs = np.inf

    for attempt in range(max_restarts):
        params = np.random.normal(0, 0.05, size=(L, total_qubits, 3), requires_grad=True)
        opt = qml.AdamOptimizer(stepsize=LR_VQSL)

        for epoch in range(ITR_VQSL):
            if epoch == int(ITR_VQSL * 0.6):
                opt.stepsize = 0.05
            if epoch == int(ITR_VQSL * 0.8):
                opt.stepsize = 0.01

            params, cost = opt.step_and_cost(vqsl_cost, params)
            hs_dist = cost + target_purity_val

            if hs_dist < best_hs:
                best_hs = float(hs_dist)
                best_params = params

            if hs_dist < 1e-5:
                chi_A = get_reduced_dm(params)
                current_over = np.real(np.trace(chi_A @ target_rho))
                current_pur = np.real(np.trace(chi_A @ chi_A))
                print(f"  🌟 {state_name} 在尝试 {attempt + 1} 达标！(Epoch: {epoch + 1})")
                print(f"      HS误差: {hs_dist:.7f} | 重叠度: {current_over:.6f} | 纯度: {current_pur:.6f}")
                return params

            if (epoch + 1) % 50 == 0 or epoch == 0:
                chi_A = get_reduced_dm(params)
                current_over = np.real(np.trace(chi_A @ target_rho))
                current_pur = np.real(np.trace(chi_A @ chi_A))
                print(
                    f"    尝试 {attempt + 1} | Epoch {epoch + 1:>3} | "
                    f"HS 误差: {hs_dist:.7f} | 重叠度: {current_over:.6f} | 纯度: {current_pur:.6f}"
                )

        print(f"  ⚠️ 尝试 {attempt + 1} 未能达到目标精度 (最终HS={hs_dist:.7f})，重新初始化...")

    print(f"✅ {state_name} 纯化训练结束！最佳 HS 误差: {best_hs:.7f}")
    return best_params


# 只对 rho 进行纯化，无需再纯化 rho_1
params_rho = train_purification(rho, "rho (初始态)")


# ==========================================
# 2.5 训练态 chi_A 的诊断
# ==========================================
chi_A = get_reduced_dm(params_rho)
chi_A = np.array(chi_A, dtype=complex)
chi_A = (chi_A + chi_A.conj().T) / 2.0
chi_A = chi_A / np.trace(chi_A)

chi_A_1 = U_x @ chi_A @ U_x.conj().T
exact_fidelity_chi = uhlmann_fidelity_exact(chi_A, chi_A_1)
exact_qfi_chi = exact_qfi_unitary(chi_A, H1)
exact_qfi_delta_chi = qfi_delta_from_fidelity(exact_fidelity_chi, delta_theta)
hs_chi_rho = np.real(np.trace((chi_A - rho) @ (chi_A - rho)))

print("\n================ VQSL 训练态诊断 ================")
print(f"HS(chi_A, rho)                  : {hs_chi_rho:.8e}")
print(f"目标态 rho 的精确保真度          : {exact_fidelity:.8f}")
print(f"训练态 chi_A 的精确保真度        : {exact_fidelity_chi:.8f}")
print(f"目标态 rho 的严格精确 QFI        : {exact_qfi:.8f}")
print(f"训练态 chi_A 的严格精确 QFI      : {exact_qfi_chi:.8f}")
print(f"训练态 chi_A 的有限差分 QFI      : {exact_qfi_delta_chi:.8f}")


# ==========================================
# 3. VFE: 变分保真度估计 (直接演化纯化态并求重叠度)
# ==========================================
print(f"\n>>> [阶段 3/3] 启动 VFE 辅助系统规范对齐 (并发分队: {num_restarts})...")

wires_R = list(range(num_qubits_A, total_qubits))
shape_VFE = qml.StronglyEntanglingLayers.shape(n_layers=8, n_wires=num_qubits_R)


def ansatz_VFE(params):
    qml.StronglyEntanglingLayers(params, wires=wires_R)


@qml.qnode(dev, interface="autograd", diff_method="backprop")
def compute_uncompute_circuit(p_rho, params_VFE):
    # 1. 初始制备纯化态 |\psi_rho>
    ansatz_VQSL(p_rho, range(total_qubits))

    # 2. 对目标系统施加物理演化 U_x
    qml.QubitUnitary(U_x, wires=range(num_qubits_A))

    # 3. 对辅助系统施加规范变换 V_R 进行 Uhlmann 相位对齐
    ansatz_VFE(params_VFE)

    # 4. 逆向解码至初始纯化态，compute-uncompute 求重叠度
    qml.adjoint(ansatz_VQSL)(p_rho, range(total_qubits))

    return qml.probs(wires=range(total_qubits))


def vfe_fidelity(params_VFE):
    probs = compute_uncompute_circuit(params_rho, params_VFE)
    fidelity_estimate = np.sqrt(probs[0] + 1e-12)
    return fidelity_estimate


def vfe_cost(params_VFE):
    return -vfe_fidelity(params_VFE)


best_vqa_fidelity = 0.0
best_vfe_params = None
start_time = time.time()

# 只记录“最佳 restart”的 current QFI 收敛曲线，不记录 best-so-far 曲线。
# 最佳 restart 的判据：该 restart 内达到的最高 VFE fidelity 最大。
best_restart_id = None
best_restart_final_fid = -np.inf
best_restart_iterations = None
best_restart_fidelities = None
best_restart_qfi_values = None

for attempt in range(num_restarts):
    print(f"\n  --- 探索分队 {attempt + 1}/{num_restarts} 启动 ---")

    params_VFE = np.random.normal(0, 0.05, size=shape_VFE, requires_grad=True)
    opt_vfe = qml.AdamOptimizer(stepsize=LR_VFE)

    init_fid = float(vfe_fidelity(params_VFE))
    current_best_fid = init_fid
    current_best_params = params_VFE

    restart_iterations = [0]
    restart_fidelities = [init_fid]
    restart_qfi_values = [qfi_delta_from_fidelity(init_fid, delta_theta)]

    for epoch in range(ITR_VFE):
        if epoch == int(ITR_VFE * 0.5):
            opt_vfe.stepsize = 0.05
        if epoch == int(ITR_VFE * 0.8):
            opt_vfe.stepsize = 0.01

        params_VFE, cost = opt_vfe.step_and_cost(vfe_cost, params_VFE)
        current_fid = float(-cost)

        # 用 best fidelity 选择最终最佳 restart
        if current_fid > current_best_fid:
            current_best_fid = current_fid
            current_best_params = params_VFE

        # 记录当前 iteration 的有限差分 QFI
        restart_iterations.append(epoch + 1)
        restart_fidelities.append(current_fid)
        restart_qfi_values.append(qfi_delta_from_fidelity(current_fid, delta_theta))

        if (epoch + 1) % 50 == 0 or epoch == 0:
            current_qfi = qfi_delta_from_fidelity(current_fid, delta_theta)
            print(
                f"    Epoch {epoch + 1:>3} | 当前 F: {current_fid:.8f} | "
                f"当前有限差分 QFI: {current_qfi:.8f} | 当前队最高 F: {current_best_fid:.8f}"
            )

    print(f"  Restart {attempt + 1}/{num_restarts} | best F={current_best_fid:.8f}")

    if current_best_fid > best_restart_final_fid:
        best_restart_final_fid = current_best_fid
        best_restart_id = attempt + 1
        best_restart_iterations = restart_iterations.copy()
        best_restart_fidelities = restart_fidelities.copy()
        best_restart_qfi_values = restart_qfi_values.copy()

    if current_best_fid > best_vqa_fidelity:
        best_vqa_fidelity = current_best_fid
        best_vfe_params = current_best_params
        print(f"    🌟 本队创造全局新纪录: {best_vqa_fidelity:.8f}")

print(f"\n🎯 规范对齐结束 (耗时 {time.time() - start_time:.2f} 秒)")


# ==========================================
# 4. 结论、保存数据与绘图
# ==========================================
variational_qfi_delta = qfi_delta_from_fidelity(best_vqa_fidelity, delta_theta)
error_rate = abs(exact_fidelity - best_vqa_fidelity) / exact_fidelity * 100
qfi_abs_error = abs(exact_qfi - variational_qfi_delta)
qfi_relative_error = qfi_abs_error / exact_qfi * 100 if exact_qfi > 1e-12 else 0.0

# 保存最佳 restart 的 current QFI 收敛数据
with open(QFI_CSV_PATH, "w", newline="", encoding="utf-8") as f_csv:
    writer = csv.writer(f_csv)
    writer.writerow([
        "iteration",
        "current_variational_fidelity",
        "current_variational_finite_difference_qfi",
        "exact_qfi_spectral_formula",
        "target_purity",
        "best_restart_id",
        "note",
    ])
    for it, f_val, qfi_val in zip(best_restart_iterations, best_restart_fidelities, best_restart_qfi_values):
        writer.writerow([
            it,
            f_val,
            qfi_val,
            exact_qfi,
            actual_purity,
            best_restart_id,
            "current value, not best-so-far",
        ])

# 绘制 QFI 收敛图：PRL/APS 单栏图风格
# 图中只保留 Variational QFI 与 Exact QFI 两条线。

# PRL/APS 双栏排版中，单栏图宽度通常约为 8.6 cm ≈ 3.38 inch
FIG_WIDTH = 3.38
FIG_HEIGHT = 2.35

AXIS_LABEL_SIZE = 12       # 横纵坐标标题字体大小
TICK_LABEL_SIZE = 12       # 坐标轴刻度字体大小
LEGEND_FONT_SIZE = 10      # 图例字体大小
LEGEND_TITLE_SIZE = 10     # 图例标题字体大小

LINE_WIDTH = 1.2           # 实线粗细
DASH_LINE_WIDTH = 1.0      # 虚线粗细
GRID_LINE_WIDTH = 0.4      # 网格线粗细

plt.figure(figsize=(FIG_WIDTH, FIG_HEIGHT))

plt.plot(
    best_restart_iterations,
    best_restart_qfi_values,
    linewidth=LINE_WIDTH,
    label="Variational QFI"
)

plt.axhline(
    exact_qfi,
    linestyle="--",
    linewidth=DASH_LINE_WIDTH,
    label="Exact QFI"
)

plt.xlabel("Iteration", fontsize=AXIS_LABEL_SIZE)
plt.ylabel("QFI", fontsize=AXIS_LABEL_SIZE)

plt.xticks(fontsize=TICK_LABEL_SIZE)
plt.yticks(fontsize=TICK_LABEL_SIZE)

plt.xlim(0, PLOT_X_MAX)
plt.ylim(PLOT_Y_MIN, PLOT_Y_MAX)

plt.grid(True, alpha=0.25, linewidth=GRID_LINE_WIDTH)

plt.legend(
    title=rf"Purity = {actual_purity:.4f}",
    fontsize=LEGEND_FONT_SIZE,
    title_fontsize=LEGEND_TITLE_SIZE,
    frameon=True,
    handlelength=1.8,
    borderpad=0.35,
    labelspacing=0.3
)

plt.tight_layout(pad=0.2)
plt.savefig(QFI_PDF_PATH, bbox_inches="tight")
plt.close()

print("\n================ 终极物理验证 ================")
print(f"1. 纯代数精确解 (Uhlmann)          : {exact_fidelity:.8f}")
print(f"2. 变分对齐结果 (VFE 算法)         : {best_vqa_fidelity:.8f}")
print(f"3. 保真度相对误差率                : {error_rate:.6f}%")
print(f"4. 严格精确 QFI F_Q                : {exact_qfi:.8f}")
print(f"5. 精确有限差分 QFI I_delta 诊断   : {exact_qfi_delta:.8f}")
print(f"6. 变分有限差分 QFI I_delta        : {variational_qfi_delta:.8f}")
print(f"7. QFI 绝对误差 |F_Q - I_delta_var|: {qfi_abs_error:.8e}")
print(f"8. QFI 相对误差                    : {qfi_relative_error:.6f}%")
print(f"9. 最佳 restart 编号               : {best_restart_id}")
print(f"10. QFI 收敛图已保存               : {QFI_PDF_PATH}")
print(f"11. QFI 收敛数据已保存             : {QFI_CSV_PATH}")
print(f"12. QFI 曲线类型                   : VFE alignment current finite-difference QFI from iteration=0")

if error_rate < 1.0:
    print("\n🚀 算法结果较好：VFE 规范对齐接近 Uhlmann 保真度。")
else:
    print("\n⚠️ 若误差依然稍大，优先检查 VQSL 纯化精度 HS(chi_A,rho)，再增加 L、ITR_VQSL 或 num_restarts。")
