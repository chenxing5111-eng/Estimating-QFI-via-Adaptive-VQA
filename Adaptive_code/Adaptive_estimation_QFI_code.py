import pennylane as qml
from pennylane import numpy as np
import scipy.linalg
import time
import csv
import matplotlib.pyplot as plt

# ============================================================
# 0. 全局超参数与系统设定
# ============================================================
np.random.seed(42)

num_qubits_A = 4                 # 目标系统 A 的比特数
num_qubits_R = 4                 # 辅助系统 R 的比特数
total_qubits = num_qubits_A + num_qubits_R

# --- ADAPT 结构生长超参数 ---
MAX_LAYERS = 10                  # 自适应最多添加多少个线路块
TOPK_CANDIDATES = 6              # 每轮只对联合梯度排名前 K 的候选块做真实训练
INITIAL_PARAM_VAL = 0.001
OPT_EPOCHS = 250                 # 每个候选块的联合损失训练轮数
FINAL_JOINT_EPOCHS = 350         # 最后对已选结构做一次联合微调
LR_OPT = 0.01

# --- 联合损失权重：以 HS 最小化为主，加一点 VFE 弱引导 ---
# 核心损失：
#   L_joint = L_HS(rho) - lambda_weak * F_VFE + eta_depth * depth
# 其中 lambda_weak 很小，只起“规范引导”作用，避免纯化态只会降 HS、却对后续 VFE 不友好。
LAMBDA_VFE_WEAK = 0.05          # VFE 弱引导权重，建议 0.001 ~ 0.01 之间试
ETA_DEPTH = 1e-4                 # 深度正则，防止为了微小收益无限加深
ACCEPT_TOL = 1e-7

# --- HS 诊断阈值 ---
# 这里只作为日志和最终判断使用，不再用于强制切换到大 VFE 权重。
HS_TARGET = 1e-3
HS_GUARD_REL_INCREASE = 0.10      # 兼容保留：当前版本默认不调用 HS cap
HS_GUARD_ABS_INCREASE = 1e-4      # 兼容保留：当前版本默认不调用 HS cap

# --- 兼容 optimize_joint 的可行性检查参数 ---
# 本版本默认不启用 HS cap；保留这些函数/参数是为了方便后续继续扩展。
HS_PENALTY_MU = 1e4
HS_FEAS_TOL = 1e-10
FEAS_CHECK_EVERY = 10             # optimize_joint 中每隔多少步记录一次可行最优

# --- VFE 辅助系统对齐超参数 ---
VFE_LAYERS = 8
ITR_VFE_FINAL = 100
LR_VFE = 0.01
NUM_RESTARTS = 4

# --- QFI 收敛记录与绘图 ---
# 这里的 delta_theta 对应 rho_theta 与 rho_{theta+delta} 之间的参数偏移。
# 在本代码中 rho_theta = rho, rho_{theta+delta} = U_x rho U_x^dagger，因此 delta_theta = x_time。
QFI_PDF_PATH = "85final_selected_circuit_three_stage_qfi_pdf_style.pdf"
QFI_CSV_PATH = "85final_selected_circuit_three_stage_qfi_pdf_style.csv"

# 论文图显示范围：按照固定线路版本的画图格式
# 横轴显示 0~800，纵轴显示 QFI = 0~60，格式与参考 PDF 图保持一致。
PLOT_X_MAX = 600
PLOT_Y_MIN = 0
PLOT_Y_MAX = 64

# 论文图默认画 best-so-far QFI，使曲线更像收敛图。
# 如果想看真实逐步优化轨迹，可改成 "current_qfi"。
PLOT_SERIES = "best_so_far_qfi"

# --- 设备 ---
dev = qml.device("default.qubit", wires=total_qubits)
wires_A = list(range(num_qubits_A))
wires_R = list(range(num_qubits_A, total_qubits))

# ============================================================
# 1. 生成 rho 与 rho_1 = U_x rho U_x^dagger
# ============================================================
print(">>> [阶段 1/4] 生成目标混合态 rho 及演化算符 U_x...")

dim = 2 ** num_qubits_A
desired_purity = 0.75
min_purity = 1.0 / dim
if desired_purity < min_purity:
    raise ValueError(f"{num_qubits_A} 比特系统的纯度下限是 {min_purity}，不能低于此值。")

# ------------------------------------------------------------
# 目标态生成：随机纯态 + 最大混合态
#
# rho = p |psi_rand><psi_rand| + (1-p) I/d
# 其中 p 由 desired_purity 反推得到，使得 Tr(rho^2)=desired_purity。
# ------------------------------------------------------------

mix_p = np.sqrt((dim * desired_purity - 1) / (dim - 1))
psi_rand = np.random.randn(dim) + 1j * np.random.randn(dim)
psi_rand = psi_rand / np.linalg.norm(psi_rand)
rho_pure = np.outer(psi_rand, psi_rand.conj())
rho_maximally_mixed = np.eye(dim) / dim
rho = mix_p * rho_pure + (1.0 - mix_p) * rho_maximally_mixed

# 哈密顿量 H1 = 1/2 sum_i Z_i
Z = np.array([[1, 0], [0, -1]])
I = np.eye(2)
H1 = np.zeros((dim, dim), dtype=complex)
for i in range(num_qubits_A):
    op = np.eye(1)
    for j in range(num_qubits_A):
        op = np.kron(op, Z) if i == j else np.kron(op, I)
    H1 += 0.5 * op

x_time = 0.1
U_x = scipy.linalg.expm(-1j * x_time * H1)
rho_1 = U_x @ rho @ U_x.conj().T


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
    有限差分 QFI 估计:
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
    该值不依赖有限差分步长 delta_theta，用作图中的 Exact QFI 水平线。
    """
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


# Uhlmann 精确值只用于最后验证，不参与训练。
delta_theta = x_time
exact_fidelity = uhlmann_fidelity_exact(rho, rho_1)

# 严格精确 QFI：由谱分解公式计算，不依赖 x_time。
# 同时保留 exact_qfi_delta，作为有限差分公式的精确诊断值。
exact_qfi = exact_qfi_unitary(rho, H1)
exact_qfi_delta = qfi_delta_from_fidelity(exact_fidelity, delta_theta)

target_purity_rho = np.real(np.trace(rho @ rho))

print(f"系统规模: A={num_qubits_A} qubits, R={num_qubits_R} qubits, total={total_qubits} qubits")
print("目标态类型: random pure state + maximally mixed state")
print(f"depolarizing 权重 mix_p: {mix_p:.8f}")
print(f"目标纯度 Tr(rho^2): {target_purity_rho:.8f}")
print(f"演化时间 x_time / delta_theta: {delta_theta}")
print(f"Uhlmann 精确保真度，仅作最终验证: {exact_fidelity:.8f}")
print(f"严格精确 QFI F_Q，仅作最终验证: {exact_qfi:.8f}")
print(f"精确有限差分 QFI I_delta，仅作诊断: {exact_qfi_delta:.8f}")
print(f"|F_Q - I_delta|: {abs(exact_qfi - exact_qfi_delta):.8e}")


# ============================================================
# 2. 候选线路块门池：23 个 8 比特候选结构
#    包括 Circuit 1-19 + Synthetic 1-4
# ============================================================

PARAM_GATES = {"RX", "RY", "RZ", "CRX", "CRZ"}


def count_params(spec):
    """
    统计一个模板中的可训练参数数量。
    RX, RY, RZ, CRX, CRZ 都是参数门；
    H, CNOT, CZ 不含参数。
    """
    return sum(1 for op in spec if op[0] in PARAM_GATES)


def add_rot_layer(spec, gate_name, qubits=None):
    """在指定 qubits 上添加一层单旋转门。"""
    if qubits is None:
        qubits = range(total_qubits)
    for q in qubits:
        spec.append((gate_name, q))


def add_two_rot_layer(spec, gate1, gate2, qubits=None):
    """在指定 qubits 上添加 gate1 + gate2 两层旋转门。"""
    if qubits is None:
        qubits = range(total_qubits)
    for q in qubits:
        spec.append((gate1, q))
        spec.append((gate2, q))


def add_alternating_rot_layer(spec, gate_even, gate_odd, qubits=None):
    """
    交替旋转层。
    偶数编号 qubit: gate_even
    奇数编号 qubit: gate_odd
    """
    if qubits is None:
        qubits = range(total_qubits)
    for q in qubits:
        if q % 2 == 0:
            spec.append((gate_even, q))
        else:
            spec.append((gate_odd, q))


def add_edges(spec, gate_name, edges):
    """
    添加双比特门。
    对 CNOT / CRX / CRZ，edges 中每个元素为 (control, target)。
    对 CZ，虽然 CZ 对称，这里仍写成 (q1, q2)。
    """
    for c, t in edges:
        spec.append((gate_name, c, t))


def internal_qubits(n):
    """去掉最上和最下的内部 qubits。"""
    return list(range(1, n - 1))


# ------------------------------------------------------------
# 文献图中常用连接模式
# ------------------------------------------------------------

def reverse_linear_edges(n):
    """
    Circuit 2/3/4 的相邻反向链。

    4 比特图：
        q3 -> q2, q2 -> q1, q1 -> q0
    8 比特推广：
        q7 -> q6, q6 -> q5, ..., q1 -> q0
    """
    return [(i, i - 1) for i in range(n - 1, 0, -1)]


def reverse_even_edges(n):
    """
    偶数 brickwork 边。

    4 比特图：
        q1 -> q0, q3 -> q2
    8 比特推广：
        q1 -> q0, q3 -> q2, q5 -> q4, q7 -> q6
    """
    return [(i + 1, i) for i in range(0, n - 1, 2)]


def reverse_odd_edges(n):
    """
    奇数 brickwork 边。

    4 比特图：
        q2 -> q1
    8 比特推广：
        q2 -> q1, q4 -> q3, q6 -> q5
    """
    return [(i + 1, i) for i in range(1, n - 1, 2)]


def even_cz_edges(n):
    """
    偶数 CZ 边。

    4 比特图：
        (q0,q1), (q2,q3)
    8 比特推广：
        (q0,q1), (q2,q3), (q4,q5), (q6,q7)
    """
    return [(i, i + 1) for i in range(0, n - 1, 2)]


def odd_cz_edges(n):
    """
    奇数 CZ 边。

    4 比特图：
        (q1,q2)
    8 比特推广：
        (q1,q2), (q3,q4), (q5,q6)
    """
    return [(i, i + 1) for i in range(1, n - 1, 2)]


def circular_cz_edges_for_circuit10(n):
    """
    Circuit 10 的环形 CZ。

    4 比特图：
        (q2,q3), (q1,q2), (q0,q1), (q0,q3)

    8 比特推广：
        (q6,q7), (q5,q6), ..., (q0,q1), (q0,q7)
    """
    edges = [(i, i + 1) for i in range(n - 2, -1, -1)]
    edges.append((0, n - 1))
    return edges


def circular_control_block_1_edges(n):
    """
    Circuit 13/14/15/18/19 的第一组环形有向受控门。

    4 比特图：
        q3 -> q0
        q2 -> q3
        q1 -> q2
        q0 -> q1

    8 比特推广：
        q7 -> q0
        q6 -> q7
        q5 -> q6
        ...
        q0 -> q1
    """
    return [(n - 1, 0)] + [(i - 1, i) for i in range(n - 1, 0, -1)]


def circular_control_block_2_edges(n):
    """
    Circuit 13/14/15 的第二组环形有向受控门。

    4 比特图：
        q3 -> q2
        q0 -> q3
        q1 -> q0
        q2 -> q1

    8 比特推广：
        q7 -> q6
        q0 -> q7
        q1 -> q0
        q2 -> q1
        ...
        q6 -> q5
    """
    return [(n - 1, n - 2), (0, n - 1)] + [(i + 1, i) for i in range(0, n - 2)]


def all_to_all_directed_reference_order(n):
    """
    Circuit 5 / Circuit 6 的全连接有向受控旋转层。

    这里使用所有有向 pair:
        control -> target, control != target

    4 比特时包含 12 个受控旋转；
    8 比特时包含 56 个受控旋转。
    """
    edges = []
    for c in range(n - 1, -1, -1):
        targets = list(range(n - 1, c, -1)) + list(range(c - 1, -1, -1))
        for t in targets:
            edges.append((c, t))
    return edges


# ------------------------------------------------------------
# 23 个 8 比特候选线路模板
# ------------------------------------------------------------

def build_8qubit_pqc_templates():
    n = total_qubits
    T = {}

    # ========================================================
    # Circuit 1
    # 每个 qubit: RX -> RZ
    # ========================================================
    spec = []
    add_two_rot_layer(spec, "RX", "RZ")
    T["C01"] = {
        "name": "Circuit_01_Disconnected_RxRz",
        "connectivity": "disconnected",
        "spec": spec,
    }

    # ========================================================
    # Circuit 2
    # RX/RZ 层 + 反向线性 CNOT 链
    # ========================================================
    spec = []
    add_two_rot_layer(spec, "RX", "RZ")
    add_edges(spec, "CNOT", reverse_linear_edges(n))
    T["C02"] = {
        "name": "Circuit_02_Linear_RxRz_CNOT",
        "connectivity": "linear",
        "spec": spec,
    }

    # ========================================================
    # Circuit 3
    # RX/RZ 层 + 反向线性 CRZ 链
    # ========================================================
    spec = []
    add_two_rot_layer(spec, "RX", "RZ")
    add_edges(spec, "CRZ", reverse_linear_edges(n))
    T["C03"] = {
        "name": "Circuit_03_Linear_RxRz_CRz",
        "connectivity": "linear",
        "spec": spec,
    }

    # ========================================================
    # Circuit 4
    # RX/RZ 层 + 反向线性 CRX 链
    # ========================================================
    spec = []
    add_two_rot_layer(spec, "RX", "RZ")
    add_edges(spec, "CRX", reverse_linear_edges(n))
    T["C04"] = {
        "name": "Circuit_04_Linear_RxRz_CRx",
        "connectivity": "linear",
        "spec": spec,
    }

    # ========================================================
    # Circuit 5
    # RX/RZ 层 + 全连接有向 CRZ 层 + RX/RZ 层
    # ========================================================
    spec = []
    add_two_rot_layer(spec, "RX", "RZ")
    add_edges(spec, "CRZ", all_to_all_directed_reference_order(n))
    add_two_rot_layer(spec, "RX", "RZ")
    T["C05"] = {
        "name": "Circuit_05_AllToAll_RxRz_CRz_RxRz",
        "connectivity": "all-to-all-directed",
        "spec": spec,
    }

    # ========================================================
    # Circuit 6
    # RX/RZ 层 + 全连接有向 CRX 层 + RX/RZ 层
    # ========================================================
    spec = []
    add_two_rot_layer(spec, "RX", "RZ")
    add_edges(spec, "CRX", all_to_all_directed_reference_order(n))
    add_two_rot_layer(spec, "RX", "RZ")
    T["C06"] = {
        "name": "Circuit_06_AllToAll_RxRz_CRx_RxRz",
        "connectivity": "all-to-all-directed",
        "spec": spec,
    }

    # ========================================================
    # Circuit 7
    # RX/RZ 层 + 偶数边反向 CRZ + RX/RZ 层 + 奇数边反向 CRZ
    # ========================================================
    spec = []
    add_two_rot_layer(spec, "RX", "RZ")
    add_edges(spec, "CRZ", reverse_even_edges(n))
    add_two_rot_layer(spec, "RX", "RZ")
    add_edges(spec, "CRZ", reverse_odd_edges(n))
    T["C07"] = {
        "name": "Circuit_07_RxRz_CRz_even_RxRz_CRz_odd",
        "connectivity": "linear-brickwork",
        "spec": spec,
    }

    # ========================================================
    # Circuit 8
    # RX/RZ 层 + 偶数边反向 CRX + RX/RZ 层 + 奇数边反向 CRX
    # ========================================================
    spec = []
    add_two_rot_layer(spec, "RX", "RZ")
    add_edges(spec, "CRX", reverse_even_edges(n))
    add_two_rot_layer(spec, "RX", "RZ")
    add_edges(spec, "CRX", reverse_odd_edges(n))
    T["C08"] = {
        "name": "Circuit_08_RxRz_CRx_even_RxRz_CRx_odd",
        "connectivity": "linear-brickwork",
        "spec": spec,
    }

    # ========================================================
    # Circuit 9
    # H 层 + 线性 CZ 链 + RX 层
    # ========================================================
    spec = []
    for q in range(n):
        spec.append(("H", q))
    add_edges(spec, "CZ", [(i, i + 1) for i in range(n - 2, -1, -1)])
    add_rot_layer(spec, "RX")
    T["C09"] = {
        "name": "Circuit_09_H_Linear_CZ_Rx",
        "connectivity": "linear",
        "spec": spec,
    }

    # ========================================================
    # Circuit 10
    # RY 层 + 环形 CZ + RY 层
    # ========================================================
    spec = []
    add_rot_layer(spec, "RY")
    add_edges(spec, "CZ", circular_cz_edges_for_circuit10(n))
    add_rot_layer(spec, "RY")
    T["C10"] = {
        "name": "Circuit_10_Circular_Ry_CZ_Ry",
        "connectivity": "circular",
        "spec": spec,
    }

    # ========================================================
    # Circuit 11
    # RY/RZ 层 + 偶数边反向 CNOT + 内部 RY/RZ + 奇数边反向 CNOT
    # ========================================================
    spec = []
    add_two_rot_layer(spec, "RY", "RZ")
    add_edges(spec, "CNOT", reverse_even_edges(n))
    add_two_rot_layer(spec, "RY", "RZ", qubits=internal_qubits(n))
    add_edges(spec, "CNOT", reverse_odd_edges(n))
    T["C11"] = {
        "name": "Circuit_11_RyRz_CNOT_even_InternalRyRz_CNOT_odd",
        "connectivity": "linear-brickwork",
        "spec": spec,
    }

    # ========================================================
    # Circuit 12
    # RY/RZ 层 + 偶数边 CZ + 内部 RY/RZ + 奇数边 CZ
    # ========================================================
    spec = []
    add_two_rot_layer(spec, "RY", "RZ")
    add_edges(spec, "CZ", even_cz_edges(n))
    add_two_rot_layer(spec, "RY", "RZ", qubits=internal_qubits(n))
    add_edges(spec, "CZ", odd_cz_edges(n))
    T["C12"] = {
        "name": "Circuit_12_RyRz_CZ_even_InternalRyRz_CZ_odd",
        "connectivity": "linear-brickwork",
        "spec": spec,
    }

    # ========================================================
    # Circuit 13
    # RY 层 + 环形 CRZ 第一组 + RY 层 + 环形 CRZ 第二组
    # ========================================================
    spec = []
    add_rot_layer(spec, "RY")
    add_edges(spec, "CRZ", circular_control_block_1_edges(n))
    add_rot_layer(spec, "RY")
    add_edges(spec, "CRZ", circular_control_block_2_edges(n))
    T["C13"] = {
        "name": "Circuit_13_Circular_Ry_CRz_Ry_CRz",
        "connectivity": "circular",
        "spec": spec,
    }

    # ========================================================
    # Circuit 14
    # RY 层 + 环形 CRX 第一组 + RY 层 + 环形 CRX 第二组
    # ========================================================
    spec = []
    add_rot_layer(spec, "RY")
    add_edges(spec, "CRX", circular_control_block_1_edges(n))
    add_rot_layer(spec, "RY")
    add_edges(spec, "CRX", circular_control_block_2_edges(n))
    T["C14"] = {
        "name": "Circuit_14_Circular_Ry_CRx_Ry_CRx",
        "connectivity": "circular",
        "spec": spec,
    }

    # ========================================================
    # Circuit 15
    # RY 层 + 环形 CNOT 第一组 + RY 层 + 环形 CNOT 第二组
    # ========================================================
    spec = []
    add_rot_layer(spec, "RY")
    add_edges(spec, "CNOT", circular_control_block_1_edges(n))
    add_rot_layer(spec, "RY")
    add_edges(spec, "CNOT", circular_control_block_2_edges(n))
    T["C15"] = {
        "name": "Circuit_15_Circular_Ry_CNOT_Ry_CNOT",
        "connectivity": "circular",
        "spec": spec,
    }

    # ========================================================
    # Circuit 16
    # RX/RZ 层 + 偶数边反向 CRZ + 奇数边反向 CRZ
    # ========================================================
    spec = []
    add_two_rot_layer(spec, "RX", "RZ")
    add_edges(spec, "CRZ", reverse_even_edges(n))
    add_edges(spec, "CRZ", reverse_odd_edges(n))
    T["C16"] = {
        "name": "Circuit_16_RxRz_CRz_even_CRz_odd",
        "connectivity": "linear-brickwork-light",
        "spec": spec,
    }

    # ========================================================
    # Circuit 17
    # RX/RZ 层 + 偶数边反向 CRX + 奇数边反向 CRX
    # ========================================================
    spec = []
    add_two_rot_layer(spec, "RX", "RZ")
    add_edges(spec, "CRX", reverse_even_edges(n))
    add_edges(spec, "CRX", reverse_odd_edges(n))
    T["C17"] = {
        "name": "Circuit_17_RxRz_CRx_even_CRx_odd",
        "connectivity": "linear-brickwork-light",
        "spec": spec,
    }

    # ========================================================
    # Circuit 18
    # RX/RZ 层 + 环形 CRZ 第一组
    # ========================================================
    spec = []
    add_two_rot_layer(spec, "RX", "RZ")
    add_edges(spec, "CRZ", circular_control_block_1_edges(n))
    T["C18"] = {
        "name": "Circuit_18_RxRz_Circular_CRz",
        "connectivity": "circular-light",
        "spec": spec,
    }

    # ========================================================
    # Circuit 19
    # RX/RZ 层 + 环形 CRX 第一组
    # ========================================================
    spec = []
    add_two_rot_layer(spec, "RX", "RZ")
    add_edges(spec, "CRX", circular_control_block_1_edges(n))
    T["C19"] = {
        "name": "Circuit_19_RxRz_Circular_CRx",
        "connectivity": "circular-light",
        "spec": spec,
    }

    # ========================================================
    # Synthetic 1
    # 交替 RX/RZ + 偶数边 CRZ + 交替 RZ/RX + 奇数边 CRX
    # ========================================================
    spec = []
    add_alternating_rot_layer(spec, "RX", "RZ")
    add_edges(spec, "CRZ", reverse_even_edges(n))
    add_alternating_rot_layer(spec, "RZ", "RX")
    add_edges(spec, "CRX", reverse_odd_edges(n))
    T["S01"] = {
        "name": "Synthetic_01_RxRz_CRz_RzRx_CRx",
        "connectivity": "linear-synthetic",
        "spec": spec,
    }

    # ========================================================
    # Synthetic 2
    # 交替 RX/RZ + 偶数边 CRX + 交替 RZ/RX + 奇数边 CRZ
    # ========================================================
    spec = []
    add_alternating_rot_layer(spec, "RX", "RZ")
    add_edges(spec, "CRX", reverse_even_edges(n))
    add_alternating_rot_layer(spec, "RZ", "RX")
    add_edges(spec, "CRZ", reverse_odd_edges(n))
    T["S02"] = {
        "name": "Synthetic_02_RxRz_CRx_RzRx_CRz",
        "connectivity": "linear-synthetic",
        "spec": spec,
    }

    # ========================================================
    # Synthetic 3
    # RY/RZ 全层 + CNOT 偶数边 + CZ 奇数边
    # + 内部 RY/RZ
    # + CNOT 正向偶数边 + CZ 奇数边
    # ========================================================
    spec = []
    add_two_rot_layer(spec, "RY", "RZ")
    add_edges(spec, "CNOT", reverse_even_edges(n))
    add_edges(spec, "CZ", odd_cz_edges(n))
    add_two_rot_layer(spec, "RY", "RZ", qubits=internal_qubits(n))
    add_edges(spec, "CNOT", even_cz_edges(n))
    add_edges(spec, "CZ", odd_cz_edges(n))
    T["S03"] = {
        "name": "Synthetic_03_RyRz_CNOT_CZ_InternalRyRz_CNOT_CZ",
        "connectivity": "linear-synthetic",
        "spec": spec,
    }

    # ========================================================
    # Synthetic 4
    # RY/RZ 全层 + CZ 偶数边 + CNOT 奇数边
    # + 内部 RY/RZ
    # + CZ 偶数边 + CNOT 反向奇数边
    # ========================================================
    spec = []
    add_two_rot_layer(spec, "RY", "RZ")
    add_edges(spec, "CZ", even_cz_edges(n))
    add_edges(spec, "CNOT", odd_cz_edges(n))
    add_two_rot_layer(spec, "RY", "RZ", qubits=internal_qubits(n))
    add_edges(spec, "CZ", even_cz_edges(n))
    add_edges(spec, "CNOT", reverse_odd_edges(n))
    T["S04"] = {
        "name": "Synthetic_04_RyRz_CZ_CNOT_InternalRyRz_CZ_CNOT",
        "connectivity": "linear-synthetic",
        "spec": spec,
    }

    if len(T) != 23:
        raise RuntimeError(f"候选模板数量应为 23，但当前为 {len(T)}")

    return T


def build_gate_pool():
    templates = build_8qubit_pqc_templates()
    pool = []
    for tid, info in templates.items():
        pool.append({
            "type": "PQC_TEMPLATE",
            "template_id": tid,
            "name": info["name"],
            "connectivity": info["connectivity"],
            "spec": info["spec"],
            "num_params": count_params(info["spec"]),
        })
    return pool


gate_pool = build_gate_pool()
print(f">>> 已加载 8 比特候选线路模板数量: {len(gate_pool)}")
print(">>> 候选模板:", [g["template_id"] for g in gate_pool])


def apply_gate(gate_def, p):
    """
    按照模板 spec 依次把门作用到 PennyLane 线路中。
    spec 中参数门的参数顺序，与 count_params 统计顺序一致。
    """
    param_idx = 0

    for op in gate_def["spec"]:
        name = op[0]

        if name == "RX":
            qml.RX(p[param_idx], wires=op[1])
            param_idx += 1

        elif name == "RY":
            qml.RY(p[param_idx], wires=op[1])
            param_idx += 1

        elif name == "RZ":
            qml.RZ(p[param_idx], wires=op[1])
            param_idx += 1

        elif name == "H":
            qml.Hadamard(wires=op[1])

        elif name == "CNOT":
            qml.CNOT(wires=[op[1], op[2]])

        elif name == "CZ":
            qml.CZ(wires=[op[1], op[2]])

        elif name == "CRX":
            qml.CRX(p[param_idx], wires=[op[1], op[2]])
            param_idx += 1

        elif name == "CRZ":
            qml.CRZ(p[param_idx], wires=[op[1], op[2]])
            param_idx += 1

        else:
            raise ValueError(f"未知量子门: {name}")
# ============================================================
# 3. Ansatz
# ============================================================

def ansatz_RE_ADAPT(circuit_ops, params):
    # 固定初始层：把 |0...0> 展开到全局叠加空间
    for i in range(total_qubits):
        qml.Hadamard(wires=i)

    for gate_def, p_idx, p_len in circuit_ops:
        apply_gate(gate_def, params[p_idx:p_idx + p_len])


def ansatz_VFE(params_vfe):
    qml.StronglyEntanglingLayers(params_vfe, wires=wires_R)


shape_VFE = qml.StronglyEntanglingLayers.shape(n_layers=VFE_LAYERS, n_wires=num_qubits_R)


# ============================================================
# 4. QNode 与损失函数
# ============================================================

@qml.qnode(dev, interface="autograd", diff_method="backprop")
def reduced_dm_qnode(params_rho, circuit_ops):
    ansatz_RE_ADAPT(circuit_ops, params_rho)
    return qml.density_matrix(wires=wires_A)


@qml.qnode(dev, interface="autograd", diff_method="backprop")
def evolve_overlap_qnode(params_rho, params_vfe, circuit_ops):
    """
    纯化后再演化的 VFE 线路：
        |0> -- U_prep(theta) -- U_x on A -- V_R(phi) on R -- U_prep(theta)^dagger -- measure |0...0>

    返回全计算基概率。probs[0] 的平方根就是：
        |<Psi_rho(theta)| (U_x \\otimes V_R(phi)) |Psi_rho(theta)>|.
    """
    # 1. 制备 rho 的纯化态 |Psi_rho(theta)>
    ansatz_RE_ADAPT(circuit_ops, params_rho)

    # 2. 在系统 A 上施加物理演化 U_x，得到演化后的纯化态
    qml.QubitUnitary(U_x, wires=wires_A)

    # 3. 在辅助系统 R 上施加规范对齐幺正 V_R
    ansatz_VFE(params_vfe)

    # 4. 反向制备 <Psi_rho(theta)|，compute-uncompute 得到重叠度
    def wrapped_ansatz(p):
        ansatz_RE_ADAPT(circuit_ops, p)

    qml.adjoint(wrapped_ansatz)(params_rho)

    return qml.probs(wires=range(total_qubits))


def hs_error(params_rho, circuit_ops, target_rho, target_purity):
    """返回完整 HS 误差: Tr[(chi_A-rho)^2]。"""
    chi_A = reduced_dm_qnode(params_rho, circuit_ops)
    pur = np.real(np.trace(chi_A @ chi_A))
    over = np.real(np.trace(chi_A @ target_rho))
    return pur - 2.0 * over + target_purity


def vfe_fidelity(params_rho, params_vfe, circuit_ops):
    """返回 |<Psi_rho| (U_x \\otimes V_R) |Psi_rho>|。"""
    probs = evolve_overlap_qnode(params_rho, params_vfe, circuit_ops)
    return np.sqrt(probs[0] + 1e-12)


def make_hs_guard_cap(hs_anchor):
    """
    VFE 阶段的 HS 上限。

    例如 hs_anchor=1e-3 时：
        hs_cap = max(1.5e-3, 1.5e-3) = 1.5e-3
    即允许 HS 有小幅波动，但不允许为了提高 F_VFE 而大幅反弹。
    """
    anchor = float(hs_anchor)
    return max(anchor * (1.0 + HS_GUARD_REL_INCREASE), anchor + HS_GUARD_ABS_INCREASE)


def hs_cap_penalty(hs, hs_cap=None):
    """
    HS 保护项：
        HS_PENALTY_MU * max(HS - hs_cap, 0)^2

    hs_cap=None 时不启用该项。
    """
    if hs_cap is None:
        return 0.0
    excess = np.maximum(hs - hs_cap, 0.0)
    return HS_PENALTY_MU * excess ** 2


def lambda_schedule(layer_idx, hs_val):
    """
    HS 主导 + VFE 弱引导调度。

    不再采用“HS 达标后突然切换到强 VFE”的策略；
    整个 ADAPT 结构选择和参数训练过程中都使用一个很小的 lambda，
    让主目标仍然是最小化 HS，同时用 F_VFE 对纯化规范做轻微引导。
    """
    return LAMBDA_VFE_WEAK


def joint_loss(params_rho, params_vfe, circuit_ops, lambda_vfe, eta_depth=ETA_DEPTH, hs_cap=None):
    hs = hs_error(params_rho, circuit_ops, rho, target_purity_rho)
    fid = vfe_fidelity(params_rho, params_vfe, circuit_ops)
    depth_penalty = eta_depth * len(circuit_ops)
    return hs - lambda_vfe * fid + depth_penalty + hs_cap_penalty(hs, hs_cap)


def evaluate_metrics(params_rho, params_vfe, circuit_ops, lambda_vfe, hs_cap=None):
    hs = hs_error(params_rho, circuit_ops, rho, target_purity_rho)
    fid = vfe_fidelity(params_rho, params_vfe, circuit_ops)
    loss = hs - lambda_vfe * fid + ETA_DEPTH * len(circuit_ops) + hs_cap_penalty(hs, hs_cap)
    return float(hs), float(fid), float(loss)


def optimize_joint(
    circuit_ops,
    init_params_rho,
    init_params_vfe,
    epochs,
    lambda_vfe,
    lr=LR_OPT,
    hs_cap=None,
    return_feasible_best=True,
):
    """
    联合优化 params_rho 与 params_vfe。

    当 hs_cap 不为 None 时：
    1) 损失函数加入 HS 超限惩罚；
    2) 训练过程中优先保存 HS <= hs_cap 的最优可行参数；
    3) 如果没有可行点，则回退到惩罚损失最小点。
    """
    opt = qml.AdamOptimizer(stepsize=lr)
    params_rho = np.array(init_params_rho, requires_grad=True)
    params_vfe = np.array(init_params_vfe, requires_grad=True)

    best_any_loss = np.inf
    best_any_rho = params_rho
    best_any_vfe = params_vfe

    best_feasible_loss = np.inf
    best_feasible_rho = params_rho
    best_feasible_vfe = params_vfe
    feasible_found = False

    init_hs, init_fid, init_loss = evaluate_metrics(params_rho, params_vfe, circuit_ops, lambda_vfe, hs_cap)
    if hs_cap is None or init_hs <= hs_cap + HS_FEAS_TOL:
        best_feasible_loss = init_loss
        best_feasible_rho = params_rho
        best_feasible_vfe = params_vfe
        feasible_found = True

    for ep in range(epochs):
        if ep == int(0.6 * epochs):
            opt.stepsize = lr * 0.5
        if ep == int(0.85 * epochs):
            opt.stepsize = lr * 0.2

        (params_rho, params_vfe), loss_val = opt.step_and_cost(
            lambda pr, pv: joint_loss(pr, pv, circuit_ops, lambda_vfe, hs_cap=hs_cap),
            params_rho,
            params_vfe,
        )

        if loss_val < best_any_loss:
            best_any_loss = loss_val
            best_any_rho = params_rho
            best_any_vfe = params_vfe

        if ep % FEAS_CHECK_EVERY == 0 or ep == epochs - 1:
            hs_now, fid_now, base_loss_now = evaluate_metrics(
                params_rho, params_vfe, circuit_ops, lambda_vfe, hs_cap
            )
            if hs_cap is None or hs_now <= hs_cap + HS_FEAS_TOL:
                if base_loss_now < best_feasible_loss:
                    best_feasible_loss = base_loss_now
                    best_feasible_rho = params_rho
                    best_feasible_vfe = params_vfe
                    feasible_found = True

    if return_feasible_best and hs_cap is not None:
        if feasible_found:
            return best_feasible_rho, best_feasible_vfe, best_feasible_loss
        print("  ⚠️ optimize_joint 未找到满足 HS 保护上限的可行点，回退到惩罚损失最小点。")

    if hs_cap is None and feasible_found:
        return best_feasible_rho, best_feasible_vfe, best_feasible_loss

    return best_any_rho, best_any_vfe, best_any_loss


# ============================================================
# 4.5 QFI 轨迹记录版本的联合优化
# ============================================================

def init_qfi_trace(fid0):
    """
    初始化 QFI 记录容器。
    current_qfi: 当前 iteration 的 QFI；
    best_so_far_qfi: 截至当前 iteration 的最高 fidelity 对应的 QFI，适合画收敛图。
    """
    fid0 = float(fid0)
    qfi0 = qfi_delta_from_fidelity(fid0, delta_theta)
    return {
        "iteration": [0],
        "current_fidelity": [fid0],
        "current_qfi": [qfi0],
        "best_so_far_fidelity": [fid0],
        "best_so_far_qfi": [qfi0],
    }


def append_qfi_trace(trace, iteration, current_fid, best_fid_so_far):
    current_fid = float(current_fid)
    best_fid_so_far = float(best_fid_so_far)
    trace["iteration"].append(int(iteration))
    trace["current_fidelity"].append(current_fid)
    trace["current_qfi"].append(qfi_delta_from_fidelity(current_fid, delta_theta))
    trace["best_so_far_fidelity"].append(best_fid_so_far)
    trace["best_so_far_qfi"].append(qfi_delta_from_fidelity(best_fid_so_far, delta_theta))


def optimize_joint_with_qfi_trace(
    circuit_ops,
    init_params_rho,
    init_params_vfe,
    epochs,
    lambda_vfe,
    lr=LR_OPT,
    hs_cap=None,
    return_feasible_best=True,
):
    """
    与 optimize_joint 基本一致，但额外记录每个 epoch 的 VFE fidelity 和有限差分 QFI。

    注意：这里的 QFI 由当前 VFE fidelity 计算，公式为
        I_delta = 8 * (1 - F_VFE) / delta_theta^2。
    返回的参数仍然沿用原算法逻辑：优先返回 feasible best / loss best。
    """
    opt = qml.AdamOptimizer(stepsize=lr)
    params_rho = np.array(init_params_rho, requires_grad=True)
    params_vfe = np.array(init_params_vfe, requires_grad=True)

    best_any_loss = np.inf
    best_any_rho = params_rho
    best_any_vfe = params_vfe

    best_feasible_loss = np.inf
    best_feasible_rho = params_rho
    best_feasible_vfe = params_vfe
    feasible_found = False

    init_hs, init_fid, init_loss = evaluate_metrics(params_rho, params_vfe, circuit_ops, lambda_vfe, hs_cap)
    trace = init_qfi_trace(init_fid)
    best_fid_so_far = float(init_fid)

    if hs_cap is None or init_hs <= hs_cap + HS_FEAS_TOL:
        best_feasible_loss = init_loss
        best_feasible_rho = params_rho
        best_feasible_vfe = params_vfe
        feasible_found = True

    for ep in range(epochs):
        if ep == int(0.6 * epochs):
            opt.stepsize = lr * 0.5
        if ep == int(0.85 * epochs):
            opt.stepsize = lr * 0.2

        (params_rho, params_vfe), loss_val = opt.step_and_cost(
            lambda pr, pv: joint_loss(pr, pv, circuit_ops, lambda_vfe, hs_cap=hs_cap),
            params_rho,
            params_vfe,
        )

        if loss_val < best_any_loss:
            best_any_loss = loss_val
            best_any_rho = params_rho
            best_any_vfe = params_vfe

        hs_now, fid_now, base_loss_now = evaluate_metrics(
            params_rho, params_vfe, circuit_ops, lambda_vfe, hs_cap
        )
        if fid_now > best_fid_so_far:
            best_fid_so_far = float(fid_now)
        append_qfi_trace(trace, ep + 1, fid_now, best_fid_so_far)

        if ep % FEAS_CHECK_EVERY == 0 or ep == epochs - 1:
            if hs_cap is None or hs_now <= hs_cap + HS_FEAS_TOL:
                if base_loss_now < best_feasible_loss:
                    best_feasible_loss = base_loss_now
                    best_feasible_rho = params_rho
                    best_feasible_vfe = params_vfe
                    feasible_found = True

    if return_feasible_best and hs_cap is not None:
        if feasible_found:
            return best_feasible_rho, best_feasible_vfe, best_feasible_loss, trace
        print("  ⚠️ optimize_joint_with_qfi_trace 未找到满足 HS 保护上限的可行点，回退到惩罚损失最小点。")

    if hs_cap is None and feasible_found:
        return best_feasible_rho, best_feasible_vfe, best_feasible_loss, trace

    return best_any_rho, best_any_vfe, best_any_loss, trace



# 对 params_rho 求梯度，用于 ADAPT 结构选择
grad_params_rho = qml.grad(joint_loss, argnum=0)


# ============================================================
# 5. 联合损失驱动的“纯化后再演化” RE-ADAPT-VQA
# ============================================================

print("\n>>> [阶段 2/4] 启动联合损失驱动的 RE-ADAPT-VQA...")
print("    目标: 最小化 HS 距离，并加入很小的 VFE 弱引导。")

current_circuit = []
params_rho = np.array([], requires_grad=True)
params_vfe = np.zeros(shape_VFE, requires_grad=True)

hs, fid, current_loss = evaluate_metrics(params_rho, params_vfe, current_circuit, lambda_vfe=0.0)
print(f"初始结构 0 block | HS(rho)={hs:.6e} | F_VFE={fid:.8f}")

selected_templates = []
# 只保留最终完整线路对应的那一次候选训练轨迹：
# 每次接受新 block 时覆盖，最终留下最后一次 accepted candidate 的 250 epochs 轨迹。
final_selected_candidate_trace = None
start_time = time.time()

for layer in range(MAX_LAYERS):
    # 本版本始终使用“HS 主导 + VFE 弱引导”。
    # 不再在 HS 达标后切换到强 VFE，也不在结构生长阶段启用 HS cap。
    stage_name = "HS-min + weak-VFE"
    lambda_vfe = lambda_schedule(layer, hs)
    candidate_hs_cap = None

    print(
        f"\n--- ADAPT Block {layer + 1}/{MAX_LAYERS} | stage={stage_name} | "
        f"lambda_vfe={lambda_vfe:.4f} | 当前 HS={hs:.6e} ---"
    )

    # 1. 联合梯度预筛选
    # 注意：Top-K 预筛选不带 HS cap，避免惩罚项污染结构排序。
    scored_candidates = []
    current_param_len = len(params_rho)

    for gate in gate_pool:
        p_len = gate["num_params"]
        test_circuit = current_circuit + [(gate, current_param_len, p_len)]

        ext = np.array([INITIAL_PARAM_VAL] * p_len, requires_grad=True)
        test_params_rho = np.concatenate([params_rho, ext])
        test_params_rho = np.array(test_params_rho, requires_grad=True)

        grads = grad_params_rho(test_params_rho, params_vfe, test_circuit, lambda_vfe)
        grad_new = grads[current_param_len: current_param_len + p_len]
        grad_mag = np.linalg.norm(grad_new) / np.sqrt(max(1, p_len))
        scored_candidates.append((float(grad_mag), gate))

    scored_candidates.sort(key=lambda x: x[0], reverse=True)
    top_candidates = scored_candidates[:TOPK_CANDIDATES]

    print("  联合梯度 Top-K 候选:")
    for rank, (gm, gate) in enumerate(top_candidates, start=1):
        print(f"    {rank}. {gate['template_id']:>6s} | {gate['name']:<55s} | grad={gm:.6e} | params={gate['num_params']}")

    # 2. 对 Top-K 候选做真实联合训练
    best_candidate = None
    best_candidate_metrics = None
    best_candidate_loss = np.inf

    for rank, (_, gate) in enumerate(top_candidates, start=1):
        p_len = gate["num_params"]
        candidate_circuit = current_circuit + [(gate, current_param_len, p_len)]

        ext = np.array([INITIAL_PARAM_VAL] * p_len, requires_grad=True)
        init_params_rho = np.concatenate([params_rho, ext])

        cand_rho, cand_vfe, _, cand_trace = optimize_joint_with_qfi_trace(
            candidate_circuit,
            init_params_rho,
            params_vfe,
            epochs=OPT_EPOCHS,
            lambda_vfe=lambda_vfe,
            lr=LR_OPT,
            hs_cap=candidate_hs_cap,
            return_feasible_best=True,
        )

        c_hs, c_fid, c_loss = evaluate_metrics(
            cand_rho, cand_vfe, candidate_circuit, lambda_vfe, candidate_hs_cap
        )
        feasible = candidate_hs_cap is None or c_hs <= candidate_hs_cap + HS_FEAS_TOL
        flag = "OK" if feasible else "HS超限"

        print(
            f"  候选训练 {rank}: {gate['template_id']:>6s} | "
            f"HS={c_hs:.3e} | F={c_fid:.8f} | L_joint={c_loss:.6e} | {flag}"
        )

        if feasible and c_loss < best_candidate_loss:
            best_candidate_loss = c_loss
            best_candidate = (gate, candidate_circuit, cand_rho, cand_vfe, cand_trace)
            best_candidate_metrics = (c_hs, c_fid, c_loss)

    if best_candidate is None:
        print("  ✘ Top-K 候选均违反 HS 保护上限，提前停止结构生长。")
        break

    # 3. 是否接受该 block
    prev_effective_loss = evaluate_metrics(
        params_rho, params_vfe, current_circuit, lambda_vfe, candidate_hs_cap
    )[2]
    new_effective_loss = best_candidate_metrics[2]

    if new_effective_loss < prev_effective_loss - ACCEPT_TOL:
        gate, current_circuit, params_rho, params_vfe, accepted_trace = best_candidate
        hs, fid, current_loss = best_candidate_metrics
        selected_templates.append(gate["template_id"])
        # 覆盖保存：最终只保留“最终完整线路”对应的这一次候选训练轨迹。
        final_selected_candidate_trace = accepted_trace
        print(f"  ✔ 接受结构: {gate['template_id']} | 当前 F_VFE={fid:.8f} | HS={hs:.6e}")
    else:
        print("  ✘ Top-K 候选均未带来联合目标有效下降，提前停止结构生长。")
        break

    # 进入 VFE 阶段后，如果已经同时满足保真度误差，可提前停止。
    if hs <= HS_TARGET and abs(exact_fidelity - fid) < 1e-5:
        print("\n🎯 HS 已达标且当前 VFE 已接近 Uhlmann 精确值，提前停止。")
        break


# ============================================================
# 6. 固定最终自适应结构：继续用 HS 主导 + VFE 弱引导微调
# ============================================================

print("\n>>> [阶段 3/4] 固定最终自适应结构，继续使用 HS 主导 + VFE 弱引导微调...")

# 这一阶段不再使用强 VFE，也不设置 HS cap。
# 目的：继续降低 HS，同时保留一点点 VFE 对纯化规范的引导。
final_lambda = LAMBDA_VFE_WEAK
params_rho, params_vfe, _, joint_finetune_trace = optimize_joint_with_qfi_trace(
    current_circuit,
    params_rho,
    params_vfe,
    epochs=FINAL_JOINT_EPOCHS,
    lambda_vfe=final_lambda,
    lr=LR_OPT,
    hs_cap=None,
    return_feasible_best=True,
)
hs, fid, current_loss = evaluate_metrics(params_rho, params_vfe, current_circuit, final_lambda, hs_cap=None)
final_hs_cap = None

print(f"弱引导微调后 | HS(rho)={hs:.6e} | F_VFE={fid:.8f} | L_joint={current_loss:.6e}")
print(f"已选结构序列: {selected_templates}")
print(f"阶段 2+3 耗时: {time.time() - start_time:.2f} 秒")


# ============================================================
# 7. 冻结纯化线路，只对 V_R 做连续优化
#    这里不做随机多重启，而是直接接在联合微调结束后的 params_vfe 继续训练，
#    因此可以与“最终候选训练轨迹”和“联合微调轨迹”拼成一条连续曲线。
# ============================================================

print(f"\n>>> [阶段 4/4] 冻结纯化线路，继续优化辅助系统 V_R ({ITR_VFE_FINAL} epochs)...")


def vfe_cost_only(params_vfe_inner):
    return -vfe_fidelity(params_rho, params_vfe_inner, current_circuit)


frozen_trace = init_qfi_trace(float(vfe_fidelity(params_rho, params_vfe, current_circuit)))
best_vqa_fidelity = frozen_trace["best_so_far_fidelity"][0]
best_vfe_params = params_vfe

opt_vfe = qml.AdamOptimizer(stepsize=LR_VFE)
p_vfe = np.array(params_vfe, requires_grad=True)

for epoch in range(ITR_VFE_FINAL):
    if epoch == int(ITR_VFE_FINAL * 0.5):
        opt_vfe.stepsize = LR_VFE * 0.5
    if epoch == int(ITR_VFE_FINAL * 0.8):
        opt_vfe.stepsize = LR_VFE * 0.2

    p_vfe, cost = opt_vfe.step_and_cost(vfe_cost_only, p_vfe)
    cur_fid = float(-cost)

    if cur_fid > best_vqa_fidelity:
        best_vqa_fidelity = cur_fid
        best_vfe_params = p_vfe

    append_qfi_trace(frozen_trace, epoch + 1, cur_fid, best_vqa_fidelity)

params_vfe = best_vfe_params


# ============================================================
# 8. 最终验证、拼接三阶段轨迹并绘图
# ============================================================

final_hs_rho = float(hs_error(params_rho, current_circuit, rho, target_purity_rho))
final_error = abs(exact_fidelity - best_vqa_fidelity)
relative_error = final_error / exact_fidelity * 100

# 由最终变分 fidelity 计算变分有限差分 QFI。
variational_qfi_delta = qfi_delta_from_fidelity(best_vqa_fidelity, delta_theta)
qfi_abs_error_delta = abs(exact_qfi_delta - variational_qfi_delta)
qfi_relative_error_delta = qfi_abs_error_delta / exact_qfi_delta * 100 if exact_qfi_delta > 1e-12 else 0.0
qfi_abs_error_spectral = abs(exact_qfi - variational_qfi_delta)
qfi_relative_error_spectral = qfi_abs_error_spectral / exact_qfi * 100 if exact_qfi > 1e-12 else 0.0

if final_selected_candidate_trace is None:
    raise RuntimeError("没有接受任何候选线路块，无法绘制最终完整线路对应的候选训练轨迹。")


def append_phase(global_rows, phase_name, trace, start_iter, skip_first=False):
    """把一个阶段的局部 trace 拼接到全局 iteration 轴。"""
    keys = [
        "iteration",
        "current_fidelity",
        "current_qfi",
        "best_so_far_fidelity",
        "best_so_far_qfi",
    ]
    n = len(trace["iteration"])
    start_idx = 1 if skip_first and n > 1 else 0
    last_global_iter = start_iter
    for local_idx in range(start_idx, n):
        # 使用顺序编号拼接，不依赖局部 iteration 的间隔。
        if len(global_rows) == 0:
            global_iter = 0
        else:
            global_iter = global_rows[-1]["global_iteration"] + 1
        row = {
            "global_iteration": global_iter,
            "phase": phase_name,
            "local_iteration": int(trace["iteration"][local_idx]),
            "current_fidelity": float(trace["current_fidelity"][local_idx]),
            "current_qfi": float(trace["current_qfi"][local_idx]),
            "best_so_far_fidelity": float(trace["best_so_far_fidelity"][local_idx]),
            "best_so_far_qfi": float(trace["best_so_far_qfi"][local_idx]),
        }
        global_rows.append(row)
        last_global_iter = global_iter
    return last_global_iter


global_trace_rows = []
# 阶段 I：只取最终完整线路对应的那一次 250 epochs 候选训练轨迹。
candidate_end_iter = append_phase(
    global_trace_rows,
    "final_selected_candidate_training",
    final_selected_candidate_trace,
    start_iter=0,
    skip_first=False,
)
# 阶段 II：接联合微调。跳过局部 iteration=0，避免和上一阶段终点重复。
joint_end_iter = append_phase(
    global_trace_rows,
    "joint_fine_tuning",
    joint_finetune_trace,
    start_iter=candidate_end_iter,
    skip_first=True,
)
# 阶段 III：接冻结纯化参数后的 VFE-only 连续优化。也跳过局部 iteration=0。
frozen_end_iter = append_phase(
    global_trace_rows,
    "frozen_parameter_vfe_optimization",
    frozen_trace,
    start_iter=joint_end_iter,
    skip_first=True,
)

# 保存三阶段拼接后的 QFI 收敛数据。
with open(QFI_CSV_PATH, "w", newline="", encoding="utf-8") as f_csv:
    writer = csv.writer(f_csv)
    writer.writerow([
        "global_iteration",
        "phase",
        "local_iteration",
        "current_fidelity",
        "current_qfi_delta",
        "best_so_far_fidelity",
        "best_so_far_qfi_delta",
        "exact_qfi_delta",
        "exact_qfi_spectral",
        "purity",
        "selected_templates",
        "plot_series",
    ])
    for row in global_trace_rows:
        writer.writerow([
            row["global_iteration"],
            row["phase"],
            row["local_iteration"],
            row["current_fidelity"],
            row["current_qfi"],
            row["best_so_far_fidelity"],
            row["best_so_far_qfi"],
            exact_qfi_delta,
            exact_qfi,
            target_purity_rho,
            "-".join(selected_templates),
            PLOT_SERIES,
        ])

x_values = [r["global_iteration"] for r in global_trace_rows]
y_values = [r[PLOT_SERIES] for r in global_trace_rows]

# ============================================================
# PRL/APS 风格绘图参数
# ============================================================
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
    x_values,
    y_values,
    linewidth=LINE_WIDTH,
    label="Variational QFI"
)

# 按照论文图格式：只保留 Variational QFI 与 Exact QFI 两条线。
# 这里使用谱分解得到的严格精确 QFI 作为参考水平线。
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

plt.xlim(0, min(PLOT_X_MAX, frozen_end_iter))
plt.ylim(PLOT_Y_MIN, PLOT_Y_MAX)

plt.grid(True, alpha=0.25, linewidth=GRID_LINE_WIDTH)

plt.legend(
    title=rf"Purity = {target_purity_rho:.4f}",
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

print("\n================ 最终物理验证 ================")
print(f"1. 纯化态 HS 误差 rho             : {final_hs_rho:.8e}")
print(f"2. Uhlmann 精确保真度             : {exact_fidelity:.8f}")
print(f"3. 纯化后演化 + VFE 估计值        : {best_vqa_fidelity:.8f}")
print(f"4. 保真度绝对误差                 : {final_error:.8e}")
print(f"5. 保真度相对误差                 : {relative_error:.6f}%")
print(f"6. 最终 ADAPT block 数            : {len(current_circuit)}")
print(f"7. 最终结构序列                   : {selected_templates}")
print(f"8. HS 目标阈值                    : {HS_TARGET:.8e}")
print(f"9. VFE 弱引导权重                 : {LAMBDA_VFE_WEAK:.8e}")
print(f"10. 严格精确 QFI F_Q              : {exact_qfi:.8f}")
print(f"11. 精确有限差分 QFI I_delta      : {exact_qfi_delta:.8f}")
print(f"12. 变分有限差分 QFI I_delta      : {variational_qfi_delta:.8f}")
print(f"13. QFI 绝对误差 vs I_delta       : {qfi_abs_error_delta:.8e}")
print(f"14. QFI 相对误差 vs I_delta       : {qfi_relative_error_delta:.6f}%")
print(f"15. QFI 绝对误差 vs F_Q           : {qfi_abs_error_spectral:.8e}")
print(f"16. QFI 相对误差 vs F_Q           : {qfi_relative_error_spectral:.6f}%")
print(f"17. QFI 收敛图已保存              : {QFI_PDF_PATH}")
print(f"18. QFI 收敛数据已保存            : {QFI_CSV_PATH}")
print(f"19. QFI 曲线类型                  : final selected circuit candidate-training + joint fine-tuning + frozen VFE")
print(f"20. 作图序列                      : {PLOT_SERIES}")
print(f"21. 阶段分界 iteration            : candidate_end={candidate_end_iter}, joint_end={joint_end_iter}, frozen_end={frozen_end_iter}")
print(f"22. 作图显示范围                  : iteration=0~{min(PLOT_X_MAX, frozen_end_iter)}, QFI={PLOT_Y_MIN}~{PLOT_Y_MAX}")

if final_hs_rho > HS_TARGET:
    print("\n⚠️ HS 尚未达到目标阈值，说明纯化精度还不够；当前保真度/QFI结果主要作为诊断。")
elif relative_error < 1.0:
    print("\n✅ 结果较好：三阶段优化后 VFE 估计值接近 Uhlmann 精确保真度。")
else:
    print("\n⚠️ 误差仍偏大：可以尝试增大 MAX_LAYERS、TOPK_CANDIDATES、FINAL_JOINT_EPOCHS 或 VFE_LAYERS。")
