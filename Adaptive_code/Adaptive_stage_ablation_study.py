# -*- coding: utf-8 -*-
"""
固定自适应线路结构的分阶段 VQSL-VFE QFI 估计 (8 qubits)

基于用户原 RE-ADAPT 程序保留所有 23 种候选模板及其门定义，
但不再执行 ADAPT 候选搜索/逐块生长，而是使用联合算法已选好的完整线路序列。

Stage 1: min_theta C_HS(theta) = Tr[(chi_A(theta) - rho)^2].
Stage 2: freeze theta*, min_phi -F_var(theta*, phi) with F_var = sqrt(p_0...0).
Output: I_delta = 8(1-F_var)/delta^2, spectral QFI for validation.

依赖: pennylane, numpy, scipy, matplotlib
安装: pip install pennylane scipy matplotlib
"""

import csv
import time
import hashlib
from pathlib import Path

import pennylane as qml
from pennylane import numpy as np
import numpy as onp
import scipy.linalg
import matplotlib.pyplot as plt

# ============================================================
# 0. 统一实验配置（与原固定 HEA 分阶段版本对齐）
# ============================================================
SEED = 42  # 匹配固定HEA历史基准中的目标态与训练初始化
num_qubits_A = 4
num_qubits_R = 4
total_qubits = num_qubits_A + num_qubits_R
wires_A = list(range(num_qubits_A))
wires_R = list(range(num_qubits_A, total_qubits))
dim = 2 ** num_qubits_A

# 默认一次运行全部五种纯度；只想测试一种时，例如改成 (0.85,)
PURITIES_TO_RUN = (0.75, 0.80, 0.85, 0.90, 0.95)

# 严格保留原联合 ADAPT 给出的结构及模块顺序（包含重复块）
PURITY_BLOCKS = {
    0.75: ("S03", "C11", "C11", "C10", "C12", "C11", "C12"),
    0.80: ("S03", "C11", "C12", "S04", "C10"),
    0.85: ("S03", "C11", "C12", "C11", "C11"),
    0.90: ("S03", "C11", "C12"),
    0.95: ("S03", "C11", "C12"),
}

# 第一阶段: 完整平方 HS 距离作为损失函数
ITR_VQSL = 800
LR_VQSL = 0.1
VQSL_EARLY_STOP_HS = 1e-10   # 与原固定 HEA 分阶段代码的提前停止阈值一致
HS_REPORT_TARGET = 1e-3     # 用于报告是否满足论文约定的纯化精度
VQSL_RESTARTS = 1

# 第二阶段: 最大化变分根重叠模，训练中只更新 phi
VFE_LAYERS = 8
ITR_VFE = 800
LR_VFE = 0.1
VFE_RESTARTS = 4

DELTA = 0.1
EPS_FID = 1e-12
PRINT_EVERY = 50
OUTPUT_DIR = Path("adaptive_staged_qfi_results")

# 论文单栏图风格
FIG_WIDTH = 3.38
FIG_HEIGHT = 2.35
AXIS_LABEL_SIZE = 12
TICK_LABEL_SIZE = 12
LEGEND_FONT_SIZE = 10
PLOT_QFI_YLIM = None      # None = 自动缩放；需要固定范围可改成 (0, 64)
PLOT_QFI_XLIM = None      # None = 显示所有 VFE 轮数；可改成 (0, 400)

# 统一使用理想无噪声 default.qubit 仿真
# 每个纯度创建一个 QNode 设备，避免交叉保留训练状态。

# ============================================================
# 1. 原自适应代码的线路模板定义（保持不变）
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
# 2. 固定序列映射与目标态构造
# ============================================================

def make_circuit_ops(block_ids):
    """将固定序列映射为原 ansatz_RE_ADAPT 使用的 (gate,offset,nparams) 结构。"""
    gate_by_id = {g["template_id"]: g for g in gate_pool}
    ops = []
    offset = 0
    for tid in block_ids:
        if tid not in gate_by_id:
            raise ValueError(f"候选模板 {tid} 不存在")
        gate = gate_by_id[tid]
        n = gate["num_params"]
        ops.append((gate, offset, n))
        offset += n
    if offset <= 0:
        raise ValueError("纯化线路没有可训练参数")
    return ops, offset


def make_target_state(purity):
    """生成与历史固定HEA/ADAPT基准（精确QFI为2点几）一致的目标态。

    历史实验在 seed=42 后、生成随机纯态前，曾由旧版 default.qubit
    隐式推进一次全局随机数状态。独立复算发现：复现一次
    RandomState(42).randint(0, 10_000_000)，得到的谱QFI与五份历史
    fixed_joint_training_history CSV 完全相符。

    使用专用RandomState而不是全局 np.random，防止未来的PennyLane设备
    创建和参数初始化扰动目标态；不改变任何量子线路和损失函数。
    """
    if not 1.0 / dim <= purity <= 1.0:
        raise ValueError(f"无效目标纯度 {purity}")

    state_rng = onp.random.RandomState(SEED)
    state_rng.randint(0, 10_000_000)  # 复现历史基准在目标态生成前的那次随机数消耗

    psi_rand = state_rng.randn(dim) + 1j * state_rng.randn(dim)
    psi_rand = psi_rand / onp.linalg.norm(psi_rand)
    rho_pure = onp.outer(psi_rand, psi_rand.conj())
    mix_p = onp.sqrt((dim * purity - 1.0) / (dim - 1.0))
    rho_mixed = onp.eye(dim, dtype=complex) / dim
    rho = mix_p * rho_pure + (1.0 - mix_p) * rho_mixed
    return onp.asarray(rho, dtype=complex), float(mix_p)


def make_generator():
    z = onp.array([[1, 0], [0, -1]], dtype=complex)
    identity = onp.eye(2, dtype=complex)
    H = onp.zeros((dim, dim), dtype=complex)
    for k in range(num_qubits_A):
        op = onp.eye(1, dtype=complex)
        for i in range(num_qubits_A):
            op = onp.kron(op, z if i == k else identity)
        H += 0.5 * op
    return H


def root_uhlmann_fidelity(rho_a, rho_b):
    """F_root(rho,sigma) = Tr sqrt(sqrt(rho) sigma sqrt(rho)), 不平方。"""
    sqrt_a = scipy.linalg.sqrtm(onp.asarray(rho_a, dtype=complex))
    middle = sqrt_a @ onp.asarray(rho_b, dtype=complex) @ sqrt_a
    middle = 0.5 * (middle + middle.conj().T)
    result = onp.real(onp.trace(scipy.linalg.sqrtm(middle)))
    return float(onp.clip(result, 0.0, 1.0))


def qfi_from_root_fidelity(f, delta=DELTA):
    return float(8.0 * (1.0 - onp.clip(float(f), 0.0, 1.0)) / (delta ** 2))


def exact_sld_qfi(rho, H):
    """严格谱分解 QFI，用于事后验证，不参与优化/停止条件。"""
    rho = onp.asarray(rho, dtype=complex)
    rho = (rho + rho.conj().T) / 2.0
    eigvals, eigvecs = onp.linalg.eigh(rho)
    h_eig = eigvecs.conj().T @ H @ eigvecs
    result = 0.0
    for i in range(len(eigvals)):
        for j in range(len(eigvals)):
            denom = eigvals[i] + eigvals[j]
            if denom > 1e-12:
                result += (2.0 * (eigvals[i] - eigvals[j])**2 / denom) * abs(h_eig[i, j])**2
    return float(onp.real(result))


def save_csv(path, rows, fieldnames):
    with open(path, "w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_hs_history(rows, purity, filename):
    x = [r["iteration"] for r in rows]
    y = [r["C_HS"] for r in rows]
    fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT))
    ax.plot(x, y, linewidth=1.2, label=r"$C_{\mathrm{HS}}$")
    ax.axhline(HS_REPORT_TARGET, linestyle="--", linewidth=1.0, label=r"$10^{-3}$")
    ax.set_xlabel("Iteration", fontsize=AXIS_LABEL_SIZE)
    ax.set_ylabel(r"$C_{\mathrm{HS}}$", fontsize=AXIS_LABEL_SIZE)
    ax.set_yscale("log")
    ax.tick_params(labelsize=TICK_LABEL_SIZE)
    ax.grid(True, alpha=0.25, linewidth=0.4)
    ax.legend(title=f"Purity = {purity:.2f}", fontsize=LEGEND_FONT_SIZE,
              title_fontsize=LEGEND_FONT_SIZE)
    fig.tight_layout(pad=0.2)
    fig.savefig(filename, bbox_inches="tight")
    plt.close(fig)


def plot_qfi_history(rows, exact_qfi, purity, filename):
    fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT))
    xs = [r["iteration"] for r in rows]
    ys = [r["current_qfi_delta"] for r in rows]
    ax.plot(xs, ys, linewidth=1.2, label="Variational QFI")
    ax.axhline(exact_qfi, linestyle="--", linewidth=1.0, label="Exact QFI")
    ax.set_xlabel("Iteration", fontsize=AXIS_LABEL_SIZE)
    ax.set_ylabel("QFI", fontsize=AXIS_LABEL_SIZE)
    if PLOT_QFI_XLIM is not None:
        ax.set_xlim(*PLOT_QFI_XLIM)
    if PLOT_QFI_YLIM is not None:
        ax.set_ylim(*PLOT_QFI_YLIM)
    ax.tick_params(labelsize=TICK_LABEL_SIZE)
    ax.grid(True, alpha=0.25, linewidth=0.4)
    ax.legend(title=f"Purity = {purity:.2f}", fontsize=LEGEND_FONT_SIZE,
              title_fontsize=LEGEND_FONT_SIZE)
    fig.tight_layout(pad=0.2)
    fig.savefig(filename, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# 3. 逐纯度执行完整 VQSL -> VFE 两阶段训练
# ============================================================

def run_one_purity(purity):
    np.random.seed(SEED)  # 训练初始化种子；目标态使用独立的state_rng，避免被设备创建影响
    purity = round(float(purity), 2)
    block_ids = PURITY_BLOCKS[purity]
    circuit_ops, num_theta = make_circuit_ops(block_ids)
    shape_vfe = qml.StronglyEntanglingLayers.shape(
        n_layers=VFE_LAYERS, n_wires=num_qubits_R
    )
    num_phi = int(onp.prod(shape_vfe))

    out = OUTPUT_DIR / f"purity_{purity:.2f}"
    out.mkdir(parents=True, exist_ok=True)

    rho, mix_p = make_target_state(purity)
    H1 = make_generator()
    U_delta = scipy.linalg.expm(-1j * DELTA * H1)
    rho_delta = U_delta @ rho @ U_delta.conj().T
    exact_fidelity = root_uhlmann_fidelity(rho, rho_delta)
    exact_qfi = exact_sld_qfi(rho, H1)
    # 仅对原始seed=42、四目标比特、标准 H=(1/2)sum Z 的参考实验检查。
    # 数值只是核对用，不参与任何训练或QFI计算。
    reference_exact_qfi = {
        0.75: 2.2475714141891405,
        0.80: 2.339403790,
        0.85: 2.428274501,
        0.90: 2.514453755,
        0.95: 2.598172930,
    }
    if SEED == 42 and num_qubits_A == 4 and purity in reference_exact_qfi:
        expected_qfi = reference_exact_qfi[purity]
        if not onp.isclose(exact_qfi, expected_qfi, atol=1e-6, rtol=0):
            raise RuntimeError(
                f"精确QFI不符合原固定HEA历史基准: purity={purity}, "
                f"actual={exact_qfi:.9f}, expected={expected_qfi:.9f}"
            )
        print(f"[目标态核对通过] P={purity:.2f}, QFI_exact={exact_qfi:.9f}")
    exact_qfi_delta = qfi_from_root_fidelity(exact_fidelity)
    target_purity = float(onp.real(onp.trace(rho @ rho)))

    # 保存真正参与训练的原始目标密度矩阵，供与联合代码逐元素核对。
    # 与联合代码比较时，必须确认两边的 purity、SEED、H1 与 DELTA 都相同。
    rho_sha256 = hashlib.sha256(onp.ascontiguousarray(rho).tobytes()).hexdigest()
    onp.savez_compressed(
        out / "target_state_for_comparison.npz",
        rho=rho,
        rho_1=rho_delta,
        H1=H1,
        U_x=U_delta,
        seed=SEED,
        desired_purity=purity,
        actual_purity=target_purity,
        exact_qfi_spectral=exact_qfi,
        exact_qfi_delta=exact_qfi_delta,
        exact_fidelity_root=exact_fidelity,
        rho_sha256=rho_sha256,
    )
    print(f"目标态随机种子={SEED}; rho SHA256={rho_sha256}")
    print(f"目标态元素 rho[0,0]={rho[0,0]}; rho[0,1]={rho[0,1]}")

    print("\n" + "=" * 76)
    print(f">>> Purity={purity:.2f}, 预设线路: {' -> '.join(block_ids)}")
    print(f"模块数={len(block_ids)}, theta参数数={num_theta}, phi参数数={num_phi}")
    print(f"目标态实际纯度={target_purity:.8f}; mix_p={mix_p:.8f}")
    print(f"严格精确QFI={exact_qfi:.8f}, 精确有限差分QFI={exact_qfi_delta:.8f}")
    print(f"有限步长本身的误差={abs(exact_qfi - exact_qfi_delta):.4e}")

    device = qml.device("default.qubit", wires=total_qubits)

    @qml.qnode(device, interface="autograd", diff_method="backprop")
    def reduced_dm_qnode(theta):
        ansatz_RE_ADAPT(circuit_ops, theta)
        return qml.density_matrix(wires=wires_A)

    @qml.qnode(device, interface="autograd", diff_method="backprop")
    def overlap_qnode(theta_fixed, phi):
        ansatz_RE_ADAPT(circuit_ops, theta_fixed)
        qml.QubitUnitary(U_delta, wires=wires_A)
        ansatz_VFE(phi)
        # 完全沿用原 ADAPT 代码的逆制备写法，保证模块顺序正确求逆
        def wrapped_ansatz(p):
            ansatz_RE_ADAPT(circuit_ops, p)
        qml.adjoint(wrapped_ansatz)(theta_fixed)
        return qml.probs(wires=range(total_qubits))

    # 第一阶段：完整平方HS距离，不删除 Tr(rho^2) 项
    # 跟用户要求一致，显式计算 Tr[(chi-rho)^2]
    def c_hs(theta):
        chi = reduced_dm_qnode(theta)
        return np.real(np.trace(chi @ chi) - 2.0 * np.trace(chi @ rho)) + target_purity

    def root_overlap(theta_fixed, phi):
        p0 = overlap_qnode(theta_fixed, phi)[0]
        return np.sqrt(p0 + EPS_FID)

    # 第二阶段：最小化负根重叠模 (= 最大化 F)
    def vfe_loss(phi, theta_fixed):
        return -root_overlap(theta_fixed, phi)

    # ------------------- Stage 1: VQSL -------------------
    print("[Stage 1] 最小化完整平方HS距离, 仅训练theta")
    best_hs = float("inf")
    best_theta = None
    best_hs_trace = []
    best_stage1_restart = None
    stage1_epochs_done = 0
    start_t = time.time()

    for attempt in range(VQSL_RESTARTS):
        theta = np.array(
            np.random.normal(0.0, 0.05, size=(num_theta,)), requires_grad=True
        )
        optimizer = qml.AdamOptimizer(stepsize=LR_VQSL)
        hs0 = float(c_hs(theta))
        trace = [{"iteration": 0, "C_HS": hs0}]
        if hs0 < best_hs:
            best_hs = hs0
            best_theta = onp.array(theta, copy=True)
            best_hs_trace = list(trace)
            best_stage1_restart = attempt + 1
            stage1_epochs_done = 0
        for epoch in range(1, ITR_VQSL + 1):
            if epoch == int(ITR_VQSL * 0.6) + 1:
                optimizer.stepsize = 0.05
            if epoch == int(ITR_VQSL * 0.8) + 1:
                optimizer.stepsize = 0.01
            theta = optimizer.step(c_hs, theta)
            hs_now = float(c_hs(theta))
            trace.append({"iteration": epoch, "C_HS": hs_now})
            if hs_now < best_hs:
                best_hs = hs_now
                best_theta = onp.array(theta, copy=True)
                best_stage1_restart = attempt + 1
                stage1_epochs_done = epoch
                # 保存当前 restart 的完整训练轨迹（包括其后续轮次）
            if epoch == 1 or epoch % PRINT_EVERY == 0:
                print(f"  VQSL restart {attempt+1}/{VQSL_RESTARTS} | epoch {epoch:3d} | C_HS={hs_now:.8e}")
            if hs_now < VQSL_EARLY_STOP_HS:
                print(f"  已达到 VQSL 提前停止阈值 {VQSL_EARLY_STOP_HS:.1e}, 停在 epoch={epoch}")
                break
        if best_stage1_restart == attempt + 1:
            best_hs_trace = trace

    theta_star = np.array(best_theta, requires_grad=False)
    chi = onp.asarray(reduced_dm_qnode(theta_star), dtype=complex)
    chi = (chi + chi.conj().T) / 2.0
    chi = chi / onp.trace(chi)
    hs_final = float(onp.real(onp.trace((chi - rho) @ (chi - rho))))
    fidelity_chi_exact = root_uhlmann_fidelity(chi, U_delta @ chi @ U_delta.conj().T)
    qfi_chi_spectral = exact_sld_qfi(chi, H1)
    qfi_chi_delta = qfi_from_root_fidelity(fidelity_chi_exact)
    stage1_sec = time.time() - start_t
    save_csv(out / "stage1_hs_history.csv", best_hs_trace, ["iteration", "C_HS"])
    plot_hs_history(best_hs_trace, purity, out / "stage1_hs_convergence.pdf")
    print(f"  第一阶段完成: 最优 C_HS={hs_final:.8e}; 论文阈值 {HS_REPORT_TARGET:.1e} {'已达标' if hs_final < HS_REPORT_TARGET else '未达标'}")
    print(f"  训练态严格QFI={qfi_chi_spectral:.8f}; 训练态有限差分QFI={qfi_chi_delta:.8f}")

    # ------------------- Stage 2: VFE -------------------
    print("[Stage 2] 冻结theta, 最大化根重叠模 sqrt(p0), 只训练phi")
    start_t = time.time()
    best_fid = -float("inf")
    best_phi = None
    best_restart_id = None
    best_restart_trace = None
    best_vfe_epoch = None

    for attempt in range(VFE_RESTARTS):
        phi = np.array(
            np.random.normal(0.0, 0.05, size=shape_vfe), requires_grad=True
        )
        optimizer = qml.AdamOptimizer(stepsize=LR_VFE)
        fid0 = float(onp.clip(float(root_overlap(theta_star, phi)), 0.0, 1.0))
        restart_best_fid = fid0
        restart_best_phi = onp.array(phi, copy=True)
        restart_best_epoch = 0
        trace = [{
            "iteration": 0,
            "current_root_overlap": fid0,
            "current_qfi_delta": qfi_from_root_fidelity(fid0),
            "exact_qfi_spectral": exact_qfi,
            "exact_qfi_delta": exact_qfi_delta,
            "qfi_absolute_error_vs_exact": abs(qfi_from_root_fidelity(fid0) - exact_qfi),
        }]

        for epoch in range(1, ITR_VFE + 1):
            if epoch == int(ITR_VFE * 0.5) + 1:
                optimizer.stepsize = 0.05
            if epoch == int(ITR_VFE * 0.8) + 1:
                optimizer.stepsize = 0.01
            phi = optimizer.step(lambda phi_inner: vfe_loss(phi_inner, theta_star), phi)
            fid_now = float(onp.clip(float(root_overlap(theta_star, phi)), 0.0, 1.0))
            qfi_now = qfi_from_root_fidelity(fid_now)
            trace.append({
                "iteration": epoch,
                "current_root_overlap": fid_now,
                "current_qfi_delta": qfi_now,
                "exact_qfi_spectral": exact_qfi,
                "exact_qfi_delta": exact_qfi_delta,
                "qfi_absolute_error_vs_exact": abs(qfi_now - exact_qfi),
            })
            if fid_now > restart_best_fid:
                restart_best_fid = fid_now
                restart_best_phi = onp.array(phi, copy=True)
                restart_best_epoch = epoch
            if epoch == 1 or epoch % PRINT_EVERY == 0:
                print(f"  VFE restart {attempt+1}/{VFE_RESTARTS} | epoch {epoch:3d} | F_root={fid_now:.8f}, I_delta={qfi_now:.8f}")

        print(f"  VFE restart {attempt+1} 最优F={restart_best_fid:.10f} (epoch={restart_best_epoch})")
        if restart_best_fid > best_fid:
            best_fid = restart_best_fid
            best_phi = restart_best_phi
            best_restart_id = attempt + 1
            best_restart_trace = trace
            best_vfe_epoch = restart_best_epoch

    stage2_sec = time.time() - start_t
    qfi_var = qfi_from_root_fidelity(best_fid)
    qfi_error_exact = abs(qfi_var - exact_qfi)
    qfi_error_delta = abs(qfi_var - exact_qfi_delta)
    save_csv(
        out / "stage2_vfe_qfi_history.csv", best_restart_trace,
        ["iteration", "current_root_overlap", "current_qfi_delta", "exact_qfi_spectral",
         "exact_qfi_delta", "qfi_absolute_error_vs_exact"]
    )
    plot_qfi_history(best_restart_trace, exact_qfi, purity, out / "stage2_qfi_convergence.pdf")

    onp.savez(
        out / "trained_parameters.npz",
        theta=onp.asarray(theta_star, dtype=float),
        phi=onp.asarray(best_phi, dtype=float),
        purity=purity,
        selected_blocks=onp.array(block_ids),
        parameter_count_theta=num_theta,
        parameter_count_phi=num_phi,
        best_vfe_restart=best_restart_id,
        best_vfe_epoch=best_vfe_epoch,
    )

    summary = {
        "purity": purity,
        "target_seed": SEED,
        "target_rho_sha256": rho_sha256,
        "block_sequence": "->".join(block_ids),
        "n_blocks": len(block_ids),
        "n_theta": num_theta,
        "n_phi": num_phi,
        "vqsl_max_epochs": ITR_VQSL,
        "vfe_epochs_per_restart": ITR_VFE,
        "vfe_restarts": VFE_RESTARTS,
        "vqsl_best_restart": best_stage1_restart,
        "vqsl_best_epoch": stage1_epochs_done,
        "C_HS": hs_final,
        "HS_below_1e-3": hs_final < HS_REPORT_TARGET,
        "F_exact_target": exact_fidelity,
        "F_exact_prepared": fidelity_chi_exact,
        "F_VFE_variational": best_fid,
        "I_exact_target": exact_qfi,
        "I_delta_exact_target": exact_qfi_delta,
        "I_exact_prepared": qfi_chi_spectral,
        "I_delta_exact_prepared": qfi_chi_delta,
        "I_delta_variational": qfi_var,
        "QFI_abs_err_vs_exact": qfi_error_exact,
        "QFI_abs_err_vs_delta": qfi_error_delta,
        "VFE_best_restart": best_restart_id,
        "VFE_best_epoch": best_vfe_epoch,
        "time_vqsl_sec": stage1_sec,
        "time_vfe_sec": stage2_sec,
    }
    print("=" * 76)
    print(f"Purity={purity:.2f} | modules={'-'.join(block_ids)}")
    print(f"HS={hs_final:.8e} | F_var={best_fid:.10f}")
    print(f"QFI_exact={exact_qfi:.8f}, QFI_delta_exact={exact_qfi_delta:.8f}, QFI_var={qfi_var:.8f}")
    print(f"QFI abs error against strict exact={qfi_error_exact:.6e}")
    print(f"QFI abs error against exact finite-difference={qfi_error_delta:.6e}")
    print(f"Outputs: {out.resolve()}")
    return summary


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summaries = []
    for p in PURITIES_TO_RUN:
        p = round(float(p), 2)
        if p not in PURITY_BLOCKS:
            raise ValueError(f"没有为纯度 {p:.2f} 指定模块顺序")
        summaries.append(run_one_purity(p))
    if summaries:
        save_csv(OUTPUT_DIR / "all_purities_summary.csv", summaries, list(summaries[0].keys()))
        print("\n所有纯度训练完成，总表:", (OUTPUT_DIR / "all_purities_summary.csv").resolve())


if __name__ == "__main__":
    main()
