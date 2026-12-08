# -*- coding: utf-8 -*-
"""
自适应线路（预先选定的模块序列）梯度方差完整实验
保留原自适应程序的全部23种模板及门顺序；每个模块前缀独立1000次随机初始化。
同时计算纯化HS梯度方差、联合损失theta梯度方差，另附phi联合梯度供诊断。
默认 5 purities × (7+5+5+3+3) = 23 prefixes = 23000 random gradients。
使用Numba态矢量精确伴随微分加速，并在正式计算前自动执行有限差分验证。
运行：pip install numpy numba matplotlib
     python 本文件名.py
可选：python 本文件名.py --verify-pennylane （需pip install pennylane）
快速测试：python 本文件名.py --samples 5 --purities 0.85 --max-blocks 2
"""
from __future__ import annotations
import csv
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from numba import njit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

N_A = 4
N_R = 4
N = N_A + N_R
total_qubits = N  # original template implementation uses this name
DIM_A = 2 ** N_A
DIM_R = 2 ** N_R
DIM = 2 ** N
VFE_LAYERS = 8
DELTA = 0.1
LAMBDA = 0.05
ETA = 0.0001
EPS_FID = 1e-12
SEED_TARGET = 42
SEED_INIT_BASE = 20261129
PURITIES = (0.75, 0.80, 0.85, 0.90, 0.95)
NUM_INITIALIZATIONS = 1000
INIT_STD = 0.05
PRINT_EVERY = 200
OUTPUT_DIR = Path(__file__).resolve().parent / 'adaptive_joint_gradient_results'
PURITY_BLOCKS = {
    0.75: ('S03','C11','C11','C10','C12','C11','C12'),
    0.80: ('S03','C11','C12','S04','C10'),
    0.85: ('S03','C11','C12','C11','C11'),
    0.90: ('S03','C11','C12'),
    0.95: ('S03','C11','C12'),
}
PARAM_GATES = {'RX','RY','RZ','CRX','CRZ'}

# ============================================================
# 2. Original source's EXACT 23 template definitions, unmodified
# ============================================================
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

# ============================================================
# 3. Gate compilation and circuit depth (same order as source)
# ============================================================
GATE_IDS = {"RX": 0, "RY": 1, "RZ": 2, "H": 3,
            "CNOT": 4, "CZ": 5, "CRX": 6, "CRZ": 7}


def compile_preparation(block_ids):
    """Use original block specs; initial H^8 is prepared analytically."""
    names, wires, controls, pids = [], [], [], []
    num_params = 0
    block_specs = []
    for block in block_ids:
        info = build_8qubit_pqc_templates()[block]
        block_specs.extend(info['spec'])
    for op in block_specs:
        name = op[0]
        names.append(GATE_IDS[name])
        wires.append(op[2] if len(op) == 3 else op[1])
        controls.append(op[1] if len(op) == 3 else -1)
        if name in PARAM_GATES:
            pids.append(num_params)
            num_params += 1
        else:
            pids.append(-1)
    return (np.asarray(names, dtype=np.int32),
            np.asarray(wires, dtype=np.int32),
            np.asarray(controls, dtype=np.int32),
            np.asarray(pids, dtype=np.int32), num_params, block_specs)


def compile_vfe():
    """Expand qml.StronglyEntanglingLayers(shape=(8,4,3)) faithfully.

    PennyLane's qml.Rot(a,b,c): RZ(a) -> RY(b) -> RZ(c).
    CNOT ranges for four wires are 1,2,3,1,2,3,1,2.
    """
    names, wires, controls, pids = [], [], [], []
    p = 0
    for layer in range(VFE_LAYERS):
        for local_wire in range(N_R):
            wire = N_A + local_wire
            for type_id in (2, 1, 2):
                names.append(type_id)
                wires.append(wire)
                controls.append(-1)
                pids.append(p)
                p += 1
        shift = 1 + (layer % (N_R - 1))
        for local_wire in range(N_R):
            names.append(GATE_IDS['CNOT'])
            wires.append(N_A + ((local_wire + shift) % N_R))
            controls.append(N_A + local_wire)
            pids.append(-1)
    assert p == VFE_LAYERS * N_R * 3
    return (np.asarray(names, dtype=np.int32),
            np.asarray(wires, dtype=np.int32),
            np.asarray(controls, dtype=np.int32),
            np.asarray(pids, dtype=np.int32), p)


def circuit_resource_counts(gate_ids, wires, controls, initial_h=True):
    depths = [1 if initial_h else 0 for _ in range(N)]
    n1 = N if initial_h else 0
    n2 = 0
    for k, t in enumerate(gate_ids):
        a = int(wires[k])
        b = int(controls[k])
        if b < 0:
            depths[a] += 1
            n1 += 1
        else:
            new_d = max(depths[a], depths[b]) + 1
            depths[a] = depths[b] = new_d
            n2 += 1
    return n1, n2, max(depths)


# ============================================================
# 4. Historical target state, generator and exact references
# ============================================================
REFERENCE_QFI = {
    0.75: 2.2475714141891405,
    0.80: 2.339403790,
    0.85: 2.428274501,
    0.90: 2.514453755,
    0.95: 2.598172930,
}


def make_target_state(purity):
    rng = np.random.RandomState(SEED_TARGET)
    rng.randint(0, 10_000_000)  # historical target-state RNG consumption
    vector = rng.randn(DIM_A) + 1j * rng.randn(DIM_A)
    vector = vector / np.linalg.norm(vector)
    factor = np.sqrt((DIM_A * purity - 1) / (DIM_A - 1))
    rho = factor * np.outer(vector, vector.conj()) + (1 - factor) * np.eye(DIM_A) / DIM_A
    return np.ascontiguousarray(rho.astype(np.complex128))


def exact_qfi_target(rho):
    z = np.array([[1, 0], [0, -1]], dtype=complex)
    h = np.zeros((DIM_A, DIM_A), dtype=complex)
    for a in range(N_A):
        op = np.array([[1.]], dtype=complex)
        for b in range(N_A):
            op = np.kron(op, z if a == b else np.eye(2))
        h = h + op / 2
    eigenvalues, v = np.linalg.eigh(rho)
    h1 = v.conj().T @ h @ v
    numerator = (eigenvalues[:, None] - eigenvalues[None, :]) ** 2
    denominator = eigenvalues[:, None] + eigenvalues[None, :]
    return float(np.sum(np.divide(2 * numerator * np.abs(h1) ** 2, denominator,
                                out=np.zeros_like(numerator), where=denominator > 1e-12)).real)


def phase_of_evolution():
    values = np.empty(DIM, dtype=np.complex128)
    for i in range(DIM):
        a = i >> N_R
        ones = int(a).bit_count()
        h = 0.5 * (N_A - 2 * ones)
        values[i] = np.exp(-1j * DELTA * h)
    return values


# ============================================================
# 5. Exact adjoint differentiation accelerated with Numba
# ============================================================
@njit(cache=True)
def apply_gate(src, dst, gate, target, control, angle, reverse=False):
    """Act on one statevector, using PennyLane wire ordering (w0 = MSB).

    Supported: RX, RY, RZ, H, CNOT, CZ, CRX, CRZ.
    """
    target_bit = 1 << (N - target - 1)
    control_bit = 0 if control < 0 else 1 << (N - control - 1)
    c = np.cos(angle / 2)
    s = np.sin(angle / 2)
    if reverse:
        s = -s
    for i in range(DIM):
        if i & target_bit:
            continue
        j = i | target_bit
        a = src[i]
        b = src[j]
        active = (control < 0 or bool(i & control_bit))
        if gate == 3:  # Hadamard
            dst[i] = (a + b) * (1 / np.sqrt(2))
            dst[j] = (a - b) * (1 / np.sqrt(2))
        elif gate == 4:  # CNOT
            if active:
                dst[i], dst[j] = b, a
            else:
                dst[i], dst[j] = a, b
        elif gate == 5:  # CZ
            if active:
                dst[i], dst[j] = a, -b
            else:
                dst[i], dst[j] = a, b
        elif not active:
            dst[i], dst[j] = a, b
        elif gate == 0 or gate == 6:  # RX / CRX
            dst[i] = c * a - 1j * s * b
            dst[j] = -1j * s * a + c * b
        elif gate == 1:  # RY
            dst[i] = c * a - s * b
            dst[j] = s * a + c * b
        elif gate == 2 or gate == 7:  # RZ / CRZ
            dst[i] = (c - 1j * s) * a
            dst[j] = (c + 1j * s) * b


@njit(cache=True)
def forward_circuit(initial_state, theta, kinds, wires, controls, param_ids):
    state_history = np.empty((len(kinds) + 1, DIM), dtype=np.complex128)
    state_history[0, :] = initial_state
    for k in range(len(kinds)):
        angle = theta[param_ids[k]] if param_ids[k] >= 0 else 0.0
        apply_gate(state_history[k], state_history[k+1], kinds[k],
                   wires[k], controls[k], angle, False)
    return state_history


@njit(cache=True)
def inverse_circuit(state, theta, kinds, wires, controls, param_ids):
    current = state.copy()
    for k in range(len(kinds) - 1, -1, -1):
        new_state = np.empty(DIM, dtype=np.complex128)
        angle = theta[param_ids[k]] if param_ids[k] >= 0 else 0.0
        apply_gate(current, new_state, kinds[k], wires[k], controls[k], angle, True)
        current = new_state
    return current


@njit(cache=True)
def backprop(initial_lambda, states, theta, kinds, wires, controls, param_ids):
    lam = initial_lambda.copy()
    gradients = np.zeros(len(theta), dtype=np.float64)
    for k in range(len(kinds) - 1, -1, -1):
        gtype = kinds[k]
        p = param_ids[k]
        target_bit = 1 << (N - wires[k] - 1)
        control_bit = (1 << (N - controls[k] - 1)) if controls[k] >= 0 else 0
        if p >= 0:
            dval = 0.0
            for i in range(DIM):
                if i & target_bit:
                    continue
                if controls[k] >= 0 and not (i & control_bit):
                    continue
                j = i | target_bit
                a = states[k+1, i]
                b = states[k+1, j]
                if gtype == 0 or gtype == 6:  # RX, CRX: -i X/2 times after
                    di, dj = -0.5j * b, -0.5j * a
                elif gtype == 1:  # RY: -i Y/2 times after
                    di, dj = -0.5 * b, +0.5 * a
                else:  # RZ, CRZ
                    di, dj = -0.5j * a, +0.5j * b
                dval += 2.0 * np.real(np.conj(lam[i]) * di + np.conj(lam[j]) * dj)
            gradients[p] = dval
        old_lam = np.empty(DIM, dtype=np.complex128)
        angle = theta[p] if p >= 0 else 0.0
        apply_gate(lam, old_lam, gtype, wires[k], controls[k], angle, True)
        lam = old_lam
    return gradients


@njit(cache=True)
def loss_grads(theta, phi, rho, phase, pk, pw, pc, pp, fk, fw, fc, fp, nblocks):
    """Return C_HS, F_var, L_joint, grad_theta_HS, grad_theta_joint, grad_phi_joint.

    z = <psi|(U_delta on A tensor V(phi) on R)|psi>.
    F = sqrt(|z|^2+EPS_FID) (matches original qml.probs & sqrt).

    For dC = 2 Re <lambda | dpsi>:
      lambda_HS = 2 [(rho_A-rho_target) tensor I] psi
      lambda_F  = [z* W psi + z W^dag psi]/(2F)

    For phi: lambda_phi_end = -(LAMBDA*z/(2F)) psi.
    """
    psi0 = np.empty(DIM, dtype=np.complex128)
    psi0[:] = (1.0 / np.sqrt(DIM)) + 0.0j  # H^8|0^8>
    prep_hist = forward_circuit(psi0, theta, pk, pw, pc, pp)
    psi = prep_hist[-1].copy()
    shaped = psi.reshape((DIM_A, DIM_R))
    chi = shaped @ shaped.conj().T
    err = chi - rho
    hs = float(np.real(np.trace(err @ err)))
    lambda_hs = (2 * (err @ shaped)).reshape(DIM)

    # U_delta on the system, followed by VFE on the ancilla
    init_vfe = phase * psi
    vfe_hist = forward_circuit(init_vfe, phi, fk, fw, fc, fp)
    wpsi = vfe_hist[-1].copy()
    z = np.vdot(psi, wpsi)
    f_var = np.sqrt(np.real(z * np.conj(z)) + EPS_FID)

    # W^dag psi = (U_delta^dag tensor V_R^dag)psi
    vdag_psi = inverse_circuit(psi, phi, fk, fw, fc, fp)
    wdag_psi = np.conj(phase) * vdag_psi

    lambda_f = (np.conj(z) * wpsi + z * wdag_psi) / (2.0 * f_var)
    lambda_joint = lambda_hs - LAMBDA * lambda_f

    g_hs = backprop(lambda_hs, prep_hist, theta, pk, pw, pc, pp)
    g_joint = backprop(lambda_joint, prep_hist, theta, pk, pw, pc, pp)

    lambda_phi = -LAMBDA * z * psi / (2.0 * f_var)
    g_phi = backprop(lambda_phi, vfe_hist, phi, fk, fw, fc, fp)

    total_loss = hs - LAMBDA * f_var + ETA * nblocks
    return hs, f_var, total_loss, g_hs, g_joint, g_phi


# ============================================================
# 6. Verification against numerical differences / PennyLane
# ============================================================

def finite_difference_checks(vfe_spec):
    rng = np.random.default_rng(20261129)
    pk, pw, pc, pp, n, _ = compile_preparation(("S03", "C11"))
    fk, fw, fc, fp, num_phi = vfe_spec
    rho = make_target_state(0.85)
    phase = phase_of_evolution()
    theta = rng.normal(0, 0.05, size=n)
    phi = rng.normal(0, 0.05, size=num_phi)
    result = loss_grads(theta, phi, rho, phase, pk, pw, pc, pp, fk, fw, fc, fp, 2)
    hs, _, joint, hs_grad, joint_grad, phi_grad = result
    h = 1.0e-6
    for tag, grad, inds in [
        ('HS theta', hs_grad, rng.choice(n, 8, replace=False)),
        ('joint theta', joint_grad, rng.choice(n, 8, replace=False)),
        ('joint phi', phi_grad, rng.choice(num_phi, 8, replace=False))
    ]:
        maxdiff = 0.0
        for i in inds:
            ta, tb = theta.copy(), theta.copy()
            pa, pb = phi.copy(), phi.copy()
            if tag.endswith('phi'):
                pa[i] += h
                pb[i] -= h
            else:
                ta[i] += h
                tb[i] -= h
            ra = loss_grads(ta, pa, rho, phase, pk, pw, pc, pp, fk, fw, fc, fp, 2)
            rb = loss_grads(tb, pb, rho, phase, pk, pw, pc, pp, fk, fw, fc, fp, 2)
            measured = (ra[0] - rb[0]) / (2*h) if tag == 'HS theta' else (ra[2] - rb[2]) / (2*h)
            maxdiff = max(maxdiff, abs(measured - grad[i]))
        print(f'  [梯度自检] {tag}: 最大差值 {maxdiff:.3e}')
        if not np.isfinite(maxdiff) or maxdiff > 2e-6:
            raise RuntimeError(f'Failed gradient check for {tag}, max diff {maxdiff}')
    print(f'  [梯度自检] C_HS={hs:.9f}, Joint={joint:.9f} | 通过')


def pennylane_check(vfe_spec):
    """Optional direct comparison of original PennyLane QNodes, full HS and joint derivatives."""
    import pennylane as qml
    from pennylane import numpy as pnp
    purity = 0.85
    theta_spec = ("S03", "C11")
    pk, pw, pc, pp, n, _ = compile_preparation(theta_spec)
    fk, fw, fc, fp, nphi = vfe_spec
    rho = make_target_state(purity)
    phase = phase_of_evolution()
    rng = np.random.default_rng(31981)
    a = rng.normal(0.0, INIT_STD, size=n)
    b = rng.normal(0.0, INIT_STD, size=(VFE_LAYERS, N_R, 3))
    theta = pnp.array(a, requires_grad=True)
    phi = pnp.array(b, requires_grad=True)
    pool = build_gate_pool()
    lookup = {x['template_id']: x for x in pool}
    ops = []
    for key in theta_spec:
        for op in lookup[key]['spec']:
            ops.append(op)
    def ansatz(th):
        for w in range(N):
            qml.Hadamard(wires=w)
        p = 0
        for op in ops:
            if op[0] in PARAM_GATES:
                name = op[0]
                if name == 'RX': qml.RX(th[p], wires=op[1])
                elif name == 'RY': qml.RY(th[p], wires=op[1])
                elif name == 'RZ': qml.RZ(th[p], wires=op[1])
                elif name == 'CRX': qml.CRX(th[p], wires=[op[1], op[2]])
                elif name == 'CRZ': qml.CRZ(th[p], wires=[op[1], op[2]])
                p += 1
            elif op[0] == 'H': qml.Hadamard(wires=op[1])
            elif op[0] == 'CNOT': qml.CNOT(wires=[op[1], op[2]])
            elif op[0] == 'CZ': qml.CZ(wires=[op[1], op[2]])
    dev = qml.device('default.qubit', wires=N)
    Hdiag = np.diag(phase.reshape(DIM_A, DIM_R)[:, 0])
    @qml.qnode(dev, interface='autograd', diff_method='backprop')
    def rho_a(th):
        ansatz(th)
        return qml.density_matrix(wires=list(range(N_A)))
    @qml.qnode(dev, interface='autograd', diff_method='backprop')
    def overlap(th, ph):
        ansatz(th)
        qml.QubitUnitary(Hdiag, wires=list(range(N_A)))
        qml.StronglyEntanglingLayers(ph, wires=list(range(N_A,N)))
        qml.adjoint(ansatz)(th)
        return qml.probs(wires=range(N))
    target = pnp.array(rho, requires_grad=False)
    def losses(th, ph):
        c = rho_a(th)
        hs_val = pnp.real(pnp.trace((c-target)@(c-target)))
        fid = pnp.sqrt(overlap(th, ph)[0] + EPS_FID)
        return hs_val - LAMBDA*fid
    def pure_hs(th):
        c = rho_a(th)
        return pnp.real(pnp.trace((c-target)@(c-target)))
    grad_hs = np.asarray(qml.grad(pure_hs)(theta))
    grad_joint = np.asarray(qml.grad(losses, argnum=0)(theta,phi))
    grad_phi = np.asarray(qml.grad(losses, argnum=1)(theta,phi)).reshape(-1)
    fast = loss_grads(a,b.reshape(-1),rho,phase,pk,pw,pc,pp,fk,fw,fc,fp,2)
    errors = [np.max(np.abs(grad_hs-fast[3])),
              np.max(np.abs(grad_joint-fast[4])),
              np.max(np.abs(grad_phi-fast[5]))]
    print('[PennyLane 检验] max gradient discrepancies:', errors)
    if max(errors)>1e-7:
        raise RuntimeError('PennyLane and fast gradients do not match.')


# ============================================================
# 7. Statistics and plotting
# ============================================================
def stats_of_gradient(grads):
    varj = np.var(grads, axis=0, ddof=1)
    return (float(np.mean(varj)),
            float(np.sqrt(np.mean(grads**2))),
            float(np.median(varj)),
            int(np.sum(varj < 1e-14)),
            varj)


def save_csv(path, rows, headers):
    with open(path, 'w', newline='', encoding='utf-8-sig') as fp:
        writer = csv.DictWriter(fp, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def make_plots(rows, output_dir):
    # Only runs after all available groups are summarized.
    plt.rcParams.update({
        'font.family': 'serif',
        'mathtext.fontset': 'dejavuserif',
        'axes.labelsize': 16,
        'xtick.labelsize': 13,
        'ytick.labelsize': 13,
        'legend.fontsize': 11,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    })
    purities = sorted(set(r['purity'] for r in rows))
    for x_axis, name, xlabel in [
        ('blocks_K','gradient_variance_vs_blocks','Number of adaptive blocks $K$'),
        ('preparation_depth','gradient_variance_vs_depth','Purification circuit depth')
    ]:
        fig, axs = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=220)
        for ax, key, heading in zip(axs,
                                   ('hs_gradient_variance','joint_gradient_variance'),
                                   ('(a) HS gradient variance','(b) Joint gradient variance')):
            for idx, purity in enumerate(purities):
                selected = sorted((r for r in rows if r['purity'] == purity),
                                  key=lambda r: r[x_axis])
                if not selected:
                    continue
                ax.plot([r[x_axis] for r in selected],
                        [r[key] for r in selected],
                        marker=('o','s','^','D','v')[idx], linewidth=2.0,
                        markersize=6, markerfacecolor='white',
                        label=fr'$P={purity:.2f}$')
            ax.set_yscale('log')
            ax.set_xlabel(xlabel)
            ax.set_ylabel('Mean gradient variance')
            ax.set_title(heading, fontsize=16)
            ax.grid(alpha=0.25, linestyle='--')
            ax.legend(frameon=False, loc='best')
        fig.tight_layout(w_pad=2.0)
        fig.savefig(output_dir / f'{name}.pdf', bbox_inches='tight')
        fig.savefig(output_dir / f'{name}.png', dpi=260, bbox_inches='tight')
        plt.close(fig)


def run_one(purity, k, samples, vfe_spec, output_dir, overwrite=False):
    blocks = PURITY_BLOCKS[purity][:k]
    pk, pw, pc, pp, ntheta, _ = compile_preparation(blocks)
    fk, fw, fc, fp, nphi = vfe_spec
    rho = make_target_state(purity)
    phase = phase_of_evolution()
    expected = REFERENCE_QFI[purity]
    measured = exact_qfi_target(rho)
    if abs(measured - expected) > 1e-6:
        raise RuntimeError(f'P={purity} target mismatch: QFI {measured} != {expected}')
    rho_hash = hashlib.sha256(rho.tobytes()).hexdigest()
    folder = output_dir / f'P_{purity:.2f}' / f'K_{k:02d}'
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / 'gradient_samples.npz'
    seed = SEED_INIT_BASE + 1000 * int(round(purity*100)) + k
    signature = hashlib.sha256(json.dumps({
        'purity': purity,'k':k, 'blocks':list(blocks),
        'samples': samples, 'init_std':INIT_STD, 'seed':seed,
        'lambda':LAMBDA, 'eta':ETA,'delta':DELTA,
        'VFE_LAYERS':VFE_LAYERS,
    }, sort_keys=True).encode()).hexdigest()
    start = time.time()
    if archive.is_file() and not overwrite:
        with np.load(archive) as f:
            if str(f['signature']) == signature:
                ghs = f['grads_hs']
                gj = f['grads_joint']
                gphi = f['grads_phi_joint']
                hs_vals = f['hs']
                fid_vals = f['fidelity']
                print(f'[缓存] P={purity:.2f} K={k}，读取已有 {samples} 次梯度')
            else:
                archive.unlink()
                ghs = gj = gphi = hs_vals = fid_vals = None
    else:
        ghs = gj = gphi = hs_vals = fid_vals = None
    if ghs is None:
        rng = np.random.default_rng(seed)
        ghs = np.empty((samples, ntheta), dtype=np.float64)
        gj = np.empty((samples, ntheta), dtype=np.float64)
        gphi = np.empty((samples, nphi), dtype=np.float64)
        hs_vals = np.empty(samples, dtype=np.float64)
        fid_vals = np.empty(samples, dtype=np.float64)
        for r in range(samples):
            theta = rng.normal(0, INIT_STD, size=ntheta)
            phi = rng.normal(0, INIT_STD, size=nphi)
            hs, fid, _, a, b, c = loss_grads(theta,phi,rho,phase,
                                             pk,pw,pc,pp,fk,fw,fc,fp,k)
            ghs[r], gj[r], gphi[r] = a,b,c
            hs_vals[r] = hs
            fid_vals[r] = fid
            if (r+1) % PRINT_EVERY == 0 or r+1 == samples:
                print(f'    P={purity:.2f} K={k}/{len(PURITY_BLOCKS[purity])}'
                      f'  {r+1}/{samples}, HS={hs:.4g}, F={fid:.5g}', flush=True)
        np.savez_compressed(archive, signature=signature, grads_hs=ghs,
                            grads_joint=gj, grads_phi_joint=gphi,
                            hs=hs_vals, fidelity=fid_vals)
    hs_v, hs_rms, hs_median, hs_near0, v1 = stats_of_gradient(ghs)
    j_v, j_rms, j_median, j_near0, v2 = stats_of_gradient(gj)
    ph_v, ph_rms, ph_median, ph_near0, v3 = stats_of_gradient(gphi)
    save_csv(folder / 'per_parameter_variance.csv', [
        {'parameter_index': i,
         'hs_variance':v1[i],
         'joint_variance':v2[i]}
        for i in range(ntheta)], ['parameter_index','hs_variance','joint_variance'])
    n1,n2,depth = circuit_resource_counts(pk,pw,pc,initial_h=True)
    result = {
        'purity':purity,
        'blocks_K':k,
        'sequence':'-'.join(blocks),
        'preparation_depth':depth,
        'one_qubit_gates':n1,
        'two_qubit_gates':n2,
        'theta_params':ntheta,
        'phi_params':nphi,
        'initializations':samples,
        'init_std':INIT_STD,
        'hs_gradient_variance':hs_v,
        'joint_gradient_variance':j_v,
        'phi_joint_gradient_variance':ph_v,
        'hs_gradient_rms':hs_rms,
        'joint_gradient_rms':j_rms,
        'phi_joint_gradient_rms':ph_rms,
        'hs_variance_median':hs_median,
        'joint_variance_median':j_median,
        'hs_near_zero_param_count':hs_near0,
        'joint_near_zero_param_count':j_near0,
        'hs_initial_mean':float(np.mean(hs_vals)),
        'fidelity_initial_mean':float(np.mean(fid_vals)),
        'target_exact_qfi':measured,
        'target_rho_sha256':rho_hash,
        'elapsed_seconds':time.time()-start,
    }
    return result


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Adaptive joint gradient variance experiment')
    parser.add_argument('--samples',type=int,default=NUM_INITIALIZATIONS,
                        help='Random initializations per (purity,prefix), default=1000')
    parser.add_argument('--purities',nargs='+',type=float,default=list(PURITIES),
                        help='Target purities, default all five')
    parser.add_argument('--max-blocks',type=int,default=100,
                        help='Limit number of blocks per purity (for smoke testing)')
    parser.add_argument('--output',type=Path,default=OUTPUT_DIR)
    parser.add_argument('--overwrite',action='store_true')
    parser.add_argument('--verify-pennylane',action='store_true',
                        help='Compare against original PennyLane QNode gradient')
    args = parser.parse_args()
    if args.samples < 2:
        raise ValueError('Need at least two independent random initializations.')
    args.output.mkdir(parents=True,exist_ok=True)
    for p in args.purities:
        if round(float(p),2) not in PURITY_BLOCKS:
            raise ValueError(f'Unknown purity {p}')
    vfe_spec = compile_vfe()
    print('>>> Verifying adjoint gradients with finite differences ...',flush=True)
    finite_difference_checks(vfe_spec)
    if args.verify_pennylane:
        pennylane_check(vfe_spec)
    rows = []
    for p in args.purities:
        p=round(float(p),2)
        for k in range(1,min(len(PURITY_BLOCKS[p]),args.max_blocks)+1):
            print(f'>>> P={p:.2f}, K={k}, blocks={PURITY_BLOCKS[p][:k]}',flush=True)
            rows.append(run_one(p,k,args.samples,vfe_spec,args.output,args.overwrite))
            save_csv(args.output / 'adaptive_gradient_summary.csv',rows,list(rows[0].keys()))
    make_plots(rows,args.output)
    with open(args.output / 'run_info.json','w',encoding='utf-8') as file:
        json.dump({'num_qubits':N,'vfe_layers':VFE_LAYERS,'delta':DELTA,
                   'lambda':LAMBDA,'eta':ETA,'purities':args.purities,
                   'samples':args.samples,'init_std':INIT_STD,
                   'selected_sequences':{str(k):list(v) for k,v in PURITY_BLOCKS.items()},
                   'note':'These are random-initialization gradients on frozen selected prefixes, not online ADAPT search gradients.'},
                  file,indent=2,ensure_ascii=False)
    print(f'\n>>> Finished {len(rows)} groups. Output: {args.output.resolve()}')


if __name__ == '__main__':
    main()
