# -*- coding: utf-8 -*-
"""
RE-ADAPT-VQA: 全量23候选模块自适应搜索 + 输入态退极化扰动敏感性实验

依据用户提供的 RE_ADAPT_VQA_QFI_exact_matched(1).py 修改。
对于 P=(.75,.80,.85,.90,.95) 与 eps=(0,.01,...,.05) 的30组条件：
  1. 使用同一个历史参考随机纯态 |psi> 生成 rho_P （epsilon=0 的精确QFI为2点几）；
  2. 引入全局退极化 rho_(P,eps)=(1-eps)*rho_P+eps*I/16；
  3. 对每组 (P,eps) 从空线路开始，重新对全部23模板做梯度评分，
     对Top-6分别联合训练250轮；最多接受10块；
  4. 在最终所选结构上联合微调500轮，同时更新纯化参数theta和VFE参数phi；
     微调结束直接用当前联合优化的根重叠模计算QFI，无额外冻结theta的VFE训练；
  5. 输出扰动态严格SLD-QFI、精确FD-QFI、联合优化的变分FD-QFI、HS、误差、模块顺序、用时和图表。

注意：epsilon=0 的严格QFI匹配历史参考值；epsilon>0 的真实QFI因物理态改变而下降。
本实验是“扰动输入态后重新完整自适应搜索”，不是不重新训练的硬件制备噪声测试。

依赖：pip install pennylane scipy matplotlib
正式运行：python "RE_ADAPT_退极化扰动_30组完整搜索_QFI.py"
只验证参考态：python "RE_ADAPT_退极化扰动_30组完整搜索_QFI.py" --validate-only
很小的功能冒烟测试：python "RE_ADAPT_退极化扰动_30组完整搜索_QFI.py" --smoke-test
提示：正式全量实验包含大量8比特梯度和联合优化计算，支持按完成的条件断点续跑。
注意：未对phi单独做变分保真度最大化，因此联合优化得到的F_var可能低于真正Uhlmann根保真度，进而导致FD-QFI偏高。
"""

from __future__ import annotations
import argparse
import csv
import hashlib
import json
import time
import traceback
from dataclasses import dataclass, asdict, replace
from pathlib import Path

import numpy as onp
import pennylane as qml
from pennylane import numpy as np
import scipy.linalg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 与原始脚本一致的符号、比特排列和设备；目标态随机数与设备随机数彻底隔离
num_qubits_A = 4
num_qubits_R = 4
total_qubits = num_qubits_A + num_qubits_R
wires_A = list(range(num_qubits_A))
wires_R = list(range(num_qubits_A, total_qubits))
dim = 2 ** num_qubits_A
VFE_LAYERS = 8
shape_VFE = qml.StronglyEntanglingLayers.shape(n_layers=VFE_LAYERS, n_wires=num_qubits_R)

@dataclass(frozen=True)
class Config:
    purities: tuple = (0.75, 0.80,0.85,0.90,0.95)
    epsilons: tuple = (0.01,0.03,0.05)
    state_seed: int = 42
    legacy_rng_draw_max: int = 10_000_000
    delta: float = 0.1
    max_layers: int = 10
    topk_candidates: int = 6
    initial_param_value: float = 0.001
    candidate_epochs: int = 250
    final_joint_epochs: int = 550
    lr_opt: float = 0.01
    lambda_weak: float = 0.05
    eta_depth: float = 1e-4
    accept_tol: float = 1e-7
    hs_target: float = 1e-3
    feasible_check_every: int = 10
    vfe_layers: int = 8
    fid_eps: float = 1e-12

HISTORICAL_QFI = {
    0.75: 2.247571414,
    0.80: 2.339403790,
    0.85: 2.428274501,
    0.90: 2.514453755,
    0.95: 2.598172930,
}


def historical_pure_state(seed=42, legacy_rng_draw_max=10_000_000):
    """独立RandomState：复现旧版default.qubit曾经消耗的1次全局随机整数。"""
    rng = onp.random.RandomState(seed)
    discarded = int(rng.randint(0, legacy_rng_draw_max))
    psi = rng.randn(dim) + 1j*rng.randn(dim)
    psi = onp.asarray(psi/onp.linalg.norm(psi), dtype=complex)
    return psi, discarded


def generator_h1():
    z = onp.array([[1,0],[0,-1]], dtype=complex)
    identity = onp.eye(2, dtype=complex)
    h = onp.zeros((dim,dim), dtype=complex)
    for q in range(num_qubits_A):
        term = onp.eye(1, dtype=complex)
        for k in range(num_qubits_A):
            term = onp.kron(term, z if k == q else identity)
        h += 0.5*term
    return h


def exact_sld_qfi(rho, h):
    vals, vecs = onp.linalg.eigh(onp.asarray(rho, complex))
    vals = onp.maximum(onp.real(vals), 0.)
    h_eig = vecs.conj().T @ h @ vecs
    dif = vals[:,None] - vals[None,:]
    den = vals[:,None] + vals[None,:]
    coeff = onp.zeros_like(den, dtype=float)
    onp.divide(2.*dif**2, den, out=coeff, where=den > 1e-12)
    return float(onp.real(onp.sum(coeff*onp.abs(h_eig)**2)))


def root_fidelity_exact(a, b):
    sq = scipy.linalg.sqrtm(onp.asarray(a,complex))
    m = sq@onp.asarray(b,complex)@sq
    m = (m+m.conj().T)/2
    val = float(onp.real(onp.trace(scipy.linalg.sqrtm(m))))
    return float(onp.clip(val, 0., 1.))


def qfi_fd(fid, delta):
    return 8.*(1.-float(onp.clip(fid, 0., 1.)))/(delta**2)


def target_family(psi, p, eps):
    """P是未扰动纯度；epsilon改变真实混合权重，因此实际纯度不再等于P。"""
    a = float(onp.sqrt((dim*p-1)/(dim-1)))
    ideal = a*onp.outer(psi,psi.conj())+(1-a)*onp.eye(dim)/dim
    pert = (1-eps)*ideal+eps*onp.eye(dim)/dim
    return onp.asarray(ideal,complex), onp.asarray(pert,complex), a


def analytic_qfi_for_family(psi, h, mix_a):
    """独立校验：对于 a|psi><psi|+(1-a)I/16，F_Q=32a²/(1+7a)Var_psi(H)。"""
    mu = float(onp.real(onp.vdot(psi,h@psi)))
    mu2 = float(onp.real(onp.vdot(psi,h@h@psi)))
    return float(32.*mix_a**2/(1.+7.*mix_a)*(mu2-mu**2))


def purity_of(rho):
    return float(onp.real(onp.trace(rho@rho)))


def save_rows(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    all_keys=[]
    for row in rows:
        for k in row:
            if k not in all_keys:
                all_keys.append(k)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=all_keys)
        writer.writeheader()
        writer.writerows(rows)


def read_one_csv_row(path):
    with path.open('r',encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=1:
        raise ValueError('结果CSV应包含且仅包含一条：'+str(path))
    return rows[0]


def as_float(value):
    return float(onp.asarray(value))

# -----------------------------------------------------------------------------
# 以下23种候选模板、具体门顺序、模块参数切片：直接复制自用户上传的原RE-ADAPT代码
# -----------------------------------------------------------------------------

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




# -----------------------------------------------------------------------------
# 每个扰动条件重新创建QNode闭包，避免复用其他目标态的 rho / U_x
# -----------------------------------------------------------------------------

def run_full_adapt_case(cfg, purity, epsilon, rho, h1, ux, f_exact, qfi_exact,
                        qfi_fd_exact, case_dir, config_hash):
    start_time=time.time()
    device=qml.device('default.qubit', wires=total_qubits, seed=1234)
    target_purity=purity_of(rho)
    target_rho=np.array(rho,requires_grad=False)
    U_x=np.array(ux,requires_grad=False)

    @qml.qnode(device,interface='autograd',diff_method='backprop')
    def reduced_dm_qnode(theta,ops):
        ansatz_RE_ADAPT(ops,theta)
        return qml.density_matrix(wires=wires_A)

    @qml.qnode(device,interface='autograd',diff_method='backprop')
    def overlap_qnode(theta,phi,ops):
        ansatz_RE_ADAPT(ops,theta)
        qml.QubitUnitary(U_x,wires=wires_A)
        ansatz_VFE(phi)
        def wrapped_ansatz(v):
            ansatz_RE_ADAPT(ops,v)
        qml.adjoint(wrapped_ansatz)(theta)
        return qml.probs(wires=range(total_qubits))

    def full_hs(theta,ops):
        chi=reduced_dm_qnode(theta,ops)
        return (np.real(np.trace(chi@chi))
                -2.0*np.real(np.trace(chi@target_rho))
                +target_purity)

    def variational_fid(theta,phi,ops):
        probs=overlap_qnode(theta,phi,ops)
        return np.sqrt(probs[0]+cfg.fid_eps)

    def joint_loss(theta,phi,ops):
        # D=模块数量，并非物理门深度；对于单个候选参数训练为常数
        return full_hs(theta,ops) - cfg.lambda_weak*variational_fid(theta,phi,ops) + cfg.eta_depth*len(ops)

    def metrics(theta,phi,ops):
        hs=as_float(full_hs(theta,ops))
        f=as_float(variational_fid(theta,phi,ops))
        f=float(onp.clip(f,0.,1.))
        joint=hs-cfg.lambda_weak*f+cfg.eta_depth*len(ops)
        if not onp.isfinite(hs+f+joint):
            raise FloatingPointError(f'训练结果包含NaN或Inf: HS={hs}, F={f}, loss={joint}')
        return {'hs':hs,'fid':f,'loss':joint}

    def optimize_joint(ops,initial_theta,initial_phi,epochs):
        theta=np.array(initial_theta,requires_grad=True)
        phi=np.array(initial_phi,requires_grad=True)
        optim=qml.AdamOptimizer(stepsize=cfg.lr_opt)
        best_theta=onp.array(theta,copy=True)
        best_phi=onp.array(phi,copy=True)
        best_m=metrics(theta,phi,ops)
        # 选取的是更新后同一时刻的参数与损失，避免原代码将更新前cost和更新后参数错配
        for epoch in range(epochs):
            if epoch==int(0.6*epochs):
                optim.stepsize=cfg.lr_opt*0.5
            if epoch==int(0.85*epochs):
                optim.stepsize=cfg.lr_opt*0.2
            (theta,phi),_=optim.step_and_cost(lambda t,v:joint_loss(t,v,ops),theta,phi)
            if (epoch+1)%cfg.feasible_check_every==0 or epoch+1==epochs:
                m=metrics(theta,phi,ops)
                if m['loss']<best_m['loss']:
                    best_theta=onp.array(theta,copy=True)
                    best_phi=onp.array(phi,copy=True)
                    best_m=m
        return np.array(best_theta,requires_grad=True),np.array(best_phi,requires_grad=True),best_m

    # 全部条件从0个候选块开始，不能承接上一实验的任何选块或纯化参数
    current_ops=[]
    theta=np.array([],requires_grad=True)
    phi=np.zeros(shape_VFE,requires_grad=True)
    accepted_ids=[]
    candidate_rows=[]
    block_rows=[]

    init=metrics(theta,phi,current_ops)
    print(f'初始HS={init["hs"]:.5e} | 初始F={init["fid"]:.7f}',flush=True)
    grad_theta=qml.grad(joint_loss,argnum=0)

    for growth in range(1,cfg.max_layers+1):
        old_n=int(len(theta))
        scores=[]
        for g in gate_pool:           # 23种候选全部评分，非预先指定结构
            n=g['num_params']
            ops=current_ops+[(g,old_n,n)]
            ext=np.array([cfg.initial_param_value]*n,requires_grad=True)
            test=np.array(np.concatenate([theta,ext]),requires_grad=True)
            grads=grad_theta(test,phi,ops)
            gnew=onp.asarray(grads)[old_n:old_n+n]
            score=float(onp.linalg.norm(gnew)/onp.sqrt(n))
            if not onp.isfinite(score):
                raise FloatingPointError('候选梯度非有限数: '+g['template_id'])
            scores.append((score,g))
        scores.sort(key=lambda item:item[0],reverse=True)
        top=scores[:min(cfg.topk_candidates,len(scores))]
        print(f' Block {growth}/{cfg.max_layers}, Top-K: '
              + ', '.join(f'{g["template_id"]}:{s:.3e}' for s,g in top),flush=True)

        best=None
        best_m=None
        old=metrics(theta,phi,current_ops)
        for rank,(score,g) in enumerate(top,1):
            n=g['num_params']
            candidate_ops=current_ops+[(g,old_n,n)]
            cand_theta=np.array(np.concatenate([theta,
                 np.array([cfg.initial_param_value]*n,requires_grad=True)]),requires_grad=True)
            cand_phi=np.array(phi,requires_grad=True)
            fit_theta,fit_phi,fit_m=optimize_joint(candidate_ops,cand_theta,cand_phi,cfg.candidate_epochs)
            row={'block_step':growth,'rank_in_topk':rank,'template_id':g['template_id'],
                 'gradient_score':score,'candidate_hs':fit_m['hs'],'candidate_fid':fit_m['fid'],
                 'candidate_joint_loss':fit_m['loss'],'parameter_count':n}
            candidate_rows.append(row)
            print(f'    rank {rank} {g["template_id"]}: HS={fit_m["hs"]:.3e},'
                  f' F={fit_m["fid"]:.8f}, loss={fit_m["loss"]:+.7f}',flush=True)
            if best_m is None or fit_m['loss']<best_m['loss']:
                best=(g,candidate_ops,fit_theta,fit_phi,rank)
                best_m=fit_m

        if best is None or not (best_m['loss'] < old['loss']-cfg.accept_tol):
            print(f'  未产生足够的联合损失改善，终止结构增长（block step {growth}）',flush=True)
            break
        g,current_ops,theta,phi,selected_rank=best
        accepted_ids.append(g['template_id'])
        block_rows.append({'block_step':growth,'template_id':g['template_id'],
                           'topk_rank':selected_rank,'hs':best_m['hs'],
                           'fid':best_m['fid'],'joint_loss':best_m['loss'],
                           'total_params':len(theta)})
        print(f'  接受 {g["template_id"]}, 已选序列: {accepted_ids}',flush=True)
        save_rows(case_dir/'accepted_blocks.csv',block_rows)
        save_rows(case_dir/'candidate_trials.csv',candidate_rows)
        # 不使用目标态的精确保真度/精确QFI控制提前停止

    save_rows(case_dir/'candidate_trials.csv',candidate_rows)
    if not accepted_ids:
        raise RuntimeError('没有接受任何候选模块，无法完成最终联合优化；该条件必须标记失败，不能暗中丢弃。')

    print(f'  最终结构：{accepted_ids}；开始联合微调 {cfg.final_joint_epochs} 轮',flush=True)
    theta,phi,mjoint=optimize_joint(current_ops,theta,phi,cfg.final_joint_epochs)
    print(f'  联合微调完毕：HS={mjoint["hs"]:.7e}, F={mjoint["fid"]:.8f}',flush=True)

    # 直接采用最终500轮联合微调保存的最优检查点 (theta, phi)。
    # 不执行冻结纯化参数后单独训练phi的VFE步骤，也不执行VFE随机重启。
    # 联合训练期间phi始终参与joint_loss的梯度优化。
    best_fid=float(mjoint['fid'])
    best_phi=onp.asarray(phi,dtype=float).copy()
    print(f'  直接使用联合微调检查点: F_var={best_fid:.9f}, '
          f'QFI_var={qfi_fd(best_fid,cfg.delta):.9f}',flush=True)

    theta_saved=onp.asarray(theta,dtype=float)
    chi=onp.asarray(reduced_dm_qnode(theta,current_ops),dtype=complex)
    chi=(chi+chi.conj().T)/2
    state_qfi=exact_sld_qfi(chi,h1)
    chi_evolved=ux@chi@ux.conj().T
    state_qfi_fd=qfi_fd(root_fidelity_exact(chi,chi_evolved),cfg.delta)
    hs_final=as_float(full_hs(theta,current_ops))
    elapsed=time.time()-start_time
    q_est=qfi_fd(best_fid,cfg.delta)

    onp.savez_compressed(case_dir/'trained_parameters.npz',
                         theta=theta_saved,phi=best_phi,blocks=onp.array(accepted_ids,dtype='U4'),
                         rho=onp.asarray(rho),h1=h1,ux=ux,epsilon=epsilon,purity_original=purity)
    row={
       'status':'ok','config_hash':config_hash,'purity_original':purity,'epsilon':epsilon,
       'purity_actual':target_purity,'qfi_ideal_exact':None,  # 外层补充
       'qfi_perturbed_exact':qfi_exact,'qfi_perturbed_fd_exact':qfi_fd_exact,
       'fidelity_root_exact':f_exact,'fidelity_var':best_fid,
       'qfi_var_fd':q_est,'qfi_abs_error':abs(q_est-qfi_exact),
       'qfi_relative_error':abs(q_est-qfi_exact)/qfi_exact if qfi_exact>1e-12 else float('nan'),
       'qfi_error_vs_fd_exact':abs(q_est-qfi_fd_exact),
       'finite_delta_intrinsic_error':abs(qfi_fd_exact-qfi_exact),
       'final_hs':hs_final,'hs_satisfied':int(hs_final < cfg.hs_target),
       'qfi_prepared_exact':state_qfi,'qfi_prepared_fd_exact':state_qfi_fd,
       'prepared_vs_target_qfi_error':abs(state_qfi-qfi_exact),
       'num_blocks':len(accepted_ids),'num_prep_params':len(theta_saved),
       'selected_blocks':'->'.join(accepted_ids),'qfi_estimation_protocol':'joint_only_no_extra_vfe',
       'run_seconds':elapsed
    }
    return row


def gather_completed_results(out_dir, config_hash):
    """合并所有已完成条件；按纯度分批运行时不会覆盖之前条件的统计。"""
    result_files = sorted(out_dir.glob('P*/eps_*/case_result.csv'))
    combined=[]
    for path in result_files:
        row=read_one_csv_row(path)
        if row.get('status')!='ok' or row.get('config_hash')!=config_hash:
            raise RuntimeError('实验配置不一致的历史结果: '+str(path))
        combined.append(row)
    combined.sort(key=lambda r:(float(r['purity_original']),float(r['epsilon'])))
    return combined


def save_summary_plots(rows,out_dir):
    ok=[r for r in rows if r.get('status')=='ok']
    if not ok:
        return
    for key, name, ylabel in [
        ('qfi','qfi_exact_vs_estimated','QFI'),
        ('err','qfi_absolute_error','Absolute QFI error'),
        ('blocks','selected_block_count','Selected ADAPT blocks')
    ]:
        fig,ax=plt.subplots(figsize=(6.8,4.4))
        for p in sorted(set(float(r['purity_original']) for r in ok)):
            group=sorted((r for r in ok if abs(float(r['purity_original'])-p)<1e-9),
                         key=lambda r:float(r['epsilon']))
            eps=[float(r['epsilon']) for r in group]
            if key=='qfi':
                ax.plot(eps,[float(r['qfi_perturbed_exact']) for r in group],
                        marker='o',linestyle='-',label=f'Exact, P={p:.2f}')
                ax.plot(eps,[float(r['qfi_var_fd']) for r in group],
                        marker='s',linestyle='--',label=f'Adaptive, P={p:.2f}')
            elif key=='err':
                ax.plot(eps,[float(r['qfi_abs_error']) for r in group],
                        marker='o',label=f'P={p:.2f}')
            else:
                ax.plot(eps,[int(float(r['num_blocks'])) for r in group],
                        marker='o',label=f'P={p:.2f}')
        ax.set_xlabel('Depolarizing strength (epsilon)')
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8,ncol=2)
        fig.tight_layout()
        fig.savefig(out_dir/f'{name}.pdf',bbox_inches='tight')
        fig.savefig(out_dir/f'{name}.png',dpi=180,bbox_inches='tight')
        plt.close(fig)


def parse_args():
    parser=argparse.ArgumentParser(description='30组退极化扰动下完整RE-ADAPT自适应搜索（仅联合训练，无额外VFE阶段）')
    parser.add_argument('--validate-only',action='store_true',help='只检验目标态、精确QFI及输出30条理论参考值；不训练')
    parser.add_argument('--smoke-test',action='store_true',help='一组最小配置测试整体流程（不用于论文）')
    parser.add_argument('--overwrite',action='store_true',help='重跑已完成条件；其余输出保持独立')
    parser.add_argument('--purity',type=float,default=None,help='仅运行一个纯度，如--purity 0.75')
    parser.add_argument('--epsilon',type=float,default=None,help='仅运行一种扰动，如--epsilon 0.03')
    return parser.parse_args()


def main():
    args=parse_args()
    cfg=Config()
    if args.purity is not None:
        if args.purity not in cfg.purities:
            raise ValueError('只支持 '+str(cfg.purities))
        cfg=replace(cfg,purities=(args.purity,))
    if args.epsilon is not None:
        if args.epsilon not in cfg.epsilons:
            raise ValueError('只支持 '+str(cfg.epsilons))
        cfg=replace(cfg,epsilons=(args.epsilon,))
    if args.smoke_test:
        cfg=replace(cfg,purities=(0.75,),epsilons=(0.,),max_layers=1,
                    topk_candidates=1,candidate_epochs=2,final_joint_epochs=2,
                    feasible_check_every=1)
    if cfg.vfe_layers!=VFE_LAYERS:
        raise ValueError('VFE_LAYERS需与Config一致')
    config_dict=asdict(cfg)
    # 单纯选一组进行分批运行时不改变固定算法超参数；结果可以直接放一起
    fingerprint_config={k:v for k,v in config_dict.items() if k not in ('purities','epsilons')}
    config_hash=hashlib.sha256(json.dumps(fingerprint_config,sort_keys=True).encode()).hexdigest()[:12]
    root=Path(__file__).resolve().parent/'RE_ADAPT_depolarization_joint_only_full_search'
    out_dir=root/('smoke_'+config_hash if args.smoke_test else 'full_'+config_hash)
    out_dir.mkdir(parents=True,exist_ok=True)
    with (out_dir/'run_config.json').open('w',encoding='utf-8') as f:
        json.dump({'config':config_dict,'config_hash':config_hash,
                   'note':'epsilon=0时精确QFI匹配历史2点几；epsilon>0物理QFI改变。只进行完整ADAPT结构搜索及500轮联合微调，不执行独立VFE训练。'},
                  f,indent=2,ensure_ascii=False)

    psi,discarded=historical_pure_state(cfg.state_seed,cfg.legacy_rng_draw_max)
    h=generator_h1()
    ux=scipy.linalg.expm(-1j*cfg.delta*h)
    print('历史随机数消耗值:',discarded,'; QFI的零扰动参考检查开始',flush=True)
    reference_rows=[]
    for p in cfg.purities:
        rho0,_,a=target_family(psi,p,0.)
        q0=exact_sld_qfi(rho0,h)
        q0_analytic=analytic_qfi_for_family(psi,h,a)
        if abs(q0-q0_analytic)>1e-8:
            raise RuntimeError(f'精确谱QFI与解析QFI不一致: P={p}, {q0}, {q0_analytic}')
        expected=HISTORICAL_QFI[p]
        if abs(q0-expected)>1e-6:
            raise RuntimeError(f'历史QFI不匹配: P={p}; 实际{q0:.9f}; 预期{expected:.9f}')
        print(f'P={p:.2f}, epsilon=0, 严格精确QFI={q0:.9f} (历史匹配)',flush=True)
        for eps in cfg.epsilons:
            _,rhoe,_=target_family(psi,p,eps)
            actual_purity=purity_of(rhoe)
            expected_actual=(1/16)+(1-eps)**2*(p-1/16)
            if abs(actual_purity-expected_actual)>1e-10:
                raise RuntimeError('扰动实际纯度公式不匹配')
            q_exact=exact_sld_qfi(rhoe,h)
            q_analytic=analytic_qfi_for_family(psi,h,(1-eps)*a)
            if abs(q_exact-q_analytic)>1e-8:
                raise RuntimeError(f'扰动态精确QFI与解析不匹配: P={p}, eps={eps}')
            evol=ux@rhoe@ux.conj().T
            fid=root_fidelity_exact(rhoe,evol)
            qfd=qfi_fd(fid,cfg.delta)
            row={'purity_original':p,'epsilon':eps,'purity_actual':actual_purity,
                 'qfi_ideal_exact':q0,'qfi_perturbed_exact':q_exact,
                 'qfi_perturbed_analytic':q_analytic,
                 'fidelity_root_exact':fid,'qfi_perturbed_fd_exact':qfd,
                 'qfi_state_change_absolute':abs(q_exact-q0),
                 'qfi_state_change_relative':abs(q_exact-q0)/q0}
            reference_rows.append(row)
            case_dir=out_dir/f'P{p:.2f}'/f'eps_{eps:.2f}'
            case_dir.mkdir(parents=True,exist_ok=True)
            state_file=case_dir/'target_state.npz'
            if state_file.exists():
                data=onp.load(state_file)
                if not onp.allclose(data['rho'],rhoe,atol=1e-12,rtol=0):
                    raise RuntimeError(f'历史目标态文件与现在生成的不一致: {state_file}')
            else:
                onp.savez_compressed(state_file,rho=rhoe,rho_ideal=rho0,
                                      psi=psi,H1=h,U_x=ux,
                                      purity_original=p,epsilon=eps,
                                      qfi_ideal=q0,qfi_exact=q_exact,qfi_fd_exact=qfd)
    ref_filename = ('theory_reference_all_conditions.csv' if len(reference_rows)==30
                    else 'theory_reference_selected_conditions.csv')
    save_rows(out_dir/ref_filename,reference_rows)
    if args.validate_only:
        print(f'{len(reference_rows)}组理论参考计算与历史QFI一致性核对完成；未运行训练。',flush=True)
        print('参考CSV位置:',out_dir/ref_filename,flush=True)
        return

    results=[]
    # 对已有成功条件，读其存盘结果；无成功结果的条件重新从空线路运行
    for i,ref in enumerate(reference_rows,1):
        p=float(ref['purity_original']); eps=float(ref['epsilon'])
        case_dir=out_dir/f'P{p:.2f}'/f'eps_{eps:.2f}'
        result_file=case_dir/'case_result.csv'
        if result_file.exists() and not args.overwrite:
            prev=read_one_csv_row(result_file)
            if prev.get('config_hash')!=config_hash or prev.get('status')!='ok':
                raise RuntimeError('已有的结果配置不一致或不是成功结果，无法自动复用：'+str(result_file))
            print(f'[{i}/{len(reference_rows)}] 重用已完成结果 P={p:.2f},eps={eps:.2f}',flush=True)
            results.append(prev)
            continue
        print('\n'+'='*76,flush=True)
        print(f'[{i}/{len(reference_rows)}] 完整重启ADAPT结构搜索: P={p:.2f}, eps={eps:.2f}',flush=True)
        print(f'实际纯度={ref["purity_actual"]:.8f}; 当前态精确QFI={ref["qfi_perturbed_exact"]:.9f}',flush=True)
        data=onp.load(case_dir/'target_state.npz')
        try:
            row=run_full_adapt_case(cfg,p,eps,data['rho'],h,ux,
                float(ref['fidelity_root_exact']),float(ref['qfi_perturbed_exact']),
                float(ref['qfi_perturbed_fd_exact']),case_dir,config_hash)
            row['qfi_ideal_exact']=float(ref['qfi_ideal_exact'])
            row['qfi_state_change_absolute']=float(ref['qfi_state_change_absolute'])
            row['qfi_state_change_relative']=float(ref['qfi_state_change_relative'])
            row['qfi_total_deviation']=abs(float(row['qfi_var_fd'])-float(ref['qfi_ideal_exact']))
            row['qfi_total_deviation_relative']=row['qfi_total_deviation']/float(ref['qfi_ideal_exact'])
            save_rows(result_file,[row])
            results.append(row)
            print(f'完成 P={p:.2f}, eps={eps:.2f}: QFI_exact={row["qfi_perturbed_exact"]:.9f}, '
                  f'QFI_var={row["qfi_var_fd"]:.9f}, abs_err={row["qfi_abs_error"]:.5g}, '
                  f'blocks={row["selected_blocks"]}',flush=True)
        except Exception as exc:
            # 未完成条件不得混入成功结果或均值，完整记录失败并抛错，方便恢复时定位
            (case_dir/'ERROR.txt').write_text(traceback.format_exc(),encoding='utf-8')
            print('本条件计算失败：',repr(exc),'\n错误日志：',case_dir/'ERROR.txt',flush=True)
            raise
        finally:
            all_completed=gather_completed_results(out_dir,config_hash)
            save_rows(out_dir/'all_results_partial.csv',all_completed)
            save_summary_plots(all_completed,out_dir)
    all_completed=gather_completed_results(out_dir,config_hash)
    save_rows(out_dir/'all_results.csv',all_completed)
    save_summary_plots(all_completed,out_dir)
    print('\n全部选定条件完成！结果目录：',out_dir,flush=True)
    print('数据表：',out_dir/'all_results.csv',flush=True)


if __name__=='__main__':
    main()
