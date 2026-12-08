# -*- coding: utf-8 -*-
# 8 target states per purity; 3 independently initialized full training runs per state by default.
"""跨随机态QFI实验。两种脚本均使用同样的确定性目标态生成规则。"""
from pathlib import Path
import csv
import json
import hashlib
import time
import numpy as ordinary_np
from pennylane import numpy as np
import pennylane as qml
import scipy.linalg

ROOT = Path(__file__).resolve().parent / "qfi_multisample_results_P75_P85_N8_full_repeats"
STATE_DIR = ROOT / "target_states"
STATE_DIR.mkdir(parents=True, exist_ok=True)
PURITIES = (0.75, 0.80)
N_STATES = 5
N_FULL_TRAIN_RUNS = 1  # change to 1 for a shorter pilot; to 5 for more initializations
N_A = 4
N_R = 4
N_TOTAL = N_A + N_R
DIM = 2 ** N_A
DELTA = 0.1
HS_THRESHOLD_FOR_REPORT = 1e-3

# 正式实验：每个纯度8个独立目标态。小规模调试时可改为 PURITIES=(0.75,), N_STATES=1。
# 每份脚本独立运行、独立生成/读取同一批16个目标态；绝不依赖训练过程随机数流。

def state_seed(purity, sample_id):
    return 20261123 + int(round(100 * purity)) * 100 + sample_id

def target_file(purity, sample_id):
    return STATE_DIR / f"P{int(round(100 * purity))}_sample{sample_id:02d}.npz"

def deterministic_target(purity, sample_id):
    rng = ordinary_np.random.default_rng(state_seed(purity, sample_id))
    psi = rng.standard_normal(DIM) + 1j * rng.standard_normal(DIM)
    psi /= ordinary_np.linalg.norm(psi)
    mixing = ordinary_np.sqrt((DIM * purity - 1.0) / (DIM - 1.0))
    rho = mixing * ordinary_np.outer(psi, psi.conj()) + (1.0 - mixing) * ordinary_np.eye(DIM) / DIM
    return rho

def load_common_target(purity, sample_id):
    file = target_file(purity, sample_id)
    expected = deterministic_target(purity, sample_id)
    if file.exists():
        with ordinary_np.load(file) as data:
            rho = ordinary_np.asarray(data["rho"])
        if not ordinary_np.allclose(rho, expected, atol=1e-12, rtol=0):
            raise RuntimeError(f"目标态文件与约定随机种子不一致：{file}。请先检查文件，勿覆盖。")
    else:
        ordinary_np.savez_compressed(file, rho=expected, purity=purity, seed=state_seed(purity, sample_id))
        rho = expected
    actual_purity = float(ordinary_np.real(ordinary_np.trace(rho @ rho)))
    if abs(actual_purity - purity) > 1e-10:
        raise RuntimeError(f"纯度异常: 期望{purity}, 实际{actual_purity}")
    state_hash = hashlib.sha256(ordinary_np.ascontiguousarray(rho).tobytes()).hexdigest()
    return rho, state_hash

def make_hamiltonian():
    z = ordinary_np.array([[1, 0], [0, -1]], dtype=complex)
    eye = ordinary_np.eye(2, dtype=complex)
    h = ordinary_np.zeros((DIM, DIM), dtype=complex)
    for i in range(N_A):
        op = ordinary_np.array([[1.0]], dtype=complex)
        for j in range(N_A):
            op = ordinary_np.kron(op, z if j == i else eye)
        h += 0.5 * op
    return h

H1 = make_hamiltonian()
UX = scipy.linalg.expm(-1j * DELTA * H1)

def root_fidelity_exact(rho_a, rho_b):
    sqrt_a = scipy.linalg.sqrtm(ordinary_np.asarray(rho_a))
    m = sqrt_a @ ordinary_np.asarray(rho_b) @ sqrt_a
    m = 0.5 * (m + m.conj().T)
    val = ordinary_np.real(ordinary_np.trace(scipy.linalg.sqrtm(m)))
    return float(ordinary_np.clip(val, 0.0, 1.0))

def qfi_finite_difference(fid):
    return float(8.0 * (1.0 - ordinary_np.clip(float(fid), 0.0, 1.0)) / (DELTA ** 2))

def qfi_spectral(rho, h=H1):
    rho = ordinary_np.asarray(rho)
    vals, vecs = ordinary_np.linalg.eigh(0.5 * (rho + rho.conj().T))
    h_eig = vecs.conj().T @ h @ vecs
    acc = 0.0
    for i in range(len(vals)):
        for j in range(len(vals)):
            denom = vals[i] + vals[j]
            if denom > 1e-12:
                acc += 2 * (vals[i] - vals[j])**2 / denom * abs(h_eig[i, j])**2
    return float(ordinary_np.real(acc))

def get_references(rho):
    evolved = UX @ rho @ UX.conj().T
    fid_exact = root_fidelity_exact(rho, evolved)
    return fid_exact, qfi_finite_difference(fid_exact), qfi_spectral(rho)

def independent_seed(purity, sample_id, purpose):
    offsets = {"fixed_purification": 100000, "fixed_vfe": 200000,
               "adaptive_vfe_original": 300000, "adaptive_vfe_matched": 200000}
    return state_seed(purity, sample_id) + offsets[purpose]

def save_csv(path, rows, fieldnames=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if fieldnames is None:
        fieldnames = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

def summarize_rows(rows, method_name, error_field="qfi_abs_error_spectral"):
    """First average complete-training initializations per target, then statistics across 8 targets."""
    answer = []
    for purity in PURITIES:
        per_state = []
        for sample_id in range(1, N_STATES + 1):
            group = [r for r in rows
                     if abs(float(r["purity"]) - purity) < 1e-9
                     and int(r["sample_id"]) == sample_id]
            if len(group) != N_FULL_TRAIN_RUNS:
                raise RuntimeError(
                    f"{method_name} P={purity} state={sample_id}: "
                    f"expected {N_FULL_TRAIN_RUNS} complete runs, found {len(group)}")
            errors = ordinary_np.array([float(r[error_field]) for r in group], dtype=float)
            per_state.append({
                "mean_error": float(errors.mean()),
                "within_state_std": float(errors.std(ddof=1)) if len(errors) > 1 else float("nan"),
                "hs_pass_count": sum(float(r["hs_error"]) < HS_THRESHOLD_FOR_REPORT for r in group),
            })
        values = ordinary_np.array([r["mean_error"] for r in per_state])
        within_vals = ordinary_np.array([r["within_state_std"] for r in per_state])
        answer.append({
            "purity": purity, "method": method_name, "n_states": N_STATES,
            "n_full_training_runs_per_state": N_FULL_TRAIN_RUNS,
            "mean_abs_qfi_error": float(values.mean()),
            "sample_std_abs_qfi_error": float(values.std(ddof=1)),
            "mean_pm_std": f"{values.mean():.6f} ± {values.std(ddof=1):.6f}",
            "mean_within_state_init_std": float(ordinary_np.nanmean(within_vals))
                     if N_FULL_TRAIN_RUNS > 1 else float("nan"),
            "n_hs_below_1e-3": sum(v["hs_pass_count"] for v in per_state),
        })
    return answer


def merge_if_ready(protocol):
    """Pair fixed/ADAPT by (purity, target-id, full-training-run-id).

    Write per-target initialization statistics and across-target mean ± sample SD.
    No output is generated until every requested pair is present.
    """
    fixed_file = ROOT / "fixed_HEA" / "sample_results.csv"
    adaptive_file = ROOT / "adaptive_ADAPT" / "sample_results.csv"
    if not fixed_file.exists() or not adaptive_file.exists():
        return
    with fixed_file.open(encoding="utf-8-sig", newline="") as fh:
        fixed_rows = list(csv.DictReader(fh))
    with adaptive_file.open(encoding="utf-8-sig", newline="") as fh:
        adaptive_rows = list(csv.DictReader(fh))

    def keyed(rows, label):
        m = {}
        for r in rows:
            if "run_id" not in r:
                raise RuntimeError(f"{label}: old CSV lacks run_id. Use this package's separate result folder.")
            key = (round(float(r["purity"]), 5), int(r["sample_id"]), int(r["run_id"]))
            if key in m:
                raise RuntimeError(f"{label}: duplicate record {key}")
            m[key] = r
        return m

    fix = keyed(fixed_rows, "Fixed")
    ada = keyed(adaptive_rows, "ADAPT")
    errcol = ("qfi_abs_error_spectral_original" if protocol == "original"
              else "qfi_abs_error_spectral_matched")
    requested = [(p, s, r) for p in PURITIES
                 for s in range(1, N_STATES + 1)
                 for r in range(1, N_FULL_TRAIN_RUNS + 1)]
    if any(k not in fix or k not in ada or not ada.get(k, {}).get(errcol) for k in requested):
        n_ready = sum(k in fix and k in ada and bool(ada.get(k, {}).get(errcol)) for k in requested)
        print(f"[merge] {protocol}: {n_ready}/{len(requested)} paired training runs; awaiting both scripts.", flush=True)
        return

    paired = []
    for key in requested:
        f, a = fix[key], ada[key]
        if f["state_sha256"] != a["state_sha256"]:
            raise RuntimeError(
                f"Target state mismatch P={key[0]}, sample={key[1]}, run={key[2]}\n"
                f"  Fixed hash={f['state_sha256']}\n  ADAPT hash={a['state_sha256']}\n"
                "Check for stale CSVs and ensure both scripts use the same state files.")
        fq, aq = float(f["qfi_exact_spectral"]), float(a["qfi_exact_spectral"])
        if abs(fq - aq) > 1e-9:
            raise RuntimeError(f"Exact QFI mismatch {key}: {fq} vs {aq}")
        paired.append({
            "purity": key[0], "sample_id": key[1], "run_id": key[2],
            "state_sha256": f["state_sha256"], "exact_qfi": fq,
            "fixed_abs_error": float(f["qfi_abs_error_spectral"]),
            "adaptive_abs_error": float(a[errcol]),
            "fixed_HS": float(f["hs_error"]), "adaptive_HS": float(a["hs_error"]),
            "fixed_params": int(f["num_params_vqsl"]),
            "adaptive_params": int(a["num_params_vqsl"]),
            "fixed_1q": int(f["prep_n_1q_gates"]),
            "adaptive_1q": int(a["prep_n_1q_gates"]),
            "fixed_2q": int(f["prep_n_2q_gates"]),
            "adaptive_2q": int(a["prep_n_2q_gates"]),
            "fixed_depth": int(f["prep_logical_depth"]),
            "adaptive_depth": int(a["prep_logical_depth"]),
        })
    save_csv(ROOT / f"paired_results_{protocol}.csv", paired)

    state_rows = []
    for p in PURITIES:
        for sample_id in range(1, N_STATES + 1):
            group = [r for r in paired if r["purity"] == p and r["sample_id"] == sample_id]
            for method, prefix in (("Fixed HEA", "fixed"), ("Adaptive ADAPT", "adaptive")):
                errors = ordinary_np.array([r[f"{prefix}_abs_error"] for r in group], dtype=float)
                resources = {}
                for field in ("params", "1q", "2q", "depth"):
                    resources[f"mean_{field}"] = float(ordinary_np.mean(
                        [r[f"{prefix}_{field}"] for r in group]))
                state_rows.append({
                    "purity": p, "sample_id": sample_id, "method": method,
                    "n_full_training_runs": N_FULL_TRAIN_RUNS,
                    "mean_abs_qfi_error": float(errors.mean()),
                    "init_std_abs_qfi_error": float(errors.std(ddof=1))
                         if len(errors)>1 else float("nan"),
                    **resources,
                })
    save_csv(ROOT / f"state_statistics_{protocol}.csv", state_rows)
    summary = []
    for purity in PURITIES:
        for method in ("Fixed HEA", "Adaptive ADAPT"):
            rset = [r for r in state_rows if r["purity"] == purity and r["method"] == method]
            e = ordinary_np.array([r["mean_abs_qfi_error"] for r in rset])
            row = {
                "purity": purity, "method": method, "n_states": len(rset),
                "runs_per_state": N_FULL_TRAIN_RUNS,
                "mean_abs_qfi_error": float(e.mean()),
                "sample_std_abs_qfi_error": float(e.std(ddof=1)),
                "mean_pm_std": f"{e.mean():.6f} ± {e.std(ddof=1):.6f}",
                "mean_init_std": float(ordinary_np.mean([
                    r["init_std_abs_qfi_error"] for r in rset]))
                    if N_FULL_TRAIN_RUNS > 1 else float("nan"),
            }
            for field in ("params", "1q", "2q", "depth"):
                vals = ordinary_np.array([r[f"mean_{field}"] for r in rset])
                row[f"mean_{field}"] = float(vals.mean())
                row[f"sample_std_{field}"] = float(vals.std(ddof=1))
            summary.append(row)
    save_csv(ROOT / f"stat_compare_{protocol}.csv", summary)
    latex = [
        "% Eight independent target states. Each state's error averaged over N complete initializations.",
        "\\begin{table}[t]", "\\centering",
        "\\caption{Absolute QFI estimation errors (mean $\\pm$ sample standard deviation) over eight independent target states.}",
        "\\label{tab:stat_compare}", "\\begin{tabular}{ccc}", "\\hline",
        "Purity & Fixed HEA & Adaptive ADAPT \\\\ ", "\\hline",
    ]
    for p in PURITIES:
        frow = next(x for x in summary if x["purity"] == p and x["method"] == "Fixed HEA")
        arow = next(x for x in summary if x["purity"] == p and x["method"] == "Adaptive ADAPT")
        latex.append(
            f"{p:.2f} & ${frow['mean_abs_qfi_error']:.6f} \\pm {frow['sample_std_abs_qfi_error']:.6f}$"
            f" & ${arow['mean_abs_qfi_error']:.6f} \\pm {arow['sample_std_abs_qfi_error']:.6f}$ \\\\ ")
    latex += ["\\hline", "\\end{tabular}", "\\end{table}"]
    (ROOT / f"table_stat_compare_{protocol}.tex").write_text("\n".join(latex)+"\n", encoding="utf-8")
    print(f"[merge complete] {protocol}: {ROOT / f'stat_compare_{protocol}.csv'}", flush=True)


def logical_gate_resources(spec, n_wires=N_TOTAL):
    """Count logical elementary 1Q/2Q ops and ASAP depth for state PREPARATION only.

    Gate scheduling preserves each wire's operation order, parallelizes disjoint ops,
    and does not model hardware-dependent decomposition or routing.
    """
    depths = [0] * n_wires
    one, two = 0, 0
    for op in spec:
        name = op[0]
        if name in {"RX", "RY", "RZ", "H"}:
            one += 1
            wires = [op[1]]
        elif name in {"CNOT", "CZ", "CRX", "CRZ"}:
            two += 1
            wires = [op[1], op[2]]
        else:
            raise ValueError(f"Unexpected logical gate: {name}")
        d = max(depths[w] for w in wires) + 1
        for w in wires:
            depths[w] = d
    return {"prep_n_1q_gates": one, "prep_n_2q_gates": two,
            "prep_logical_depth": max(depths)}


def full_training_seed(purity, sample_id, run_id, purpose):
    """Distinct run_id changes full training initialization without changing target rho."""
    return independent_seed(purity, sample_id, purpose) + (run_id - 1) * 1000000


def current_config_signature(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()[:24]


def read_existing_results(csv_path, config_signature):
    results = {}
    if not RESUME_COMPLETED or not csv_path.exists():
        return results
    with csv_path.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("config_signature") != config_signature:
                raise RuntimeError(
                    f"Old result uses different hyperparameters: {csv_path}. "
                    "Back up and use a new result folder; do not combine experiments.")
            if "run_id" not in row:
                raise RuntimeError(f"Old result lacks run_id: {csv_path}")
            key = (round(float(row["purity"]), 5), int(row["sample_id"]), int(row["run_id"]))
            if key in results:
                raise RuntimeError(f"Duplicate record {key} in {csv_path}")
            results[key] = row
    print(f"[Resume] {len(results)} completed full training runs loaded from {csv_path}", flush=True)
    return results


# ========================= 自适应ADAPT基准参数 =========================
# 自适应联合搜索：23候选、Top-6、250轮候选、350轮微调、100轮原始最终VFE。
num_qubits_A=N_A
num_qubits_R=N_R
total_qubits=N_TOTAL
wires_A=list(range(N_A))
wires_R=list(range(N_A,N_TOTAL))
MAX_LAYERS=10
TOPK_CANDIDATES=6
INITIAL_PARAM_VAL=0.001
OPT_EPOCHS=250
FINAL_JOINT_EPOCHS=350
LR_OPT=0.01
LAMBDA_VFE_WEAK=0.05
ETA_DEPTH=1e-4
ACCEPT_TOL=1e-7
VFE_LAYERS=8
ITR_VFE_FINAL=100
LR_VFE=0.01
# 原始ADAPT训练后：继续100轮VFE。匹配评估统一为固定HEA相同的4重启×600轮VFE。
RUN_MATCHED_VFE_EVALUATION=True
MATCHED_VFE_EPOCHS=600
MATCHED_VFE_RESTARTS=4
MATCHED_VFE_LR=0.1
OUTPUT=ROOT / "adaptive_ADAPT"
OUTPUT.mkdir(parents=True,exist_ok=True)
RESUME_COMPLETED = True  # 意外中断后继续，若修改超参数请设为False或删除旧sample_results.csv
dev=qml.device("default.qubit",wires=N_TOTAL)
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




# ===================== 用原23种门模板进行完整ADAPT结构搜索 =====================

def run_adaptive(rho_input, purity, sample_id, run_id):
    t0=time.time()
    rho_np=ordinary_np.asarray(rho_input)
    rho=np.array(rho_np,dtype=complex)
    rho_purity=float(ordinary_np.real(ordinary_np.trace(rho_np@rho_np)))
    f_exact, qfi_exact_delta, qfi_exact=get_references(rho_np)

    @qml.qnode(dev,interface="autograd",diff_method="backprop")
    def reduced_dm_qnode(params_rho,circuit_ops):
        ansatz_RE_ADAPT(circuit_ops,params_rho)
        return qml.density_matrix(wires=wires_A)

    @qml.qnode(dev,interface="autograd",diff_method="backprop")
    def evolve_overlap_qnode(params_rho,params_vfe,circuit_ops):
        ansatz_RE_ADAPT(circuit_ops,params_rho)
        qml.QubitUnitary(UX,wires=wires_A)
        ansatz_VFE(params_vfe)
        def wrapped_ansatz(p):
            ansatz_RE_ADAPT(circuit_ops,p)
        qml.adjoint(wrapped_ansatz)(params_rho)
        return qml.probs(wires=list(range(N_TOTAL)))

    def hs_error(params_rho,circuit_ops):
        chi=reduced_dm_qnode(params_rho,circuit_ops)
        return np.real(np.trace(chi@chi))-2*np.real(np.trace(chi@rho))+rho_purity

    def vfe_fidelity(params_rho,params_vfe,circuit_ops):
        return np.sqrt(evolve_overlap_qnode(params_rho,params_vfe,circuit_ops)[0]+1e-12)

    def joint_loss(params_rho,params_vfe,circuit_ops):
        return hs_error(params_rho,circuit_ops)-LAMBDA_VFE_WEAK*vfe_fidelity(params_rho,params_vfe,circuit_ops)+ETA_DEPTH*len(circuit_ops)

    def evaluate(params_rho,params_vfe,circuit_ops):
        return (float(hs_error(params_rho,circuit_ops)),
                float(vfe_fidelity(params_rho,params_vfe,circuit_ops)),
                float(joint_loss(params_rho,params_vfe,circuit_ops)))

    def optimize_joint(circuit_ops,init_theta,init_phi,epochs):
        theta=np.array(init_theta,requires_grad=True)
        phi=np.array(init_phi,requires_grad=True)
        opt=qml.AdamOptimizer(stepsize=LR_OPT)
        best_loss=float('inf')
        best_theta=ordinary_np.array(theta,copy=True)
        best_phi=ordinary_np.array(phi,copy=True)
        # 先检查初始化点。为了避免原实现保存post-step参数与pre-step损失不对应，均使用更新后的实际指标。
        hs0,f0,loss0=evaluate(theta,phi,circuit_ops)
        best_loss=loss0
        for ep in range(epochs):
            if ep==int(0.6*epochs):opt.stepsize=LR_OPT*0.5
            if ep==int(0.85*epochs):opt.stepsize=LR_OPT*0.2
            (theta,phi)=opt.step(lambda pr,pv:joint_loss(pr,pv,circuit_ops),theta,phi)
            _,_,loss_now=evaluate(theta,phi,circuit_ops)
            if loss_now<best_loss:
                best_loss=loss_now
                best_theta=ordinary_np.array(theta,copy=True)
                best_phi=ordinary_np.array(phi,copy=True)
        return np.array(best_theta,requires_grad=True),np.array(best_phi,requires_grad=True),best_loss

    # 原版空结构仅有Hadamard; 原版VFE初始参数为全0。
    current_circuit=[]
    params_rho=np.array([],requires_grad=True)
    # First run reproduces the original zero initialization.
    # Other runs independently initialize VFE and each newly appended block.
    if run_id == 1:
        phi_start = ordinary_np.zeros(shape_VFE)
    else:
        rng_phi = ordinary_np.random.default_rng(
            full_training_seed(purity, sample_id, run_id, "adaptive_vfe_original"))
        phi_start = rng_phi.normal(0.0, 0.05, size=shape_VFE)
    params_vfe=np.array(phi_start,requires_grad=True)
    hs,fid,current_loss=evaluate(params_rho,params_vfe,current_circuit)
    selected_templates=[]
    accepted_blocks=0
    n_candidate_trainings=0
    block_log=[]
    grad_params_rho=qml.grad(joint_loss,argnum=0)

    def initial_extra_params(gate, layer):
        p_len = gate["num_params"]
        if run_id == 1:
            return ordinary_np.full(p_len, INITIAL_PARAM_VAL)
        template_id = gate["template_id"]
        template_number = int(template_id[1:]) + (100 if template_id.startswith("S") else 0)
        rng = ordinary_np.random.default_rng(
            50000000 + state_seed(purity, sample_id)
            + run_id * 100000 + layer * 1000 + template_number)
        return INITIAL_PARAM_VAL + rng.normal(0.0, 0.02, size=p_len)
    print(f"  初始 HS={hs:.6e}, F={fid:.8f}",flush=True)

    for layer in range(MAX_LAYERS):
        old_n=len(params_rho)
        scored=[]
        for gate in gate_pool:
            p_len=gate["num_params"]
            test_circuit=current_circuit+[(gate,old_n,p_len)]
            test_theta=np.concatenate([params_rho,np.array(initial_extra_params(gate, layer),requires_grad=True)])
            test_theta=np.array(test_theta,requires_grad=True)
            grads=grad_params_rho(test_theta,params_vfe,test_circuit)
            score=float(np.linalg.norm(grads[old_n:old_n+p_len])/np.sqrt(max(1,p_len)))
            scored.append((score,gate))
        scored.sort(key=lambda p:p[0],reverse=True)
        top_gates=scored[:TOPK_CANDIDATES]
        best=None
        best_metrics=None
        best_loss=float('inf')
        for rank,(_,gate) in enumerate(top_gates,start=1):
            p_len=gate["num_params"]
            candidate_circuit=current_circuit+[(gate,old_n,p_len)]
            trial_theta=np.concatenate([params_rho,np.array(initial_extra_params(gate, layer),requires_grad=True)])
            cand_theta,cand_phi,_=optimize_joint(candidate_circuit,trial_theta,params_vfe,OPT_EPOCHS)
            c_hs,c_fid,c_loss=evaluate(cand_theta,cand_phi,candidate_circuit)
            n_candidate_trainings+=1
            if c_loss<best_loss:
                best_loss=c_loss
                best=(gate,candidate_circuit,cand_theta,cand_phi)
                best_metrics=(c_hs,c_fid,c_loss)
        old_loss=current_loss
        if best is None or best_loss>=old_loss-ACCEPT_TOL:
            print(f"  ADAPT step {layer+1}: 无足够改善，停止结构增长",flush=True)
            break
        gate,current_circuit,params_rho,params_vfe=best
        hs,fid,current_loss=best_metrics
        selected_templates.append(gate["template_id"])
        accepted_blocks+=1
        block_log.append({"block":accepted_blocks,"template":gate["template_id"],"hs":hs,"root_fidelity":fid,"joint_loss":current_loss})
        print(f"  ADAPT {layer+1}/{MAX_LAYERS}: +{gate['template_id']} HS={hs:.6e} F={fid:.8f} loss={current_loss:.6e}",flush=True)
        # 与原代码不同：不依据精确Uhlmann保真度提前停止；精确值只留作独立评估。

    params_rho,params_vfe,_=optimize_joint(current_circuit,params_rho,params_vfe,FINAL_JOINT_EPOCHS)
    final_hs,final_fid,final_loss=evaluate(params_rho,params_vfe,current_circuit)
    chi=ordinary_np.asarray(reduced_dm_qnode(params_rho,current_circuit),dtype=complex)
    chi=0.5*(chi+chi.conj().T)
    chi/=ordinary_np.trace(chi)
    chi_qfi=qfi_spectral(chi)
    chi_fid=root_fidelity_exact(chi,UX@chi@UX.conj().T)

    # 原代码的结尾：沿用联合训练得到的phi，不随机重启，冻结theta只优化phi共100步。
    frozen_theta=np.array(ordinary_np.asarray(params_rho),requires_grad=False)
    phi=np.array(ordinary_np.asarray(params_vfe),requires_grad=True)
    orig_best_fid=float(vfe_fidelity(frozen_theta,phi,current_circuit))
    opt=qml.AdamOptimizer(stepsize=LR_VFE)
    for ep in range(1,ITR_VFE_FINAL+1):
        if ep==int(ITR_VFE_FINAL*0.5)+1:opt.stepsize=LR_VFE*0.5
        if ep==int(ITR_VFE_FINAL*0.8)+1:opt.stepsize=LR_VFE*0.2
        phi=opt.step(lambda x:-vfe_fidelity(frozen_theta,x,current_circuit),phi)
        f_now=float(vfe_fidelity(frozen_theta,phi,current_circuit))
        if f_now>orig_best_fid:
            orig_best_fid=f_now

    prep_ops = [("H",wire) for wire in range(N_TOTAL)]
    for gate, _, _ in current_circuit:
        prep_ops.extend(gate["spec"])
    resources = logical_gate_resources(prep_ops)
    orig_qfi=qfi_finite_difference(orig_best_fid)
    result={
        "purity":purity,"sample_id":sample_id,"run_id":run_id,"method":"Adaptive ADAPT",
        "state_seed":state_seed(purity,sample_id),
        "selected_templates":"-".join(selected_templates),"num_blocks":accepted_blocks,
        "num_params_vqsl":len(params_rho),**resources,"n_candidate_trainings":n_candidate_trainings,
        "hs_error":final_hs,"hs_pass_1e-3":int(final_hs<HS_THRESHOLD_FOR_REPORT),
        "joint_fidelity_before_vfe":final_fid,"joint_loss_after_finetuning":final_loss,
        "root_fidelity_exact":f_exact,"root_fidelity_variational_original":orig_best_fid,
        "qfi_exact_spectral":qfi_exact,"qfi_exact_delta":qfi_exact_delta,
        "qfi_estimated_original":orig_qfi,
        "qfi_abs_error_spectral_original":abs(orig_qfi-qfi_exact),
        "qfi_abs_error_delta_original":abs(orig_qfi-qfi_exact_delta),
        "prepared_state_exact_qfi":chi_qfi,"prepared_state_exact_root_fidelity":chi_fid,
    }

    # 为公平评价可选：使用与固定HEA相同的VFE层数、4次独立随机初始化、每次600轮。
    # 这将抛弃联合训练过的phi，仅比较同一最终纯化态下的VFE评估能力；与原始算法输出分开保存。
    if RUN_MATCHED_VFE_EVALUATION:
        best_fid=-1.0
        for restart in range(1,MATCHED_VFE_RESTARTS+1):
            gen=ordinary_np.random.default_rng(full_training_seed(purity, sample_id, run_id, "adaptive_vfe_matched")+restart)
            phi=np.array(gen.normal(0,0.05,size=shape_VFE),requires_grad=True)
            opt2=qml.AdamOptimizer(stepsize=MATCHED_VFE_LR)
            best_fid=max(best_fid,float(vfe_fidelity(frozen_theta,phi,current_circuit)))
            for ep in range(1,MATCHED_VFE_EPOCHS+1):
                if ep==int(0.5*MATCHED_VFE_EPOCHS)+1:opt2.stepsize=MATCHED_VFE_LR*0.5
                if ep==int(0.85*MATCHED_VFE_EPOCHS)+1:opt2.stepsize=MATCHED_VFE_LR*0.1
                phi=opt2.step(lambda x:-vfe_fidelity(frozen_theta,x,current_circuit),phi)
                best_fid=max(best_fid,float(vfe_fidelity(frozen_theta,phi,current_circuit)))
            print(f"    matched VFE restart={restart}/{MATCHED_VFE_RESTARTS} bestfid={best_fid:.8f}",flush=True)
        estimated=qfi_finite_difference(best_fid)
        result.update({"root_fidelity_variational_matched":best_fid,
             "qfi_estimated_matched":estimated,
             "qfi_abs_error_spectral_matched":abs(estimated-qfi_exact),
             "qfi_abs_error_delta_matched":abs(estimated-qfi_exact_delta)})

    result["runtime_seconds"]=time.time()-t0
    return result,block_log


def configuration_signature():
    return current_config_signature({
        "algorithm": "adaptive_ADAPT", "purities": PURITIES,
        "MAX_LAYERS": MAX_LAYERS, "TOPK_CANDIDATES": TOPK_CANDIDATES,
        "INITIAL_PARAM_VAL": INITIAL_PARAM_VAL, "OPT_EPOCHS": OPT_EPOCHS,
        "FINAL_JOINT_EPOCHS": FINAL_JOINT_EPOCHS, "LR_OPT": LR_OPT,
        "LAMBDA_VFE_WEAK": LAMBDA_VFE_WEAK, "ETA_DEPTH": ETA_DEPTH,
        "ACCEPT_TOL": ACCEPT_TOL, "VFE_LAYERS": VFE_LAYERS,
        "ITR_VFE_FINAL": ITR_VFE_FINAL, "LR_VFE": LR_VFE,
        "RUN_MATCHED_VFE_EVALUATION": RUN_MATCHED_VFE_EVALUATION,
        "MATCHED_VFE_EPOCHS": MATCHED_VFE_EPOCHS,
        "MATCHED_VFE_RESTARTS": MATCHED_VFE_RESTARTS,
        "MATCHED_VFE_LR": MATCHED_VFE_LR,
        "target_rule": "np.default_rng_20261123+100*P*100+id_v1",
        "init_noise_v": 1,
    })


def main():
    sig = configuration_signature()
    completed_csv = OUTPUT / "sample_results.csv"
    existing = read_existing_results(completed_csv, sig)
    rows = []
    for purity in PURITIES:
        for sample_id in range(1, N_STATES + 1):
            rho, sha = load_common_target(purity, sample_id)
            for run_id in range(1, N_FULL_TRAIN_RUNS + 1):
                key = (round(purity, 5), sample_id, run_id)
                old = existing.get(key)
                if old is not None:
                    if old.get("state_sha256") != sha:
                        raise RuntimeError(f"Resumed ADAPT-state hash mismatch: {key}")
                    rows.append(old)
                    print(f"[skip] ADAPT: P={purity} sample={sample_id} run={run_id}", flush=True)
                    continue
                print(f"\n[ADAPT] P={purity} state={sample_id}/{N_STATES} full_run={run_id}/{N_FULL_TRAIN_RUNS} hash={sha[:12]}", flush=True)
                record, blocks = run_adaptive(rho, purity, sample_id, run_id)
                record.update({"state_sha256": sha, "config_signature": sig})
                rows.append(record)
                save_csv(completed_csv, rows)
                save_csv(OUTPUT / f"P{int(round(100*purity))}_sample{sample_id:02d}_run{run_id:02d}_blocks.csv",
                         blocks, fieldnames=["block", "template", "hs", "root_fidelity", "joint_loss"])
                print(f"DONE exact={record['qfi_exact_spectral']:.8f} "
                      f"ADAPT_original={record['qfi_estimated_original']:.8f} "
                      f"abs_err={record['qfi_abs_error_spectral_original']:.8f}", flush=True)
    for error_field, suffix in (("qfi_abs_error_spectral_original", "original"),
                                ("qfi_abs_error_spectral_matched", "matched")):
        if suffix == "matched" and not RUN_MATCHED_VFE_EVALUATION:
            continue
        save_csv(OUTPUT / f"summary_{suffix}.csv", summarize_rows(rows, "Adaptive ADAPT", error_field))
        merge_if_ready(suffix)
    print("ADAPT complete:", OUTPUT)


if __name__ == "__main__":
    main()
