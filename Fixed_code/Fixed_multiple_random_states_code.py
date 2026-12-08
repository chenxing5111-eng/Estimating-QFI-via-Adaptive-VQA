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


# ======================== 固定HEA基准参数 ========================
FIXED_DEPTH_BY_PURITY = {0.75:12, 0.85:8}  # 与原论文基准深度一致
VQSL_EPOCHS = 600
VQSL_LR = 0.1
VQSL_EARLY_STOP_HS = 1e-5  # 与原固定HEA代码保持一致
VFE_LAYERS = 8
VFE_EPOCHS = 600
VFE_RESTARTS = 4
VFE_LR = 0.1
OUTPUT = ROOT / "fixed_HEA"
OUTPUT.mkdir(parents=True,exist_ok=True)
RESUME_COMPLETED = True  # 意外中断后继续，若修改超参数请设为False或删除旧sample_results.csv


def run_fixed(rho, purity, sample_id, run_id):
    t_start = time.time()
    L = FIXED_DEPTH_BY_PURITY[purity]
    f_exact, qfi_exact_delta, qfi_exact = get_references(rho)
    dev = qml.device("default.qubit", wires=N_TOTAL)
    wires_r = list(range(N_A,N_TOTAL))
    vfe_shape = qml.StronglyEntanglingLayers.shape(n_layers=VFE_LAYERS,n_wires=N_R)

    def ansatz_vqsl(theta):
        for layer in range(L):
            for i in range(N_TOTAL):
                qml.Rot(theta[layer,i,0],theta[layer,i,1],theta[layer,i,2],wires=i)
            for i in range(N_TOTAL):
                qml.CNOT(wires=[i,(i+1)%N_TOTAL])

    def ansatz_vfe(phi):
        qml.StronglyEntanglingLayers(phi,wires=wires_r)

    @qml.qnode(dev, interface="autograd", diff_method="backprop")
    def get_reduced_dm(theta):
        ansatz_vqsl(theta)
        return qml.density_matrix(wires=list(range(N_A)))

    @qml.qnode(dev, interface="autograd", diff_method="backprop")
    def overlap_probs(theta,phi):
        ansatz_vqsl(theta)
        qml.QubitUnitary(UX,wires=list(range(N_A)))
        ansatz_vfe(phi)
        qml.adjoint(ansatz_vqsl)(theta)
        return qml.probs(wires=list(range(N_TOTAL)))

    rho_for_grad = np.array(rho, dtype=complex)
    rho_purity = float(ordinary_np.real(ordinary_np.trace(rho@rho)))

    def full_hs(theta):
        chi = get_reduced_dm(theta)
        return np.real(np.trace(chi @ chi)) - 2.0*np.real(np.trace(chi @ rho_for_grad)) + rho_purity

    def fid(theta, phi):
        return np.sqrt(overlap_probs(theta,phi)[0] + 1e-12)

    seed = full_training_seed(purity, sample_id, run_id, "fixed_purification")
    gen = ordinary_np.random.default_rng(seed)
    theta = np.array(gen.normal(0.0,0.05,size=(L,N_TOTAL,3)),requires_grad=True)
    opt = qml.AdamOptimizer(stepsize=VQSL_LR)
    best_hs = float(full_hs(theta))
    best_theta = ordinary_np.array(theta,copy=True)
    best_epoch=0
    for ep in range(1,VQSL_EPOCHS+1):
        if ep == int(VQSL_EPOCHS*0.6)+1:
            opt.stepsize=0.05
        if ep == int(VQSL_EPOCHS*0.8)+1:
            opt.stepsize=0.01
        theta=opt.step(full_hs,theta)
        hs_now=float(full_hs(theta))
        if hs_now < best_hs:
            best_hs=hs_now
            best_theta=ordinary_np.array(theta,copy=True)
            best_epoch=ep
        if ep % 50 ==0 or ep==1:
            print(f"  [Fixed P={purity} #{sample_id}] VQSL {ep:3d} | HS={hs_now:.6e} | best={best_hs:.6e}",flush=True)
        if hs_now < VQSL_EARLY_STOP_HS:
            print(f"  VQSL 已提前达到 {VQSL_EARLY_STOP_HS:.1e}，epoch={ep}",flush=True)
            break
    theta_best = np.array(best_theta,requires_grad=False)
    chi=ordinary_np.asarray(get_reduced_dm(theta_best),dtype=complex)
    chi = 0.5*(chi+chi.conj().T)
    chi/=ordinary_np.trace(chi)
    chi_qfi_exact=qfi_spectral(chi)
    chi_f_exact=root_fidelity_exact(chi,UX@chi@UX.conj().T)

    best_fid=-1.0
    best_restart=-1
    best_vfe_epoch=-1
    for restart in range(1,VFE_RESTARTS+1):
        gen = ordinary_np.random.default_rng(full_training_seed(purity, sample_id, run_id, "fixed_vfe") + restart)
        phi = np.array(gen.normal(0.0,0.05,size=vfe_shape),requires_grad=True)
        opt2=qml.AdamOptimizer(stepsize=VFE_LR)
        f0=float(fid(theta_best,phi))
        if f0>best_fid:
            best_fid, best_restart,best_vfe_epoch=f0,restart,0
        for ep in range(1,VFE_EPOCHS+1):
            if ep==int(VFE_EPOCHS*0.5)+1: opt2.stepsize=0.05
            if ep==int(VFE_EPOCHS*0.85)+1: opt2.stepsize=0.01
            phi=opt2.step(lambda x:-fid(theta_best,x),phi)
            f_now=float(fid(theta_best,phi))
            if f_now>best_fid:
                best_fid,best_restart,best_vfe_epoch=f_now,restart,ep
        print(f"  [Fixed P={purity} #{sample_id}] VFE restart={restart}/{VFE_RESTARTS} max_global_fid={best_fid:.8f}",flush=True)

    # Rot(alpha,beta,gamma) = three elementary 1Q rotations for a fair basis-gate count.
    prep_ops = []
    for _ in range(L):
        for wire in range(N_TOTAL):
            prep_ops.extend([("RZ",wire), ("RY",wire), ("RZ",wire)])
        for wire in range(N_TOTAL):
            prep_ops.append(("CNOT",wire,(wire+1)%N_TOTAL))
    resources = logical_gate_resources(prep_ops)
    qfi_est=qfi_finite_difference(best_fid)
    return {
        "purity":purity,"sample_id":sample_id,"run_id":run_id,"method":"Fixed HEA", "state_seed":state_seed(purity,sample_id),
        "fixed_depth_L":L,"num_params_vqsl":L*N_TOTAL*3,**resources,"hs_error":best_hs,"hs_pass_1e-3":int(best_hs<HS_THRESHOLD_FOR_REPORT),
        "vqsl_best_epoch":best_epoch,"vfe_best_restart":best_restart,"vfe_best_epoch":best_vfe_epoch,
        "root_fidelity_exact":f_exact,"root_fidelity_variational":best_fid,
        "qfi_exact_spectral":qfi_exact,"qfi_exact_delta":qfi_exact_delta,"qfi_estimated":qfi_est,
        "qfi_abs_error_spectral":abs(qfi_est-qfi_exact),
        "qfi_abs_error_delta":abs(qfi_est-qfi_exact_delta),
        "prepared_state_exact_qfi":chi_qfi_exact,
        "prepared_state_exact_root_fidelity":chi_f_exact,
        "runtime_seconds":time.time()-t_start,
    }


def configuration_signature():
    return current_config_signature({
        "algorithm": "fixed_HEA", "purities": PURITIES, "L": FIXED_DEPTH_BY_PURITY,
        "VQSL_EPOCHS": VQSL_EPOCHS, "VQSL_LR": VQSL_LR,
        "VQSL_EARLY_STOP_HS": VQSL_EARLY_STOP_HS,
        "VFE_LAYERS": VFE_LAYERS, "VFE_EPOCHS": VFE_EPOCHS,
        "VFE_RESTARTS": VFE_RESTARTS, "VFE_LR": VFE_LR,
        "target_rule": "np.default_rng_20261123+100*P*100+id_v1",
        "repeat_seed_v": 1,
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
                        raise RuntimeError(f"Resumed fixed-state hash mismatch: {key}")
                    rows.append(old)
                    print(f"[skip] fixed: P={purity} sample={sample_id} run={run_id}", flush=True)
                    continue
                print(f"\n[fixed] P={purity} state={sample_id}/{N_STATES} full_run={run_id}/{N_FULL_TRAIN_RUNS} hash={sha[:12]}", flush=True)
                record = run_fixed(rho, purity, sample_id, run_id)
                record.update({"state_sha256": sha, "config_signature": sig})
                rows.append(record)
                save_csv(completed_csv, rows)
                print(f"DONE exact={record['qfi_exact_spectral']:.8f} "
                      f"estimated={record['qfi_estimated']:.8f} "
                      f"abs_err={record['qfi_abs_error_spectral']:.8f}", flush=True)
    save_csv(OUTPUT / "summary.csv", summarize_rows(rows, "Fixed HEA"))
    merge_if_ready("original")
    merge_if_ready("matched")
    print("Fixed HEA complete:", OUTPUT)


if __name__ == "__main__":
    main()
