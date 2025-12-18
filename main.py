import os
import json
import re
import pickle
import random 
import torch 
from typing import List, Tuple, Dict, Optional

import numpy as np
import pennylane as qml
import pennylane.numpy as qnp
import scipy.stats as ss
from scipy.stats import truncnorm, beta
import time


########################################################
# CONFIG: tweak these constants to control evaluation
########################################################

# Path to AgentQ output JSON (list of samples)
AGENTQ_JSON_PATH = "quantum_circuits_output_1.json"

# Set the desired number of sequential samples to evaluate (0 to N-1)
NUM_SAMPLES_TO_EVAL = 580

# Maximum number of optimisation steps for the VQE runs
MAX_ITERS = 1000

# Learning rate for VQE optimiser (Adam)
LEARNING_RATE = 0.005

# Data source for Beta/Uniform fitting:
AGENTQ_BETA_SOURCE = "both"

# Init strategies to compare:
# FIX: Using the explicit list as requested.
INIT_STRATEGIES = ["random", "uniform", "beta_bayes", "beta_mixture", "agentq_generated"] 

# Energy-gap tolerance for "convergence" (E - E_exact <= GAP_TOL)
GAP_TOL = 0.001

# Whether to also use a plateau criterion |E_k - E_{k-1}| <= DELTA_TOL
USE_PLATEAU_STOP = True
DELTA_TOL = 0.001
PLATEAU_PATIENCE = 5

# Convergence threshold for energy stabilization (detects plateau in optimization)
CONVERGENCE_THRESHOLD = DELTA_TOL 

# Output directory for saving eval results
CKPT_DIR = "eval_ckpts"

########################################################
# BEINIT-style initialisation functions (on [0,1])
########################################################

def init_beta(a: float, b: float, shape: Tuple[int, ...]) -> qnp.ndarray:
    sz = int(np.prod(shape))
    return qnp.random.beta(a, b, size=sz).reshape(shape)


def init_trunc_normal(l: float, h: float, shape: Tuple[int, ...]) -> qnp.ndarray:
    sz = int(np.prod(shape))
    r = truncnorm.rvs(l, h, size=sz).reshape(shape)
    return qnp.array(r, requires_grad=True)


def init_uniform(l: float, h: float, shape: Tuple[int, ...]) -> qnp.ndarray:
    sz = int(np.prod(shape))
    return qnp.random.uniform(l, h, size=sz).reshape(shape)


def init_beta_ebayes_mixture(data, shape: Tuple[int, ...], mixture_weight: float = 0.2) -> qnp.ndarray:
    """
    Modified BEINIT: Beta-Uniform Mixture.
    mixture_weight (0.0 to 1.0): How much 'pure random' exploration to add.
    """
    # 1. Standard BEINIT Fitting (Keep this part)
    data_r = np.asarray(data, dtype=float).flatten() 
    sz = int(np.prod(shape))
    dmin, dmax = np.min(data_r), np.max(data_r)
    a_min, b_min = 1e-4, 1e-4

    if dmax - dmin < 1e-12: 
        a, b = 1.0, 1.0 
    else:
        data_n = np.clip((data_r - dmin) / (dmax - dmin), a_min, 1.0 - a_min) 
        try:
            a, b, _, _ = beta.fit(data_n, floc=0, fscale=1)
        except RuntimeError:
            a, b = 1.0, 1.0 

    a = np.maximum(a, a_min)
    b = np.maximum(b, b_min)
    
    # 2. THE CHANGE: Generate Mixture
    # Decide which params come from Beta vs Uniform
    # mask = 1 for Beta, 0 for Uniform
    num_uniform = int(sz * mixture_weight)
    num_beta = sz - num_uniform
    
    # Generate parts
    beta_samples = qnp.random.beta(a=a, b=b, size=num_beta)
    uniform_samples = qnp.random.uniform(0, 1, size=num_uniform) # Normalized 0-1
    
    # Shuffle and merge
    combined = np.concatenate([beta_samples, uniform_samples])
    np.random.shuffle(combined)
    
    return combined.reshape(shape)

def init_uniform_norm(data, shape: Tuple[int, ...]) -> qnp.ndarray:
    """
    Uniform initialisation with bounds fitted from problem-derived data.
    """
    dr = np.asarray(data, dtype=float).flatten() 
    sz = int(np.prod(shape))
    dmin, dmax = np.min(dr), np.max(dr)
    
    r_min = 1e-4
    
    if dmax - dmin < 1e-12:
        l, h = 0.0, 1.0
    else:
        data_n = (dr - dmin) / (dmax - dmin)
        data_n = np.clip(data_n, 0.0, 1.0) 
        
        l, h = ss.uniform.fit(data_n)

    l = np.maximum(l, 0.0)
    h_range = np.minimum(l + h, 1.0) 
    
    if h_range - l < r_min:
        h_range = np.minimum(l + r_min, 1.0)
        
    # print(f"[init_uniform_norm] range=[{l:.4f}, {h_range:.4f}]")
    return qnp.random.uniform(l, h_range, size=sz).reshape(shape)


def rescale_to_angle(vals: qnp.ndarray, mode: str = "symmetric") -> qnp.ndarray:
    if mode == "symmetric":
        return (2 * np.pi) * vals - np.pi
    else:
        raise ValueError(f"Unknown rescale mode: {mode}")

PARAM_INIT_DICT = {
    "uniform": init_uniform_norm,
    "beta_bayes": lambda d, s: init_beta_ebayes_mixture(d, s, mixture_weight=0.0), # Pure BEINIT
    "beta_mixture": lambda d, s: init_beta_ebayes_mixture(d, s, mixture_weight=0.2), # The "Small Change"
}

########################################################
# AgentQ feature extraction (for BEINIT data-driven init)
########################################################

def extract_agentq_features_from_metrics(metrics: dict,
                                         source: str = "hamiltonian") -> np.ndarray:
    """
    Build a 1D 'data' vector from an AgentQ dataset_metrics dict.
    """
    features: List[float] = []

    # 1) Hamiltonian coefficients
    if source in ("hamiltonian", "both"):
        h_str = metrics.get("cost_hamiltonian", "")
        h_clean = h_str.replace(" ", "")
        parts = h_clean.replace("-", "+-").split("+")
        for part in parts:
            if not part: continue
            if "*" not in part: continue
            coef_str, _op_str = part.split("*", 1)
            try:
                coef = float(coef_str)
                features.append(coef)
            except ValueError:
                continue

    # 2) Graph edge capacities
    if source in ("graph", "both"):
        g_str = metrics.get("graph", None)
        if g_str:
            g_obj = json.loads(g_str)
            edges = g_obj.get("edges", [])
            for e in edges:
                val = e.get("weight", e.get("capacity", e.get("value", None)))
                if val is not None:
                    features.append(float(val))

    if not features:
        return np.array([0.0, 1.0], dtype=float)

    return np.asarray(features, dtype=float)


########################################################
# AgentQ Hamiltonian and circuit parsers
########################################################

def parse_cost_hamiltonian_to_pl(cost_str: str, debug: bool = False) -> qml.Hamiltonian:
    cost_clean = cost_str.replace(" ", "")
    parts = cost_clean.replace("-", "+-").split("+")
    coeffs = []
    ops = []
    
    for part_idx, part in enumerate(parts):
        if not part: continue
        if "*" not in part: continue
        coef_str, op_str = part.split("*", 1)
        try:
            coef = float(coef_str)
        except ValueError: continue

        if op_str.startswith("(") and op_str.endswith(")"):
            op_body = op_str[1:-1]
        else:
            op_body = op_str

        if "@Z(" in op_body:
            terms = op_body.split("@")
            pl_ops = []
            for t in terms:
                m = re.match(r"Z\((\d+)\)", t)
                if not m: raise ValueError(f"Unexpected operator term: {t}")
                idx = int(m.group(1))
                pl_ops.append(qml.PauliZ(idx))
            op = pl_ops[0]
            for extra in pl_ops[1:]: op = op @ extra
        else:
            m = re.match(r"Z\((\d+)\)", op_body)
            if not m: raise ValueError(f"Unexpected operator: {op_body}")
            idx = int(m.group(1))
            op = qml.PauliZ(idx)

        coeffs.append(coef)
        ops.append(op)

    if not coeffs: raise ValueError("No terms parsed.")
    return qml.Hamiltonian(coeffs, ops)

# --- GLOBAL GATE DEFINITIONS (Ensure these are at the top level) ---
PARAMETRIZED_GATES = {"rx", "ry", "rz", "crz", "cry", "crx"} 
NON_PARAMETRIZED_GATES = {"h", "cx", "cz", "swap", "s", "t", "x", "y", "z"}

def parse_agentq_qasm_to_gates(qasm_str: str, debug: bool = False) -> List[dict]:
    """
    Robust parser that handles optional parameters without strict Regex.
    Captures 'h q[0];' and 'rx(0.5) q[0];' correctly.
    """
    gates = []
    
    for raw in qasm_str.splitlines():
        # 1. Clean up line
        line = raw.split("//")[0].strip() # Remove comments
        if not line: continue
        if line.startswith(("OPENQASM", "include", "bit", "qubit", "measure", "c", "q")): continue
        if not line.endswith(";"): continue 

        content = line[:-1].strip() # Remove semicolon
        
        # 2. Split Gate vs Wires
        # "rx(0.5) q[0]" -> parts=["rx(0.5)", "q[0]"]
        parts = content.split(None, 1) 
        if len(parts) != 2: continue
        
        gate_part, wires_part = parts
        
        # 3. Parse Wires
        wires = [int(w) for w in re.findall(r"\[(\d+)\]", wires_part)]
        if not wires: continue

        # 4. Parse Gate Name & Params
        val = None
        if "(" in gate_part:
            # Parametrized: rx(0.123)
            gname, p_str = gate_part.split("(", 1)
            gname = gname.lower().strip()
            p_str = p_str.rstrip(")").strip()
            try:
                val = float(p_str)
            except ValueError:
                val = 0.0 # Default if empty
        else:
            # Non-Parametrized: h, cx
            gname = gate_part.lower().strip()

        # 5. Classify
        if gname in PARAMETRIZED_GATES:
            # Ensure parameter exists (default 0.0)
            param_val = val if val is not None else 0.0
            gates.append({"type": gname, "wires": wires, "param": param_val, "is_param": True})
        
        elif gname in NON_PARAMETRIZED_GATES:
            gates.append({"type": gname, "wires": wires, "param": None, "is_param": False})

    if not gates: raise ValueError("No valid gates parsed.")
    return gates

def extract_initial_params_from_qasm(qasm_str: str) -> np.ndarray:
    """
    Extracts parameter vector from the full gate list.
    Relies on the same parsing logic to ensure 1:1 mapping.
    """
    # Reuse the robust parser to guarantee consistency
    gates = parse_agentq_qasm_to_gates(qasm_str)
    
    # Only keep the parameters from gates marked 'is_param'
    params = [g["param"] for g in gates if g["is_param"]]
    
    return np.asarray(params, dtype=float)


########################################################
# Validation & Diagnostics
########################################################

def validate_hamiltonian_and_gates(H: qml.Hamiltonian, gates: List[dict], n_qubits: int):
    validation = {
        "num_h_terms": None, "h_coeffs": None, "num_gates": len(gates),
        "max_qubit_in_h": None, "max_qubit_in_gates": None, "issues": []
    }
    
    try:
        if hasattr(H, 'coefficients'):
            h_coeffs = list(H.coefficients)
            h_observables = H.observables
        elif hasattr(H, 'ops'):
            h_coeffs = list(H.coeffs) if hasattr(H, 'coeffs') else []
            h_observables = H.ops
        else:
            h_coeffs = []
            h_observables = []
        
        validation["num_h_terms"] = len(h_coeffs)
        
        for obs in h_observables:
            if hasattr(obs, 'wires'):
                wires = list(obs.wires)
                if wires:
                    max_w = max(wires)
                    if validation["max_qubit_in_h"] is None:
                        validation["max_qubit_in_h"] = max_w
                    else:
                        validation["max_qubit_in_h"] = max(validation["max_qubit_in_h"], max_w)
    except Exception as e:
        validation["issues"].append(f"Error checking H observables: {e}")
    
    for g in gates:
        wires = g.get("wires", [])
        if wires:
            max_w = max(wires)
            if validation["max_qubit_in_gates"] is None:
                validation["max_qubit_in_gates"] = max_w
            else:
                validation["max_qubit_in_gates"] = max(validation["max_qubit_in_gates"], max_w)
    
    if validation["max_qubit_in_h"] is not None and validation["max_qubit_in_h"] >= n_qubits:
        validation["issues"].append(f"Hamiltonian uses qubit {validation['max_qubit_in_h']} but only {n_qubits} qubits available")
    
    return validation


def check_energy_validity(E_final: float, E_exact: float, init_name: str):
    gap = E_final - E_exact
    if gap < -1e-6:
        # NOTE: This returns the warning needed for the output, 
        # indicating an issue with Hamiltonian/parsing/baseline energy.
        return (f"[WARNING] [{init_name}] Energy {E_final:.6f} is BELOW exact {E_exact:.6f} "
                f"(gap={gap:.6f}). Check Hamiltonian/circuit parsing!")
    if gap > 10.0:
        return (f"[WARNING] [{init_name}] Very large gap {gap:.6f}.")
    return None


########################################################
# VQE core run (with early stopping)
########################################################
def vqe_run(
    init_params: qnp.ndarray,
    H: qml.Hamiltonian,
    gates: List[dict],
    n_qubits: int,
    max_iters: int,
    lr: float,
    E_exact: Optional[float] = None,
    gap_tol: Optional[float] = None,
    use_plateau: bool = False,
    delta_tol: Optional[float] = None,
    patience: int = 5,
):
    # Use CPU default for stability (or lightning.qubit if installed)
    try:
        dev = qml.device("lightning.qubit", wires=n_qubits)
    except:
        dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def circuit(params):
        p_idx = 0
        for g in gates:
            w = g["wires"]
            
            # --- Type 1: Parametrized (Rotations) ---
            if g.get("is_param"):
                val = params[p_idx]
                p_idx += 1
                
                if g["type"] == "rx": qml.RX(val, wires=w[0])
                elif g["type"] == "ry": qml.RY(val, wires=w[0])
                elif g["type"] == "rz": qml.RZ(val, wires=w[0])
                elif g["type"] == "crz": qml.CRZ(val, wires=w)
                elif g["type"] == "cry": qml.CRY(val, wires=w)
                elif g["type"] == "crx": qml.CRX(val, wires=w)
            
            # --- Type 2: Topology (Entanglement/Basis) ---
            else:
                if g["type"] == "h": qml.Hadamard(wires=w[0])
                elif g["type"] == "cx": qml.CNOT(wires=w)
                elif g["type"] == "cz": qml.CZ(wires=w)
                elif g["type"] == "swap": qml.SWAP(wires=w)
                elif g["type"] == "x": qml.PauliX(wires=w[0])
        
        return qml.expval(H)

    opt = qml.AdamOptimizer(lr)
    params = qnp.array(init_params, requires_grad=True)
    energies = []
    converged_iter = None
    no_improve_count = 0
    prev_E = None

    for it in range(max_iters):
        params, E = opt.step_and_cost(circuit, params)
        E = float(E)
        energies.append(E)

        # Exact Convergence
        if E_exact is not None and gap_tol is not None:
            if (E - E_exact) <= gap_tol:
                converged_iter = it
                break

        # Plateau Convergence
        if use_plateau and delta_tol and prev_E:
            if abs(E - prev_E) <= delta_tol:
                no_improve_count += 1
                if no_improve_count >= patience:
                    converged_iter = it
                    break
            else:
                no_improve_count = 0
        prev_E = E

    # Return empty list for gradvars to maintain compatibility
    return params, energies, [], converged_iter

########################################################
# Evaluation loop
########################################################

def save_ckpt(path: str, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def run_evaluation():
    # Load data
    if not os.path.exists(AGENTQ_JSON_PATH):
        print(f"[FATAL] Input file not found: {AGENTQ_JSON_PATH}")
        return
    
    with open(AGENTQ_JSON_PATH, "r") as f:
        agentq_runs_all = json.load(f)

    # Sample Selection
    indices_to_run = list(range(len(agentq_runs_all)))[:NUM_SAMPLES_TO_EVAL]
    print(f"[INFO] Running sequential evaluation on first {len(indices_to_run)} samples.")

    all_results = []
    
    # --- BATCH LOOP ---
    for i, idx in enumerate(indices_to_run):
        sample = agentq_runs_all[idx]
        metrics = sample.get("dataset_metrics", {})
        
        # 1. Validation & Parsing
        if not metrics.get("solution") or not metrics.get("exact_solution"):
            continue
            
        try:
            n_qubits = int(metrics["n_qubits"])
            cost_str = metrics["cost_hamiltonian"]
            qasm_str = sample["generated_circuit"]
            
            H = parse_cost_hamiltonian_to_pl(cost_str)
            gates = parse_agentq_qasm_to_gates(qasm_str)
            
            # Count ONLY parametrized gates
            num_params = sum(1 for g in gates if g.get("is_param"))
            if num_params == 0: continue

            sol = json.loads(metrics["solution"])
            ex_sol = json.loads(metrics["exact_solution"])
            
            E_agentq_base = float(sol["expectation_value"])
            E_exact = float(ex_sol["smallest_eigenvalues"][0])
            gap_base = E_agentq_base - E_exact
            
            X_feat = extract_agentq_features_from_metrics(metrics, source=AGENTQ_BETA_SOURCE)

        except Exception as e:
            print(f"[SKIP] Sample {idx} setup error: {e}")
            continue

        print(f"\n--- SAMPLE {i+1}/{len(indices_to_run)} (Index {idx}, Q={n_qubits}, P={num_params}) ---")
        print(f"[BASELINE] AgentQ E: {E_agentq_base:.6f} (Gap: {gap_base:.6f})")

        per_sample_results = {
            "sample_index": idx,
            "n_qubits": n_qubits,
            "num_params": num_params,
            "E_exact": E_exact,
            "strategies": {}
        }

        # --- 2. UNIFIED STRATEGY LIST CONSTRUCTION ---
        strategies_set = set(INIT_STRATEGIES)
        strategies_set.add("stratified_beinit")
        
        sorted_strats = sorted(list(strategies_set), key=lambda x: (x != "agentq_generated", x))

        # --- 3. EXECUTION LOOP ---
        for init_name in sorted_strats:
            try:
                theta0 = None
                
                # A. Initialization Logic
                if init_name == "agentq_generated":
                    theta0 = extract_initial_params_from_qasm(qasm_str)
                elif init_name == "random":
                    theta0 = np.random.uniform(-np.pi, np.pi, size=num_params)
                elif init_name == "stratified_beinit":
                    init_fn = PARAM_INIT_DICT["beta_bayes"]
                    base_vals = init_fn(X_feat.reshape(-1), (num_params,))
                    t_list = []
                    p_idx = 0
                    for g in gates:
                        if g.get("is_param"):
                            val_01 = base_vals[p_idx] if p_idx < len(base_vals) else 0.5
                            p_idx += 1
                            # Drivers -> Full range, Entanglers -> Small range
                            if g["type"] in ("rx", "ry", "u3"):
                                t_list.append(val_01 * 2 * np.pi - np.pi)
                            else:
                                t_list.append((val_01 - 0.5) * 0.4)
                    theta0 = np.array(t_list)
                elif init_name in PARAM_INIT_DICT:
                    init_fn = PARAM_INIT_DICT[init_name]
                    base_vals = init_fn(X_feat.reshape(-1), (num_params,))
                    theta0 = rescale_to_angle(base_vals)

                # B. Safety Checks
                if theta0 is None: continue
                if len(theta0) != num_params:
                    theta0 = np.resize(theta0, num_params)

                # C. Run VQE
                start_t = time.time()
                params_final, energies, _, conv_iter = vqe_run(
                    theta0, H, gates, n_qubits, MAX_ITERS, LEARNING_RATE,
                    E_exact=E_exact, gap_tol=GAP_TOL, use_plateau=USE_PLATEAU_STOP,
                    delta_tol=CONVERGENCE_THRESHOLD, patience=PLATEAU_PATIENCE
                )
                rt = time.time() - start_t
                
                E_final = float(energies[-1])
                gap_final = E_final - E_exact
                
                # Log Result (Fixed padding for long names)
                print(f"[VQE {init_name:<20}] Final E: {E_final:.6f} (Gap: {gap_final:.6f}, Iters: {len(energies)}, Time: {rt:.2f}s)")
                
                per_sample_results["strategies"][init_name] = {
                    "E_final": E_final, "gap_final": gap_final,
                    "energies": energies, "converged_iter": conv_iter, "runtime": rt
                }

            except Exception as e:
                print(f"  [ERROR] {init_name}: {e}")

        # Save
        ckpt_path = os.path.join(CKPT_DIR, f"sample{idx}_eval_multi_init.pkl")
        save_ckpt(ckpt_path, per_sample_results)
        all_results.append(per_sample_results)

    # --- 4. FINAL SUMMARY ---
    if not all_results: return
    print("\n" + "="*90)
    print(f"{'Strategy':<25} {'Mean Gap':<15} {'Success %':<15}")
    print("-" * 90)
    
    # Get list of all strategies found in results
    all_strats_found = set()
    for r in all_results: all_strats_found.update(r["strategies"].keys())
    
    for s in sorted(list(all_strats_found)):
        gaps = [r["strategies"][s]["gap_final"] for r in all_results if s in r["strategies"]]
        if not gaps: continue
        avg_gap = np.mean(gaps)
        success = sum(1 for g in gaps if g < 0.05) / len(gaps) * 100
        print(f"{s:<25} {avg_gap:<15.6f} {success:<15.1f}")
    print("="*90)

if __name__ == "__main__":
    run_evaluation()