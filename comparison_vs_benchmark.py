import os
import pickle
import numpy as np

# --- CONFIGURATION ---
EVAL_CKPT_DIR = "eval_ckpts"
BASELINE_STRAT = "agentq_generated"

SUCCESS_THRESHOLD = 0.05
BASELINE_GAP_MAX = 5.0  # omit samples where baseline gap_final > 3

# Strategy Groups
BETA_STRATS = ["beta_bayes", "beta_mixture", "stratified_beinit"]
STANDARD_STRATS = ["agentq_generated", "agentq_jitter", "random", "uniform"]

BETA_BEST_NAME = "Beta-Based (Best)"

# Display Order
FINAL_ORDER = STANDARD_STRATS + BETA_STRATS + [BETA_BEST_NAME]

import matplotlib.pyplot as plt



def load_pkl(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def paired_improvement_pct(baseline_gap: float, method_gap: float) -> float:
    """Improvement (%) = (baseline - method) / |baseline| * 100, where lower gap is better."""
    if baseline_gap is None or method_gap is None:
        return None
    if baseline_gap == 0:
        return 0.0
    return ((baseline_gap - method_gap) / abs(baseline_gap)) * 100.0


def fmt_mean_std(x, decimals=2, suffix=""):
    if len(x) == 0:
        return "N/A"
    return f"{np.mean(x):.{decimals}f} ± {np.std(x):.{decimals}f}{suffix}"


def get_best_beta_for_sample(strategies: dict):
    """
    Oracle selection within BETA_STRATS for a single sample.
    Primary: lowest gap_final. Tie-breaker: lowest runtime.
    Returns dict with keys gap_final, runtime, converged_iter or None.
    """
    best = None
    for name in BETA_STRATS:
        m = strategies.get(name, None)
        if m is None:
            continue
        gap = m.get("gap_final", None)
        runtime = m.get("runtime", None)
        conv_iter = m.get("converged_iter", None)
        if gap is None or runtime is None:
            continue

        if best is None:
            best = {"gap_final": gap, "runtime": runtime, "converged_iter": conv_iter}
        else:
            if gap < best["gap_final"] or (abs(gap - best["gap_final"]) < 1e-12 and runtime < best["runtime"]):
                best = {"gap_final": gap, "runtime": runtime, "converged_iter": conv_iter}
    return best


def main():
    if not os.path.exists(EVAL_CKPT_DIR):
        print(f"[FATAL] Directory {EVAL_CKPT_DIR} not found.")
        return

    ckpt_files = [f for f in os.listdir(EVAL_CKPT_DIR) if f.endswith(".pkl")]
    print(f"[INFO] Aggregating results from {len(ckpt_files)} samples...")

    # Aggregation structure per method
    agg = {
        name: {
            "gaps": [],
            "times": [],
            "iters": [],
            "success": 0,
            "paired": 0,
            "impr": [],
        }
        for name in FINAL_ORDER
    }

    kept_samples = 0
    filtered_out = 0

    for ckpt_file in ckpt_files:
        try:
            res = load_pkl(os.path.join(EVAL_CKPT_DIR, ckpt_file))
            strategies = res.get("strategies", {})

            # --- baseline filter ---
            base = strategies.get(BASELINE_STRAT, None)
            base_gap = None if base is None else base.get("gap_final", None)

            if base_gap is None or base_gap > BASELINE_GAP_MAX:
                filtered_out += 1
                continue

            kept_samples += 1

            # 1) Standard + individual beta rows (paired per method)
            for name in STANDARD_STRATS + BETA_STRATS:
                m = strategies.get(name, None)
                if m is None:
                    continue

                gap = m.get("gap_final", None)
                runtime = m.get("runtime", None)
                conv_iter = m.get("converged_iter", None)

                if gap is None or runtime is None:
                    continue

                imp = paired_improvement_pct(base_gap, gap)
                if imp is None:
                    continue

                agg[name]["paired"] += 1
                agg[name]["gaps"].append(gap)
                agg[name]["times"].append(runtime)
                agg[name]["impr"].append(imp)

                if gap <= SUCCESS_THRESHOLD:
                    agg[name]["success"] += 1
                    if conv_iter is not None:
                        agg[name]["iters"].append(conv_iter)

            # 2) Beta-Based (Best) oracle row (paired with baseline)
            best_beta = get_best_beta_for_sample(strategies)
            if best_beta is not None:
                gap = best_beta["gap_final"]
                runtime = best_beta["runtime"]
                conv_iter = best_beta.get("converged_iter", None)

                imp = paired_improvement_pct(base_gap, gap)
                if imp is not None:
                    name = BETA_BEST_NAME
                    agg[name]["paired"] += 1
                    agg[name]["gaps"].append(gap)
                    agg[name]["times"].append(runtime)
                    agg[name]["impr"].append(imp)

                    if gap <= SUCCESS_THRESHOLD:
                        agg[name]["success"] += 1
                        if conv_iter is not None:
                            agg[name]["iters"].append(conv_iter)

        except Exception as e:
            print(f"[WARN] Error reading {ckpt_file}: {e}")

    # --- PRINT TABLE ---
    headers = [
        "Initialization Method",
        "Mean Residual Energy",
        "Paired Improv. vs Baseline (mean±std)",
        "Paired Improv. Median",
        "Success Probability",
        "Convergence Latency",
        "Time-to-Solution (s)",
        "N (paired)"
    ]

    row_fmt = "{:<22} | {:<22} | {:<32} | {:<18} | {:<18} | {:<18} | {:<18} | {:<10}"
    divider = "-" * 178

    print("\n" + "=" * 178)
    print("COMPARATIVE ANALYSIS: VQE INITIALIZATION STRATEGIES (PAIRED METRICS, ALL BETA + BETA-BEST)")
    print("=" * 178)
    print(f"[INFO] Kept {kept_samples} samples; filtered out {filtered_out} (baseline gap missing or > {BASELINE_GAP_MAX}).")
    print(row_fmt.format(*headers))
    print(divider)

    for strat in FINAL_ORDER:
        d = agg[strat]
        n = d["paired"]
        if n == 0:
            continue

        mean_gap = np.mean(d["gaps"])
        std_gap = np.std(d["gaps"])

        if strat == BASELINE_STRAT:
            impr_meanstd = "--- (Baseline)"
            impr_med = "---"
        else:
            impr_meanstd = fmt_mean_std(d["impr"], decimals=2, suffix="%")
            impr_med = f"{np.median(d['impr']):.2f}%"

        succ_rate = (d["success"] / n) * 100.0

        if len(d["iters"]) > 0:
            lat_str = f"{np.mean(d['iters']):.1f} iters"
        else:
            lat_str = "N/A"

        time_avg = np.mean(d["times"])

        print(row_fmt.format(
            strat,
            f"{mean_gap:.4f} ± {std_gap:.4f}",
            impr_meanstd,
            impr_med,
            f"{succ_rate:.1f}%",
            lat_str,
            f"{time_avg:.2f}",
            str(n)
        ))

    print("=" * 178)
    print(f"* Success Threshold: gap_final <= {SUCCESS_THRESHOLD}")
    print(f"* Baseline filter: dropped any sample with baseline gap_final > {BASELINE_GAP_MAX} (or missing).")
    print(f"* Paired metrics: a method contributes only on samples where BOTH baseline and the method have valid gap_final/runtime.")
    print(f"* '{BETA_BEST_NAME}' is an oracle per-sample selection among {BETA_STRATS} (lowest gap; tie-breaker runtime).")
    print("\n")


if __name__ == "__main__":
    main()
