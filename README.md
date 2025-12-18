# BRIDG-Q: Barren-Plateau-Resilient Initialization with Data-Aware LLM-Generated Quantum Circuits

Codebase for *BRIDG-Q: Barren-Plateau-Resilient Initialization with Data-Aware LLM-Generated Quantum Circuits* paper

---

## Files

* `main.py`
  Core evaluation runner: parsing, initialization, VQE loop, checkpointing 

* `comparison_vs_benchmark.py`
  Aggregates checkpoints into paired metrics and summary tables (incl. oracle) 

---

## Run

```bash
python main.py
python comparison_vs_benchmark.py
```

Outputs:

* Per-instance checkpoints → `eval_ckpts/*.pkl`
* Printed paired comparison tables

---

## Key settings (edit in `main.py`)

```python
NUM_SAMPLES_TO_EVAL = 580
MAX_ITERS = 1000
LEARNING_RATE = 0.005
GAP_TOL = 0.001
INIT_STRATEGIES = [
  "agentq_generated",
  "random",
  "uniform",
  "beta_bayes",
  "beta_mixture",
  "stratified_beinit"
]
```

---

## Notes

* **Beta-Best** is an *oracle* (analysis only, not deployable).
* All metrics are **paired per instance** against AgentQ.
* Energy gap is the primary performance measure.

---

## Citation

If you use this code, please cite the BRIDG-Q paper and the original AgentQ and BEINIT works.