# `tier2_agentic_kv_bounds`: Competitive Bounds, Exact Oracle Gaps, and Metastability Barriers for Two-Tier Agentic KV-Cache Eviction

**Author**: Chengyuan Liu (Capital Normal University, Beijing, China)

> **重要声明（Verification Scope）**：**CI 全绿只代表 CPU 侧形式化证明（Lean 4.14.0）、Z3/精确有理数验证、文献参数化合成仿真（`[TRACE-SIM:uncalibrated]`）与 GPU 脚本干跑通过，不代表 GPU 性能已验证。** 单卡成本曲线校准项当前保持 `[GPU-PENDING]`，需在 Colab 单卡执行 `bench_gpu.py` 后升级为 `[GPU-BENCH]`。

## Repository Contents
- `Tier2AgenticKV/Bounds.lean`, `Tier2AgenticKV.lean`, `Audit.lean`, `lean-toolchain`, `lakefile.toml`, `lake-manifest.json`: Pure Lean 4.14.0 operational state-machine proofs (`TwoTierLRU`/`lruRun`, `GDEntry`/`gdSubtract`, `HystState`/`hystRun`, plus 3 non-vacuous witnesses; 15 audited items, zero warnings, `[propext, Quot.sound]` only).
- `verify.py`: PEP 723 Z3 4.13.4 SMT + exact Python `fractions` LP dual certificate verifier (`records/verify_results.json`).
- `sim.py`: Standalone PEP 723 literature-parameterized synthetic discrete-event simulator (`[TRACE-SIM:uncalibrated]`, zero `z3` dependency so `uv run sim.py` works in isolation) with 5 independent seeds, bootstrap 95% CIs, HiGHS exact MILP Oracle, 4 synthetic traces (including `T1_synthetic_heavy_tail` & 2 negative controls), and $\pm 30\%$ sensitivity sweep (`records/sim_results.json`).
- `bench_gpu.py` & `gpu_jobs.json`: Colab single-GPU calibration harness (`--smoke`, `--job calib_cost_curve`, `--dry-run`, total est. 12 GPU min).
- `make_tables.py`: Deterministically generates `tables/tab_*.tex` strictly from `records/*.json`.
- `paper.tex` / `paper.pdf`, `VERIFICATION_AUDIT.md`, `ORIGINALITY_REVIEW.md`, `guide.zh.md`, `CHANGELOG.md`, `LICENSE`, `CITATION.cff`, `SHA256SUMS`.

## Reproduce Everything (CPU Only)

```bash
sha256sum -c SHA256SUMS
python3 verify.py
python3 sim.py
python3 bench_gpu.py --smoke --dry-run
python3 bench_gpu.py --job calib_cost_curve --dry-run
python3 make_tables.py
lake build -- -DwarningAsError=true
lake env lean -DwarningAsError=true Audit.lean
pdflatex -interaction=nonstopmode paper.tex
pdflatex -interaction=nonstopmode paper.tex
```

## Optional Colab Single-GPU Calibration (Est. 12 Min on L4 24GB or A100 40GB)

```bash
python3 bench_gpu.py --smoke
python3 bench_gpu.py --job calib_cost_curve
python3 make_tables.py
```
