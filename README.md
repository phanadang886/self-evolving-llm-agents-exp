# Controlled Reproducibility Experiments: Experience-Driven Self-Evolution of LLM Agents

Companion reproducibility repository for **Section 4.8** and **Appendix A** of the course report:
*Tự tiến hóa dựa trên kinh nghiệm của tác tử sử dụng mô hình ngôn ngữ lớn (Experience-Driven Self-Evolution of LLM Agents)* — **Group 7, INT3209E 3, University of Engineering and Technology (UET–VNU)**.

## Environment

- **Platform:** Google Colab Pro (Python 3.13)
- **GPU:** `NVIDIA L4` (23,034 MiB VRAM)
- **Base model:** `Qwen/Qwen2.5-3B-Instruct` (`bfloat16`, deterministic greedy decoding `temperature=0.0` except where sampling is specified)
- **Embedder:** `sentence-transformers/all-MiniLM-L6-v2` (CPU)
- **Random seed:** `seed = 42`

> **Note on `PYTHONHASHSEED`:** `colab_controlled_experiment.ipynb` uses `random.Random(hash(item["id"]) & 0xFFFFFFFF)` to shuffle distractor passages. Because Python salts `hash()` per interpreter process when `PYTHONHASHSEED` is unset, exact passage orderings can vary slightly across sessions. The primary tables and figures in the report correspond **100% verbatim** to the executed notebook saved in this repository (`results/suite1_hotpotqa_results.json` and `results/suite2_tools_results.json`). Outputs from our earlier Colab API pilot run are preserved transparently under `results/archive_run1_api/`.

## Summary of Results (Primary Executed Run)

### Suite 1 — HotpotQA `distractor` (40 train / 40 test)

| Method | EM (%) | F1 (%) | Avg In Tok | Avg Tot Tok | Avg Lat (s) | Tok / Success |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (CoT, 1 trial) | 55.00 | 61.68 | 733.0 | 826.3 | 4.08 | 1502.3 |
| Reflexion (≤3 trials; avg 1.82) | **67.50** | **73.25** | 1603.5 | 1865.5 | 11.42 | 2763.6 |
| ExpeL-lite (R0, k=2) | 37.50 | 50.71 | 1041.8 | 1132.6 | **4.05** | 3020.3 |
| EvolveR-SFT-lite (no ret) | 57.50 | 63.58 | 733.0 | **823.4** | 5.49 | **1432.0** |
| EvolveR-SFT-lite (+ret k=3) | 57.50 | 66.38 | 788.9 | 880.0 | 5.53 | 1530.3 |

*Train split (n = 40):* Baseline EM = 35.0% (14/40, F1 = 44.28%); Reflexion (≤2) EM = 45.0% (18/40, F1 = 59.08%, 4 fail→success pairs).  
*EvolveR-SFT-lite (LoRA r = 8, 2 epochs on 18 solved trajectories):* `Epoch 1 loss: 0.3368`, `Epoch 2 loss: 0.2634`.

### Suite 2 — Python Tool Synthesis & Sandbox Verification (4 train / 15 test)

| Category (n) | w/o Tool Exp (FP / Pass@3) | w/ Tool Exp (FP / Pass@3) | Avg Repair (w/o) | Avg Repair (w/) |
| :--- | :---: | :---: | :---: | :---: |
| `excel_style` (5) | 0/5 (0.0%) / 0/5 | 0/5 (0.0%) / 0/5 | 2.00 | 2.00 |
| `csv_dirty` (6) | **3/6 (50.0%)** / **3/6** | 1/6 (16.7%) / 1/6 | **1.00** | 1.67 |
| `json_agg` (4) | **3/4 (75.0%)** / 3/4 | 0/4 (0.0%) / 3/4 | **0.50** | 1.25 |
| **Overall (15)** | **6/15 (40.0%)** / **6/15** | 1/15 (6.7%) / 4/15 | **1.20** | 1.67 |

Within a 160-token distillation budget, the 3B model hallucinated the green hex code as `'0000FF'` (blue) and truncated rule 3 mid-sentence — collapsing first-pass accuracy from `6/15` to `1/15` while sandbox error feedback rescued `3/4` nested-JSON tasks (`Pass@3 = 4/15`).

## Repository Structure

```
.
├── colab_controlled_experiment.ipynb      # Executed Colab notebook with all cell outputs
├── colab_experiment_runner.py             # Standalone Python runner script
├── results/
│   ├── suite1_hotpotqa_results.json       # Primary Run 2 HotpotQA metrics & extracted insights
│   ├── suite2_tools_results.json          # Primary Run 2 Tool Sandbox metrics & raw rules
│   └── archive_run1_api/                  # Earlier Colab API pilot run (transparent archive)
└── screenshots/
    ├── cell1_gpu_setup.png
    ├── cell2_hotpotqa_baseline_reflexion.png
    ├── cell4_evolver_sft.png
    └── cell5_mem2evolve_tools.png
```

## Execution Screenshots

![Cell 1: GPU check and model loading](screenshots/cell1_gpu_setup.png)
![Cell 2: HotpotQA Baseline and Reflexion](screenshots/cell2_hotpotqa_baseline_reflexion.png)
![Cell 4: EvolveR-SFT-lite training and eval](screenshots/cell4_evolver_sft.png)
![Cell 5: Mem2Evolve-lite tool synthesis](screenshots/cell5_mem2evolve_tools.png)
