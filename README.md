# The Library of Circuits

Independent empirical study, mechanistic dissection, and zero-training OOD fix (**The Librarian**) for [Shonu (`@shonuudle`)](https://github.com/ParkingSoman/Cale_Experimentation)'s zero-gradient MoE neuron-carving cartridges on `Qwen4-35B-A3B` ([HF MLX weights](https://huggingface.co/parkingsoman/Qwen4-35B-A3B-Programmable-Cartridges-MLX)).

All experiments run **100% locally on an Apple M1 Pro (16 GB unified memory)** via MLX (`$0` cloud GPU spend).

## Key Findings

1. **Layer-by-layer MoE geometry (`exp1_geometry.py`):**
   - Across all 7 shipped `5.97B` cartridges (`40 layers × 256 experts = 10,240 experts`), **48.0%–55.0%** of experts are pruned down to the empty `<=2`-neuron floor (Gini `0.775–0.804`; `84.5%–89.5%` of surviving neurons sit in the top 20% of experts).
   - **Hourglass depth profile:** domain overlap across 6 specialists is high in early layers (`L0–L9`: weighted Jaccard `0.406`, `35.2` universal experts/layer), diverges sharply in mid-layers (`L10–L29`: `0.336`, `49.7` exclusive experts/layer; Math vs Creative is `74.5%` disjoint), and re-converges in late layers (`L30–L39`: `0.374`).
   - **Micro-Jev readout collapse:** three unrelated `99.5%`-pruned classifiers (`jev_shell_0p5`, `jev_router_0p5`, `jev_legal_0p5`) share `0.888` cosine similarity in `L30–L39`, indicating a shared `<think>\n</think>\n` formatting/readout circuit.

2. **The Librarian — 0-token OOD detection & 120 KB auto-router (`exp3_librarian.py`):**
   - Scoring the frozen base router's prefill routing against each cartridge's static `20 KB` surviving-neuron table detects out-of-domain prompts for `math_6b_k1` with **0.9990 AUROC** before generating token 1, and predicts `<think>` loops with **0.9263 AUROC**.
   - Across 6 domains (80 prompts), the zero-training **Librarian** selects the right cartridge at **90.0%** (zero-prompt raw argmax & static budget norm) and **95.0%** (strict 5-fold cross-validated z-score, zero eval leakage) using **`6 × 20 KB = 120 KB`** and **0 extra model parameters**.
   - **Negative result on router masking:** blocking or renormalizing away from empty-floor experts at inference time (`renorm_live_gt8`, `sink_topk_gt16`, `sink_topk_gt64`) fails to fix OOD loops (**100% OOD loop rate**) and degrades in-domain math (`41.7% → 0.0%–16.7%`).

3. **Adversarial, template-perturbation & TF-IDF evaluation of Micro-Jev (`exp2_micro_jev.py`):**
   - A `0.1 ms` TF-IDF + logistic regression baseline trained *only* on Shonu's 20 calibration donors beats shipped `jev_legal_0p5` (`85.0%` vs `78.3%`), `jev_router_0p5` (`80.0%` vs `76.7%`), and `jev_shell_0p1` (`83.3%` vs `73.3%`).
   - `jev_shell_0p5` (`99.5%` pruned, `2.10B` total active+backbone params) beats TF-IDF on semantic obfuscated attacks (`100.0%` vs `86.7%` word / `66.7%` char TF-IDF) and 30 minimal pairs (`0.947` vs `0.787` AUROC), but fails benign quoting/dry-run commands (`33.3%` acc) and loses `33.3` pts under template rewording until recalibrated.
   - `jev_shell_0p1` (`99.9%` pruned) collapses below chance (`0.347–0.389` AUROC) under 4-word template rewording.

4. **Real-benchmark stress-test on stratified `MATH-500` vs native `Qwen3-4B-4bit` (`exp4_math500_vs_native.py`):**
   - Reproduces Shonu's `MATH_24` anchor (`17/24 = 70.8%` strict EOS), but drops to **`8/30 = 26.7%`** (`66.7%` loop/cap rate, `22.8 tok/s`, `18.7 GB` total disk) on stratified `MATH-500` (`6/level`, Levels 1–5, `640`-token cap).
   - Native `mlx-community/Qwen3-4B-4bit` (`enable_thinking=False`, `2.3 GB` disk, `45.9–56.1 tok/s`) outperforms `math_6b_k1` on both `MATH_24` (`18/24 = 75.0%`) and `MATH-500` (**`18/30 = 60.0%`**, **`2.25×` higher**, `83.3%` on L1–L3) at the exact same `640`-token cap and symmetric grader, without OOD looping.

## Reproducing

```bash
# 1. Install environment (Apple Silicon / MLX)
uv sync

# 2. Clone reference eval definitions (optional: set CALE_REPO=/path/to/Cale_Experimentation)
git clone --depth 1 https://github.com/ParkingSoman/Cale_Experimentation ../cale-ref

# 3. Extract exact [40, 256] kept-neuron occupancy maps for all 11 cartridges (HTTP Range, no full download!)
uv run python extract_occupancy_fast.py
uv run python exp1_geometry.py

# 4. Download shared backbone + cartridges into ./weights/ (see HuggingFace repo above), then run:
uv run python exp2_micro_jev.py
uv run python exp3_librarian.py
uv run python exp4_math500_vs_native.py --per-level 6 --max-tokens 640

# 5. Record per-token router traces & render 2560x1440 @ 60fps video + 48kHz stereo sonified audio
uv run python record_video_traces.py
uv run python render_bookshelf_cinema.py
```

## Repo Structure

- `extract_occupancy_fast.py` — HTTP Range safetensors header/remap extractor for all 11 cartridges (`occupancy/*.npy`)
- `exp1_geometry.py` — Concentration, Gini, pairwise Jaccard/cosine, and layer-by-layer hourglass analysis
- `exp2_micro_jev.py` — TF-IDF baselines, 60-item adversarial ShellGuard suite, and template-perturbation evaluation
- `exp3_librarian.py` — 0-token Shelf-Fill OOD/loop detector, 5-fold CV 6-way Librarian auto-router, and router-masking ablation
- `exp4_math500_vs_native.py` — Stratified `MATH-500` + `MATH_24` evaluation vs native `Qwen3-4B-4bit`
- `record_video_traces.py` & `render_bookshelf_cinema.py` — Per-token `40 × 8` router trace logger and 2K 60fps + 48 kHz stereo sonified renderer
- `results/*.json` — Full verified experiment outputs
