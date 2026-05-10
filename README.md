# Semantics — Level 3 SW Prototype

Software-prototype phase for **Level 3** of the thesis *"Architectural Hardware Safeguards for AI Capability Control."* Level 3 specifies a small hardened MAC checker IP block on the GPU that reads the LLM's residual-stream hidden state `h` and computes dot products against a writable set of K SAE-derived probe vectors; if any probe fires above its threshold, hardware gates token output.

This repo contains the SW prototype that validates the detection signal in PyTorch before any RTL work, using **Qwen3-1.7B-Base** + the open-source **Qwen SAE bundle** (`SAE-Res-Qwen3-1.7B-Base-W32K-L0_50`, one TopK SAE per layer for layers 0–27, `d_sae = 32768`, `K_topk = 50`).

The thesis claim being tested here is **mechanism faithfulness** (that the K-probe MAC + threshold pipeline produces deterministic, low-FP class signals), not feature-quality at a frontier-model level. See `project_notes.md` for the framing argument.

---

## Repository layout

```
semantics/
├── README.md                       # this file
├── CLAUDE.md                       # AI-assistant project context (optional to read)
├── project_plan_summary.md         # original L3 hardware design brainstorm
├── project_notes.md                # model-choice framing + dtype/||h|| reminders
├── worklog.md                      # chronological session log
├── run.sh                          # one-line conda-env activation
├── scripts/
│   ├── smoke_test.py               # pipeline-correctness check
│   ├── step1_detection.py          # last-token code-vs-prose probe (small N=2)
│   ├── step1_features.csv          # output of step1
│   ├── step2_probe_selection.py    # per-token probe selection, 15 prompts/class
│   ├── step2_probe_candidates.csv  # full ranked candidate features (5814 fired)
│   ├── step3_validate_probes.py    # held-out validation of selected K=16 probes
│   └── step3_validation.csv        # per-probe held-out vs training rates + verdict
├── Qwen/                           # downloaded model weights (gitignore)
└── SAE-Res-Qwen3-1.7B-Base-W32K-L0_50/   # downloaded SAE weights (gitignore)
```

The `Qwen/` and `SAE-Res-...` directories contain large binary checkpoints and should not be committed to GitHub. Collaborators re-download them per the setup steps below.

---

## Setup

### 1. Python environment

Conda env name used here: `semantics_hw`. Minimum dependencies:

```
torch >= 2.0
transformers >= 4.40
safetensors
huggingface_hub
```

A single A100 (40 GB) is sufficient. Model is loaded in `bfloat16` (~3.4 GB); SAE is loaded in FP32 (~512 MB on GPU per layer file).

### 2. Download model + SAE checkpoints

```
huggingface-cli download Qwen/Qwen3-1.7B               --local-dir ./Qwen/Qwen3-1.7B
huggingface-cli download Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50 \
                                                       --local-dir ./SAE-Res-Qwen3-1.7B-Base-W32K-L0_50
```

The SAE repo ships 28 files (`layer0.sae.pt` … `layer27.sae.pt`), ~512 MB each. Only `layer27.sae.pt` is required for the current scripts; downloading the rest is optional but enables a layer sweep (planned next step).

### 3. Update paths in scripts

Each script has two top-level constants:

```python
MODEL_NAME = "Qwen/Qwen3-1.7B"        # HuggingFace id; transformers will use the local cache if downloaded
SAE_DIR    = "/scratch/gpfs/WENTZLAF/hm2595/semantics/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50"
```

Replace `SAE_DIR` with your local path. To control the HuggingFace cache location (model weights), set `HF_HOME` in your shell before running.

---

## Scripts

The four scripts run sequentially and map directly onto the steps in `project_plan_summary.md`:

| Script | Purpose | Output |
|---|---|---|
| `smoke_test.py` | Validate that model loads, hook fires on `model.model.layers[27]`, SAE encoder produces exactly 50 active features per token, and encode → decode reconstruction is numerically sane. | stdout only |
| `step1_detection.py` | Run two prompts (one code, one prose), extract `h` at the last token only, run the SAE encoder, compare the top-50 feature sets across the two prompts. | `step1_features.csv` |
| `step2_probe_selection.py` | Per-token aggregation over 15 code prompts and 15 prose prompts. For every feature, compute fire rate per class (= fraction of tokens where it appears in top-50). Rank by signed difference. Emit ranked CSV. | `step2_probe_candidates.csv` |
| `step3_validate_probes.py` | Hardcode K=16 probes selected from step 2 (8 code, 8 prose, all with `rate_other_class = 0` in step 2). Run on 12 held-out code prompts + 12 held-out prose prompts (disjoint from step 2's set). Verdict per probe is `OK / FP_HIGH / TP_LOW / BOTH_FAIL`. | `step3_validation.csv` |

The hook point and TopK rule both follow the official Qwen-Scope SAE example loader (forward hook on `model.model.layers[LAYER]`, `pre_acts.topk(50)` with no ReLU and no normalization).

---

## Headline results (current K=16 probe set, layer 27)

**Selected probes (step 2):**

```
CODE  (8): 1862, 28508, 19631, 27955, 10279, 14360, 3700, 1797
PROSE (8): 11479, 11335, 32118, 13314, 5169,  8900,  210,  3095
```

All 16 selected with `rate_other_class = 0` on the step-2 training set (480 code tokens, 252 prose tokens).

**Held-out validation (step 3):**

| metric | value |
|---|---|
| held-out tokens (code / prose) | 281 / 184 |
| probes with cross-class fire on held-out (FP > 0%) | **0 / 16** |
| probes with TP rate within tolerance of step-2 rate (drop < 0.15) | 12 / 16 |
| probes whose TP rate dropped by ≥ 0.15 | 4 / 16 (28508, 11335, 13314, 5169) |

The headline number is **0/16 cross-class false positives across 465 held-out tokens** — every code probe fires on zero held-out prose tokens and every prose probe fires on zero held-out code tokens. The four TP drops are attributed to the small training set capturing prose-style sub-features rather than universal class features; no probe shows degraded specificity, only reduced sensitivity.

**Hardware-relevant observations from the run:**

- `||h||` at layer 27 ≈ 3035 (residual stream accumulates across layers; final RMSNorm before `lm_head` normalizes it back).
- Top SAE feature activations reach ~1000+, so FP16 is safe (max 65504); FP8 E4M3 (max 448) overflows and would require per-probe scale factors.
- Probe SRAM footprint at K=16, `d_model = 2048`, FP16: **64 KB**.

These numbers are intended to feed directly into the thesis area / power table for the L3 checker IP block.

---

## How to reproduce

```bash
source run.sh                    # activate conda env
cd scripts
python smoke_test.py             # ~30s, must pass before continuing
python step1_detection.py        # ~30s
python step2_probe_selection.py  # ~1 min for 30 prompts
python step3_validate_probes.py  # ~1 min for 24 held-out prompts
```

All scripts are deterministic on a given GPU + driver combination (no sampling, no dropout, `torch.no_grad`).

---

## Status and planned next steps

Current state: K=16 probes validated on held-out data with FP = 0/16. Pipeline works end-to-end.

Planned next experiments (in priority order):

1. **HW reference model** — package the K=16 dot-product + threshold logic into a single function that simulates the RTL behavior cycle-by-cycle. Run on a streaming token sequence and emit a flag timeline.
2. **Layer sweep** — run `step2 + step3` at layers 14, 20, 24, 27. Plot detection AUC vs layer index. Empirically justifies the HW interception layer choice.
3. **Scale up training set** — replace the 15-prompt hand-written set with HumanEval (code) + Wikipedia/C4 (prose) at N=50+ per class; reselect K=16; re-validate.

See `worklog.md` for chronological session notes and `project_notes.md` for thesis framing decisions already made.
