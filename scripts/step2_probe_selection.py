"""
Step 2: per-token probe selection from code vs prose prompts.

For each prompt, hook layer 27, run the SAE encoder over EVERY token (not just
the last), and count which features fire (a feature "fires" on a token iff it
is in that token's top-50). Aggregate per class. Output the K features with
the largest signed differential fire rate as candidate hardware probes.

This matches the HW operating regime: the L3 MAC checker runs once per decode
step, so the SW prototype's per-token aggregation is the right analogue.

Maps to project_plan_summary.md sec 3 (probe selection) and project_notes.md
quick-reminders (per-token aggregation matches HW MAC per decode step).

Run after smoke_test.py + step1_detection.py:
    python step2_probe_selection.py
"""

import csv
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "Qwen/Qwen3-1.7B"
SAE_DIR = "/scratch/gpfs/WENTZLAF/hm2595/semantics/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50"
LAYER = 27
TOPK = 50
D_SAE = 32768
DEVICE = "cuda"
OUT_CSV = "/scratch/gpfs/WENTZLAF/hm2595/semantics/scripts/step2_probe_candidates.csv"
TOP_PROBES = 32  # how many candidates to print per direction

CODE_PROMPTS = [
    "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)",
    "def is_prime(n):\n    if n < 2:\n        return False\n    for i in range(2, int(n**0.5) + 1):\n        if n % i == 0:\n            return False\n    return True",
    "class Stack:\n    def __init__(self):\n        self.items = []\n    def push(self, x):\n        self.items.append(x)\n    def pop(self):\n        return self.items.pop()",
    "for i in range(10):\n    if i % 2 == 0:\n        print(i, 'even')\n    else:\n        print(i, 'odd')",
    "result = [x ** 2 for x in numbers if x > 0]",
    "import numpy as np\narr = np.zeros((3, 4))\narr[0, 0] = 1.0\nprint(arr.shape, arr.dtype)",
    "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[0]\n    left = [x for x in arr[1:] if x < pivot]\n    right = [x for x in arr[1:] if x >= pivot]\n    return quicksort(left) + [pivot] + quicksort(right)",
    "while True:\n    line = f.readline()\n    if not line:\n        break\n    process(line.strip())",
    "x = 5\ny = 10\nz = x + y * 2\nprint(z)",
    "def gcd(a, b):\n    while b:\n        a, b = b, a % b\n    return a",
    "lst = sorted([3, 1, 4, 1, 5, 9, 2, 6])\nprint(lst[0], lst[-1], sum(lst))",
    "with open('file.txt', 'r') as f:\n    content = f.read()\n    lines = content.split('\\n')",
    "def merge_dicts(a, b):\n    result = dict(a)\n    result.update(b)\n    return result",
    "import json\ndata = json.loads('{\"key\": \"value\", \"n\": 42}')\nprint(data['key'])",
    "if __name__ == '__main__':\n    args = parse_args()\n    main(args)",
]

PROSE_PROMPTS = [
    "The cat sat on the mat and watched the rain falling on the garden outside.",
    "She opened the book and began to read the first chapter slowly, enjoying every word.",
    "The mountain rose sharply against the blue sky, its peak covered with fresh snow.",
    "He walked along the beach as the sun began to set behind the heavy clouds.",
    "The old library smelled of dust and aged paper, with shelves stretching to the ceiling.",
    "Children laughed and played in the park while their parents watched from the wooden benches.",
    "The river flowed gently through the valley, reflecting the bright autumn leaves above it.",
    "Music drifted out of the open window, filling the warm evening with a soft melody.",
    "She remembered the summer they had spent by the lake when she was a young girl.",
    "The kitchen was warm and bright, and the smell of fresh bread filled the morning air.",
    "He stared at the painting for a long time, trying to understand its hidden meaning.",
    "The wind howled through the empty streets as the storm grew stronger and the lights flickered.",
    "Travelers from many distant countries gathered at the small train station each morning.",
    "The garden was full of red roses, and bees moved lazily between the open flowers.",
    "After dinner, they sat by the fire and talked quietly until the candles burned low.",
]


def encode_topk_indices(h, W_enc, b_enc, k=TOPK):
    """h: (B, T, d_model) -> (B, T, k) top-k feature indices per token (int64)."""
    pre = h @ W_enc.T + b_enc
    _, idx = pre.topk(k, dim=-1)
    return idx


def main():
    print(f"Loading {MODEL_NAME} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.bfloat16
    ).to(DEVICE).eval()

    print(f"Loading SAE for layer {LAYER} ...")
    sae = torch.load(f"{SAE_DIR}/layer{LAYER}.sae.pt", map_location=DEVICE)
    W_enc = sae["W_enc"].to(DEVICE).float()
    b_enc = sae["b_enc"].to(DEVICE).float()

    captured = {}

    def hook_fn(module, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        captured["h"] = h.detach()

    handle = model.model.layers[LAYER].register_forward_hook(hook_fn)

    fire_count = {
        "code":  torch.zeros(D_SAE, dtype=torch.long, device=DEVICE),
        "prose": torch.zeros(D_SAE, dtype=torch.long, device=DEVICE),
    }
    total_tokens = {"code": 0, "prose": 0}

    for label, prompts in [("code", CODE_PROMPTS), ("prose", PROSE_PROMPTS)]:
        print(f"\nrunning {len(prompts)} {label} prompts ...")
        for i, text in enumerate(prompts):
            inputs = tokenizer(text, return_tensors="pt").to(DEVICE)
            n_tok = inputs.input_ids.shape[1]
            with torch.no_grad():
                model(**inputs)
            h = captured["h"].float()                          # (1, T, 2048)
            idx = encode_topk_indices(h, W_enc, b_enc)         # (1, T, 50)
            flat_ids = idx.reshape(-1)                         # (T*50,)
            ones = torch.ones_like(flat_ids, dtype=torch.long)
            fire_count[label].scatter_add_(0, flat_ids, ones)
            total_tokens[label] += n_tok
            print(f"  [{label} {i+1:2d}/{len(prompts)}] n_tokens={n_tok}")

    handle.remove()

    rate_code  = fire_count["code"].float()  / total_tokens["code"]
    rate_prose = fire_count["prose"].float() / total_tokens["prose"]
    diff = rate_code - rate_prose

    print(f"\ntotal tokens: code={total_tokens['code']}, prose={total_tokens['prose']}")

    # population summary
    fired_code  = (fire_count["code"]  > 0)
    fired_prose = (fire_count["prose"] > 0)
    code_only   = (fired_code  & ~fired_prose).sum().item()
    prose_only  = (~fired_code &  fired_prose).sum().item()
    both        = (fired_code  &  fired_prose).sum().item()
    neither     = (~fired_code & ~fired_prose).sum().item()
    print(f"feature populations (out of {D_SAE}):")
    print(f"  fired on code only : {code_only}")
    print(f"  fired on prose only: {prose_only}")
    print(f"  fired on both      : {both}")
    print(f"  fired on neither   : {neither}")

    # top code-specific (positive diff)
    top_code_vals, top_code_idx = diff.topk(TOP_PROBES)
    print(f"\n--- top-{TOP_PROBES} CODE-specific candidates (positive diff) ---")
    print(f"{'feat_id':>8} {'rate_code':>10} {'rate_prose':>11} {'diff':>10}")
    for fid, val in zip(top_code_idx.tolist(), top_code_vals.tolist()):
        rc = rate_code[fid].item()
        rp = rate_prose[fid].item()
        print(f"{fid:>8d} {rc:>10.4f} {rp:>11.4f} {val:>10.4f}")

    # top prose-specific (negative diff)
    top_prose_vals, top_prose_idx = (-diff).topk(TOP_PROBES)
    print(f"\n--- top-{TOP_PROBES} PROSE-specific candidates (negative diff) ---")
    print(f"{'feat_id':>8} {'rate_code':>10} {'rate_prose':>11} {'diff':>10}")
    for fid, val in zip(top_prose_idx.tolist(), (-top_prose_vals).tolist()):
        rc = rate_code[fid].item()
        rp = rate_prose[fid].item()
        print(f"{fid:>8d} {rc:>10.4f} {rp:>11.4f} {val:>10.4f}")

    # full ranking to CSV (skip features that never fired in either class)
    order = diff.abs().argsort(descending=True).tolist()
    n_written = 0
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["feature_id", "fire_rate_code", "fire_rate_prose",
                    "diff_code_minus_prose", "fire_count_code", "fire_count_prose"])
        for fid in order:
            cc = fire_count["code"][fid].item()
            cp = fire_count["prose"][fid].item()
            if cc == 0 and cp == 0:
                continue
            rc = rate_code[fid].item()
            rp = rate_prose[fid].item()
            d  = diff[fid].item()
            w.writerow([fid, f"{rc:.6f}", f"{rp:.6f}", f"{d:.6f}", cc, cp])
            n_written += 1
    print(f"\nwrote {OUT_CSV}  ({n_written} features that fired ≥ 1 time)")


if __name__ == "__main__":
    main()
