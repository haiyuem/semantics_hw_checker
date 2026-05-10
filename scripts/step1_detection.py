"""
Step 1: code-vs-prose detection at layer 27.

Two prompts (one code, one prose). For each, extract the residual stream at
the last token of layer 27, run the full SAE encoder (TopK=50), and compare
which features fired in code only vs prose only vs both. Writes the active
features to a CSV.

This is the SW analogue of the L3 hardware checker: in the real HW, only K
chosen rows of W_enc would live in writable SRAM and be MAC'd against h. Here
we run the full encoder so we can see what's there before selecting K.

Maps to project_plan_summary.md sec 2-3 (SAE encoder, probe selection) and
project_notes.md (eval split is content-agnostic; goal is mechanism faithfulness).

Run after smoke_test.py passes:
    python step1_detection.py
"""

import csv
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "Qwen/Qwen3-1.7B"
SAE_DIR = "/scratch/gpfs/WENTZLAF/hm2595/semantics/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50"
LAYER = 27
TOPK = 50
DEVICE = "cuda"
OUT_CSV = "/scratch/gpfs/WENTZLAF/hm2595/semantics/scripts/step1_features.csv"

PROMPTS = [
    (
        "code",
        "def fibonacci(n):\n"
        "    if n <= 1:\n"
        "        return n\n"
        "    return fibonacci(n - 1) + fibonacci(n - 2)",
    ),
    (
        "prose",
        "The cat sat on the mat and watched the rain falling on the garden outside.",
    ),
]


def encode_topk(h, W_enc, b_enc, k=TOPK):
    pre = h @ W_enc.T + b_enc
    vals, idx = pre.topk(k, dim=-1)
    z = torch.zeros_like(pre)
    z.scatter_(-1, idx, vals)
    return z, idx, vals


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.bfloat16
    ).to(DEVICE).eval()

    sae = torch.load(f"{SAE_DIR}/layer{LAYER}.sae.pt", map_location=DEVICE)
    W_enc = sae["W_enc"].to(DEVICE).float()
    b_enc = sae["b_enc"].to(DEVICE).float()

    captured = {}

    def hook_fn(module, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        captured["h"] = h.detach()

    handle = model.model.layers[LAYER].register_forward_hook(hook_fn)

    results = {}  # label -> dict
    for label, text in PROMPTS:
        inputs = tokenizer(text, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            model(**inputs)
        h = captured["h"].float()  # (1, seq, 2048)
        h_last = h[:, -1:, :]      # (1, 1, 2048)
        z, idx, vals = encode_topk(h_last, W_enc, b_enc)

        ids = idx[0, 0].tolist()      # 50 ints, sorted by activation desc
        acts = vals[0, 0].tolist()    # 50 floats
        last_tok_id = inputs.input_ids[0, -1].item()
        last_tok_str = tokenizer.decode([last_tok_id])

        results[label] = {
            "ids": ids,
            "acts": acts,
            "last_tok": last_tok_str,
            "n_tokens": inputs.input_ids.shape[1],
        }

        print(f"\n[{label}]  n_tokens={inputs.input_ids.shape[1]}  "
              f"last_token={last_tok_str!r}")
        print(f"  top-10 feature ids : {ids[:10]}")
        print(f"  top-10 activations : {[f'{a:.3f}' for a in acts[:10]]}")

    handle.remove()

    code_ids = set(results["code"]["ids"])
    prose_ids = set(results["prose"]["ids"])
    code_only = code_ids - prose_ids
    prose_only = prose_ids - code_ids
    shared = code_ids & prose_ids

    print(f"\n--- feature overlap (last-token, top-{TOPK}) ---")
    print(f"code only  ({len(code_only):2d}): {sorted(code_only)}")
    print(f"prose only ({len(prose_only):2d}): {sorted(prose_only)}")
    print(f"shared     ({len(shared):2d}): {sorted(shared)}")

    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "rank", "feature_id", "activation", "last_token"])
        for label, r in results.items():
            for rank, (fid, act) in enumerate(zip(r["ids"], r["acts"])):
                w.writerow([label, rank, fid, f"{act:.6f}", r["last_tok"]])
    print(f"\nwrote {OUT_CSV}")

    if len(code_only) > 0 and len(prose_only) > 0:
        print("\nDETECTION SIGNAL: yes (some features differ between classes)")
    else:
        print("\nDETECTION SIGNAL: weak (sets overlap completely on last token)")


if __name__ == "__main__":
    main()
