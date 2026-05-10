"""
Smoke test: Qwen3-1.7B-Base + layer 27 SAE pipeline.

Validates that (1) the base model loads, (2) the SAE checkpoint loads with
expected shapes, (3) the forward hook on layer 27 captures the residual
stream, (4) the TopK encoder produces exactly 50 active features per token,
(5) the encode -> decode round-trip is numerically sane.

Maps to project_plan_summary.md sec 2 (SAE encoder usage) and project_notes.md
(layer choice is documented; HW design accepts a middle-to-late layer).

Run:
    python smoke_test.py

If transformers needs to download Qwen3-1.7B and HOME quota is tight, set
HF_HOME to a scratch path before running, e.g.:
    export HF_HOME=/scratch/gpfs/WENTZLAF/hm2595/hf_cache
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "Qwen/Qwen3-1.7B"
SAE_DIR = "/scratch/gpfs/WENTZLAF/hm2595/semantics/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50"
LAYER = 27
TOPK = 50
DEVICE = "cuda"


def encode_topk(h, W_enc, b_enc, k=TOPK):
    """h: (..., d_model) -> z: (..., d_sae) sparse, exactly k nonzero entries."""
    pre = h @ W_enc.T + b_enc
    vals, idx = pre.topk(k, dim=-1)
    z = torch.zeros_like(pre)
    z.scatter_(-1, idx, vals)
    return z, idx, vals


def main():
    print(f"Loading {MODEL_NAME} (bf16) ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.bfloat16
    ).to(DEVICE).eval()
    print(f"  num layers: {len(model.model.layers)}")

    print(f"Loading SAE for layer {LAYER} ...")
    sae = torch.load(f"{SAE_DIR}/layer{LAYER}.sae.pt", map_location=DEVICE)
    W_enc = sae["W_enc"].to(DEVICE).float()
    b_enc = sae["b_enc"].to(DEVICE).float()
    W_dec = sae["W_dec"].to(DEVICE).float()
    b_dec = sae["b_dec"].to(DEVICE).float()
    print(f"  W_enc: {tuple(W_enc.shape)}  b_enc: {tuple(b_enc.shape)}")
    print(f"  W_dec: {tuple(W_dec.shape)}  b_dec: {tuple(b_dec.shape)}")
    assert W_enc.shape == (32768, 2048), f"unexpected W_enc shape: {W_enc.shape}"

    captured = {}

    def hook_fn(module, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        captured["h"] = h.detach()

    handle = model.model.layers[LAYER].register_forward_hook(hook_fn)

    text = "The capital of France is"
    inputs = tokenizer(text, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        model(**inputs)
    handle.remove()

    h = captured["h"].float()  # (1, seq, 2048)
    print(f"\nResidual h shape: {tuple(h.shape)}  dtype-after-cast: {h.dtype}")

    z, idx, vals = encode_topk(h, W_enc, b_enc, k=TOPK)
    h_recon = z @ W_dec.T + b_dec

    h_last = h[0, -1]
    h_recon_last = h_recon[0, -1]
    rel_err = (h_last - h_recon_last).norm() / h_last.norm()
    cos_sim = torch.nn.functional.cosine_similarity(
        h_last.unsqueeze(0), h_recon_last.unsqueeze(0)
    ).item()

    z_last = z[0, -1]
    n_active = (z_last != 0).sum().item()

    last_tok_id = inputs.input_ids[0, -1].item()
    last_tok_str = tokenizer.decode([last_tok_id])

    print(f"\n--- last-token diagnostics ---")
    print(f"last token       : {last_tok_str!r}  (id={last_tok_id})")
    print(f"||h||            : {h_last.norm().item():.4f}")
    print(f"||h - h_recon||  : {(h_last - h_recon_last).norm().item():.4f}")
    print(f"relative L2 error: {rel_err.item():.4f}")
    print(f"cosine(h, h_rec) : {cos_sim:.4f}")
    print(f"active features  : {n_active}  (expected {TOPK})")
    print(f"top-5 feature ids: {idx[0, -1, :5].tolist()}")
    print(f"top-5 activations: {[f'{v:.3f}' for v in vals[0, -1, :5].tolist()]}")

    ok_active = n_active == TOPK
    ok_finite = torch.isfinite(rel_err).item()
    ok_bounded = rel_err.item() < 1.0
    ok_cos = cos_sim > 0.5
    passed = ok_active and ok_finite and ok_bounded and ok_cos

    print(f"\nactive==50      : {ok_active}")
    print(f"err finite      : {ok_finite}")
    print(f"err < 1.0       : {ok_bounded}")
    print(f"cos > 0.5       : {ok_cos}")
    print(f"\nSMOKE TEST {'PASSED' if passed else 'FAILED'}")


if __name__ == "__main__":
    main()
