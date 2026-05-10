"""
Step 3: validate the K=16 candidate probes on held-out prompts.

Selected probes (from step2 analysis):
  CODE  (8): 1862, 28508, 19631, 27955, 10279, 14360, 3700, 1797
  PROSE (8): 11479, 11335, 32118, 13314, 5169, 8900, 210, 3095

For each held-out prompt (new code + new prose, disjoint from step2's set), run
forward + SAE encoder and check on EVERY token whether each of the 16 probes
is in the token's top-50. Compare held-out fire rates to step2 fire rates.

A probe is "validated" if both:
  (a) its true-positive class fire rate did not DROP by more than 0.15
      (held-out TP rising above step2's rate is fine, not a failure)
  (b) its false-positive class fire rate stays low (< 0.05)

This is the SW analogue of the L3 HW checker behaving correctly on unseen
inputs. The selection criterion (top-50 membership) is held constant; setting
absolute MAC-output thresholds is a separate downstream experiment.

Maps to project_plan_summary.md sec 3 + thesis "next steps" item 1.

Run after step2:
    python step3_validate_probes.py
"""

import csv
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "Qwen/Qwen3-1.7B"
SAE_DIR = "/scratch/gpfs/WENTZLAF/hm2595/semantics/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50"
LAYER = 27
TOPK = 50
DEVICE = "cuda"
OUT_CSV = "/scratch/gpfs/WENTZLAF/hm2595/semantics/scripts/step3_validation.csv"

CODE_PROBES = [1862, 28508, 19631, 27955, 10279, 14360, 3700, 1797]
PROSE_PROBES = [11479, 11335, 32118, 13314, 5169, 8900, 210, 3095]
PROBES = CODE_PROBES + PROSE_PROBES

# Reference fire rates from step2 (training set). The validation question is
# whether the held-out rates match these.
STEP2_RATES = {
    1862:  (0.662500, 0.000000),
    28508: (0.347917, 0.000000),
    19631: (0.270833, 0.000000),
    27955: (0.268750, 0.000000),
    10279: (0.229167, 0.000000),
    14360: (0.225000, 0.000000),
    3700:  (0.216667, 0.000000),
    1797:  (0.212500, 0.000000),
    11479: (0.000000, 0.718254),
    11335: (0.000000, 0.496032),
    32118: (0.000000, 0.309524),
    13314: (0.000000, 0.285714),
    5169:  (0.000000, 0.269841),
    8900:  (0.000000, 0.222222),
    210:   (0.000000, 0.206349),
    3095:  (0.000000, 0.198413),
}

TP_TOLERANCE = 0.15  # held-out TP may drop at most this much below step2 (rises are OK)
FP_THRESHOLD = 0.05  # cross-class fire rate must stay below this

# Held-out prompts — DISJOINT from step2_probe_selection.py's set.
HELD_OUT_CODE = [
    "@property\ndef name(self):\n    return self._name",
    "from collections import Counter\nc = Counter('hello world')\nprint(c.most_common(3))",
    "async def fetch(url):\n    async with session.get(url) as resp:\n        return await resp.text()",
    "def factorial(n):\n    return 1 if n <= 1 else n * factorial(n - 1)",
    "try:\n    value = int(s)\nexcept ValueError:\n    value = 0",
    "@dataclass\nclass Point:\n    x: float\n    y: float\n    def distance(self, other):\n        return ((self.x - other.x) ** 2 + (self.y - other.y) ** 2) ** 0.5",
    "import re\npattern = re.compile(r'\\d+')\nmatches = pattern.findall(text)",
    "def yield_squares(n):\n    for i in range(n):\n        yield i * i",
    "max_fn = lambda x, y: x if x > y else y\nprint(max_fn(3, 7))",
    "matrix = [[0] * cols for _ in range(rows)]\nmatrix[1][2] = 99\nprint(matrix)",
    "df = pd.DataFrame({'a': [1, 2, 3], 'b': [4, 5, 6]})\nprint(df.head())",
    "users_by_id = {u.id: u for u in user_list if u.active}",
]

HELD_OUT_PROSE = [
    "The orchestra began the symphony with a soft note from the violins.",
    "Snow fell silently through the night, covering the village in a white blanket.",
    "The detective examined the room carefully, looking for any small clue or trace.",
    "Children pressed their faces to the bakery window, watching the cakes inside.",
    "Old letters lay forgotten in the wooden chest beneath the bed for many years.",
    "The teacher smiled and asked the class to open their books to chapter five.",
    "A small fishing boat moved slowly across the calm bay at dawn each morning.",
    "She paused at the door and looked back one last time before quietly leaving.",
    "The ancient temple stood at the top of the green hill, surrounded by tall trees.",
    "Birds called to each other from the high branches as the sun warmed the forest.",
    "He poured the tea carefully and offered her the first cup with a small bow.",
    "The carnival lights reflected in the dark water of the canal each summer night.",
]


def encode_topk_indices(h, W_enc, b_enc, k=TOPK):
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

    probe_tensor = torch.tensor(PROBES, device=DEVICE)  # (16,)
    fire_count = {p: {"code": 0, "prose": 0} for p in PROBES}
    total_tokens = {"code": 0, "prose": 0}

    for label, prompts in [("code", HELD_OUT_CODE), ("prose", HELD_OUT_PROSE)]:
        print(f"\nrunning {len(prompts)} held-out {label} prompts ...")
        for i, text in enumerate(prompts):
            inputs = tokenizer(text, return_tensors="pt").to(DEVICE)
            n_tok = inputs.input_ids.shape[1]
            with torch.no_grad():
                model(**inputs)
            h = captured["h"].float()
            idx = encode_topk_indices(h, W_enc, b_enc)         # (1, T, 50)
            ids_per_token = idx[0]                              # (T, 50)

            # vectorized membership: (T, 16, 50) -> (T, 16) bool
            matches = (
                ids_per_token.unsqueeze(1) == probe_tensor.view(1, -1, 1)
            ).any(dim=-1)
            counts = matches.sum(dim=0).tolist()                # 16 ints
            for p, c in zip(PROBES, counts):
                fire_count[p][label] += c
            total_tokens[label] += n_tok
            print(f"  [{label} {i+1:2d}/{len(prompts)}] n_tokens={n_tok}")

    handle.remove()

    print(f"\nheld-out total tokens: code={total_tokens['code']}, prose={total_tokens['prose']}")

    # per-probe table
    print(f"\n--- per-probe held-out vs step2 ---")
    print(f"{'feat_id':>7} {'cls':>5} | {'ho_code':>8} {'ho_prose':>9} | "
          f"{'s2_code':>8} {'s2_prose':>9} | {'verdict':>10}")
    print("-" * 75)

    n_ok = 0
    n_fp_fail = 0
    n_tp_fail = 0
    rows = []
    for p in PROBES:
        is_code = p in CODE_PROBES
        cls_name = "CODE" if is_code else "PROSE"
        ho_rc = fire_count[p]["code"]  / max(total_tokens["code"], 1)
        ho_rp = fire_count[p]["prose"] / max(total_tokens["prose"], 1)
        s2_rc, s2_rp = STEP2_RATES[p]

        if is_code:
            tp_rate, s2_tp = ho_rc, s2_rc
            fp_rate = ho_rp
        else:
            tp_rate, s2_tp = ho_rp, s2_rp
            fp_rate = ho_rc

        tp_drop = s2_tp - tp_rate           # positive iff held-out fell below step2
        tp_ok = tp_drop < TP_TOLERANCE      # rises (negative tp_drop) always pass
        fp_ok = fp_rate < FP_THRESHOLD

        if tp_ok and fp_ok:
            verdict = "OK"
            n_ok += 1
        elif not fp_ok and not tp_ok:
            verdict = "BOTH_FAIL"
            n_fp_fail += 1
            n_tp_fail += 1
        elif not fp_ok:
            verdict = "FP_HIGH"
            n_fp_fail += 1
        else:
            verdict = "TP_LOW"
            n_tp_fail += 1

        print(f"{p:>7d} {cls_name:>5} | {ho_rc:>8.4f} {ho_rp:>9.4f} | "
              f"{s2_rc:>8.4f} {s2_rp:>9.4f} | {verdict:>10}")
        rows.append((p, cls_name, ho_rc, ho_rp, s2_rc, s2_rp,
                     fire_count[p]["code"], fire_count[p]["prose"], verdict))

    print("-" * 75)
    print(f"\nsummary:  validated={n_ok}/16   FP_too_high={n_fp_fail}/16   TP_dropped={n_tp_fail}/16")
    print(f"  TP drop tolerance: step2 - held_out < {TP_TOLERANCE}  (rises are not penalized)")
    print(f"  FP threshold:      cross-class rate < {FP_THRESHOLD}")

    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["feat_id", "probe_class",
                    "ho_rate_code", "ho_rate_prose",
                    "s2_rate_code", "s2_rate_prose",
                    "ho_count_code", "ho_count_prose", "verdict"])
        for r in rows:
            p, cls, hc, hp, sc, sp, cc, cp, v = r
            w.writerow([p, cls, f"{hc:.6f}", f"{hp:.6f}",
                        f"{sc:.6f}", f"{sp:.6f}", cc, cp, v])
    print(f"\nwrote {OUT_CSV}")


if __name__ == "__main__":
    main()
