"""Is v just the <tool_call> output direction?

Geometry check on Qwen3-4B, CPU only. For each layer's steering vector v_l:
  * cos(v_l, W_U[t*]) and t*'s rank among all 151,936 vocabulary rows by cosine;
  * logit lens: logits = W_U (g * v_l / rms(v_l)) with the final RMSNorm gain g,
    reporting t*'s rank and the top tokens the direction promotes.
If v were mainly "promote the shared call opener", t* would rank near the top
at the operating layer (L22). Output: results/e11_unembed.json
"""
import json
import pathlib
import sys

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoTokenizer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))  # repo root: common
from common import MODEL_ID, TOOL_OPEN

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root
SNAP = pathlib.Path(snapshot_download(MODEL_ID, allow_patterns=["*.json", "*.safetensors"]))
OP_LAYER = 22


def load(name):
    idx = json.loads((SNAP / "model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(SNAP / idx[name], "pt") as f:
        return f.get_tensor(name).float()


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tid = tok.convert_tokens_to_ids(TOOL_OPEN)
    W = load("model.embed_tokens.weight")  # tied: unembedding == embedding
    g = load("model.norm.weight")
    Wn = W / W.norm(dim=1, keepdim=True)
    v_all = torch.load(HERE / "vectors_q10/vectors.pt", map_location="cpu",
                       weights_only=False)["v"].float()  # [n_layers+1, d]

    rows = []
    for layer in range(v_all.shape[0] - 1):
        v = v_all[layer + 1]  # output of decoder layer `layer`
        cos = Wn @ (v / v.norm())
        lens = W @ (g * v / v.pow(2).mean().sqrt())
        rows.append({
            "layer": layer,
            "cos_tstar": cos[tid].item(),
            "cos_rank_tstar": int((cos > cos[tid]).sum()) + 1,
            "cos_abs_p99": cos.abs().quantile(0.99).item(),
            "lens_rank_tstar": int((lens > lens[tid]).sum()) + 1,
            "lens_top": [tok.decode([i]) for i in lens.topk(15).indices.tolist()],
        })
    op = rows[OP_LAYER]
    print(f"vocab {W.shape[0]}  t*={TOOL_OPEN!r} id={tid}")
    print(f"{'layer':>5} {'cos(v,Wt*)':>11} {'cos rank':>9} {'|cos| p99':>10} {'lens rank':>10}")
    for r in rows:
        mark = "  <- operating layer" if r["layer"] == OP_LAYER else ""
        print(f"{r['layer']:>5} {r['cos_tstar']:>11.4f} {r['cos_rank_tstar']:>9} "
              f"{r['cos_abs_p99']:>10.4f} {r['lens_rank_tstar']:>10}{mark}")
    print(f"\nL{OP_LAYER} logit-lens top tokens: {op['lens_top']}")
    out = HERE / "results/e11_unembed.json"
    out.write_text(json.dumps({"tstar_id": tid, "op_layer": OP_LAYER, "layers": rows},
                              indent=1, ensure_ascii=False))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
