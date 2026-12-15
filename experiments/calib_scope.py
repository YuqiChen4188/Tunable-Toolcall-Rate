"""Calibrate alpha for decision-only steering scopes (forward passes only).

Mean P(first generated token = <tool_call>) over the E1 seed-0 full-PopQA prompts
(search env, neutral prompt), at temperature 0.7, for each Steerer scope. The
"all" and "prefill" scopes must agree exactly (the first token comes from the
prefill pass); "last" steers one position and needs larger alphas.
"""
import json
import pathlib
import random
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))  # repo root: common
from common import NEUTRAL_SYSTEM, Steerer, load_model, render_prompt, tool_open_id

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root


@torch.no_grad()
def main():
    pool = json.loads((HERE / "data/popqa_full.json").read_text())
    items = random.Random(0).sample(pool, 200)
    tok, model = load_model("cuda:0")
    prompts = [render_prompt(tok, it["question"], ["search"], system=NEUTRAL_SYSTEM) for it in items]
    tid = tool_open_id(tok)
    v = torch.load(HERE / "vectors_q10/vectors.pt", map_location="cpu", weights_only=False)["v"][23]
    grid = {"all": [0, 1, 1.5, 2, 2.5], "prefill": [0, 1, 1.5, 2, 2.5],
            "last": [0, 2, 4, 6, 8, 10, 12, 16, 20]}
    out = {}
    for scope, alphas in grid.items():
        with Steerer(model, 22, v, scope=scope) as st:
            for a in alphas:
                st.alpha = a
                ps = []
                for b0 in range(0, len(prompts), 32):
                    enc = tok(prompts[b0:b0 + 32], return_tensors="pt", padding=True).to(model.device)
                    logits = model(**enc).logits[:, -1].float() / 0.7
                    ps += logits.softmax(-1)[:, tid].tolist()
                out[f"{scope}:{a}"] = sum(ps) / len(ps)
                print(f"scope={scope:7s} alpha={a:5.1f}  mean P(t* first) = {out[f'{scope}:{a}']:.3f}",
                      flush=True)
    (HERE / "results/calib_scope.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
