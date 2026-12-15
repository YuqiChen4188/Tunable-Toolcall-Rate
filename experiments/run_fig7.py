"""Fig 7: knowledge-selectivity decomposition (Qwen3-4B, search env).

Left data: mean baseline log p(<tool_call>) per PopQA popularity decile.
Right data: induced tool-call rate (real generation) per decile at alpha=+1/+2.
"""
import json
import pathlib
import random

import torch
from datasets import load_dataset

import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))  # repo root: common/mm/serper
from common import TOOL_OPEN, Steerer, load_model, render_prompt, tool_open_id

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root
PER_DECILE = 40
GEN_KW = dict(do_sample=True, temperature=0.7, top_p=0.8, top_k=20, max_new_tokens=384)


@torch.no_grad()
def mean_logp_batch(tok, model, prompts, tstar, batch=16):
    vals = []
    for i in range(0, len(prompts), batch):
        enc = tok(prompts[i:i + batch], return_tensors="pt", padding=True).to(model.device)
        logits = model(**enc).logits[:, -1, :].float()
        vals.append(torch.log_softmax(logits, dim=-1)[:, tstar].cpu())
    return torch.cat(vals)


@torch.no_grad()
def call_flags(tok, model, prompts, batch=32, seed=0):
    torch.manual_seed(seed)
    flags = []
    for i in range(0, len(prompts), batch):
        enc = tok(prompts[i:i + batch], return_tensors="pt", padding=True).to(model.device)
        out = model.generate(**enc, **GEN_KW, pad_token_id=tok.pad_token_id)
        gens = tok.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=False)
        flags += [TOOL_OPEN in g for g in gens]
    return flags


def main():
    rng = random.Random(3)
    popqa = load_dataset("akariasai/PopQA")["test"]
    rows = [{"q": r["question"], "pop": int(r["s_pop"] or 0)} for r in popqa]
    rows.sort(key=lambda r: r["pop"])
    n = len(rows)
    deciles = [rows[i * n // 10:(i + 1) * n // 10] for i in range(10)]
    sample = {d: rng.sample(deciles[d], PER_DECILE) for d in range(10)}

    tok, model = load_model("cuda:0")
    tstar = tool_open_id(tok)
    pack = torch.load(HERE / "vectors_q10/vectors.pt", map_location="cpu",
                      weights_only=False)
    v = pack["v"][23]

    prompts = {d: [render_prompt(tok, r["q"], ["search"]) for r in sample[d]]
               for d in range(10)}

    left = {d: mean_logp_batch(tok, model, prompts[d], tstar).mean().item()
            for d in range(10)}
    print("baseline log p per decile:",
          {d: round(v_, 1) for d, v_ in left.items()}, flush=True)

    right = {}
    with Steerer(model, 22, v) as st:
        for a in (1.0, 2.0):
            st.alpha = a
            right[a] = {d: sum(call_flags(tok, model, prompts[d])) / PER_DECILE
                        for d in range(10)}
            print(f"alpha=+{a:g} call rate per decile:",
                  {d: round(r, 2) for d, r in right[a].items()}, flush=True)

    out = HERE / "results/fig7_knowledge.json"
    out.write_text(json.dumps({"baseline_logp": left, "steered": right,
                               "per_decile": PER_DECILE}, indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
