"""Fig 2: full layer x alpha steering map of the forward-pass proxy.

For every decoder layer and alpha, mean Delta log p(<tool_call>) over held-out
menu prompts (PopQA tail rendered in the full three-tool menu). Parallelize by
layer range: run one process per GPU with --layers start:end (inclusive).
"""
import argparse
import json
import pathlib

import torch

import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))  # repo root: common/mm/serper
from common import MENU, Steerer, load_model, render_prompt, tool_open_id

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root
ALPHAS = [-4, -2, -1, -0.5, 0.5, 1, 2, 4]


@torch.no_grad()
def mean_logp(tok, model, prompts, tstar, batch=16):
    vals = []
    for i in range(0, len(prompts), batch):
        enc = tok(prompts[i : i + batch], return_tensors="pt", padding=True).to(model.device)
        logits = model(**enc).logits[:, -1, :].float()
        vals.append(torch.log_softmax(logits, dim=-1)[:, tstar].cpu())
    return torch.cat(vals).mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", required=True, help="start:end inclusive, e.g. 0:5")
    ap.add_argument("--vectors", default=str(HERE / "vectors_q10/vectors.pt"))
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    lo, hi = (int(x) for x in args.layers.split(":"))
    tok, model = load_model(args.device)
    tstar = tool_open_id(tok)
    pack = torch.load(args.vectors, map_location="cpu", weights_only=False)

    items = json.loads((HERE / "data/eval_search.json").read_text())[: args.n]
    prompts = [render_prompt(tok, it["question"], MENU) for it in items]
    base = mean_logp(tok, model, prompts, tstar)
    print(f"layers {lo}..{hi}  baseline={base:.3f}", flush=True)

    table = {}
    for L in range(lo, hi + 1):
        v = pack["v"][L + 1]
        row = {}
        with Steerer(model, L, v) as st:
            for a in ALPHAS:
                st.alpha = float(a)
                row[a] = mean_logp(tok, model, prompts, tstar) - base
        table[L] = row
        print(f"L{L}: " + "  ".join(f"{a:+g}:{row[a]:+.1f}" for a in ALPHAS), flush=True)

    outdir = HERE / "results"
    outdir.mkdir(exist_ok=True)
    out = outdir / f"fig2_layers_{lo}_{hi}.json"
    out.write_text(json.dumps({"baseline": base, "alphas": ALPHAS, "table": table}, indent=1))
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
