"""Fig 3: tool-generality of the menu direction on one held-out tool.

In the tool's single-tool environment:
 1. score extract_match + nonmatch queries with s(q) = log p(<tool_call>) and
    collect last-prompt-token residuals at the operating layer;
 2. extract the tool's OWN difference-of-means vector (top/bottom quantile);
 3. rescale v_own to the norm of v_menu (norm-matched comparison);
 4. on held-out eval_match queries, measure mean Delta log p(t*) at alpha=-2
    (suppression) and alpha=+2 (boost) for both vectors.
"""
import argparse
import json
import pathlib

import torch
import torch.nn.functional as F

import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))  # repo root: common/mm/serper
from common import Steerer, load_model, render_prompt, tool_open_id

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root


@torch.no_grad()
def forward(tok, model, prompts, tstar, layer_idx, batch=16):
    ss, hs = [], []
    for i in range(0, len(prompts), batch):
        enc = tok(prompts[i : i + batch], return_tensors="pt", padding=True).to(model.device)
        out = model(**enc, output_hidden_states=True)
        logp = torch.log_softmax(out.logits[:, -1, :].float(), dim=-1)
        ss.append(logp[:, tstar].cpu())
        hs.append(out.hidden_states[layer_idx][:, -1, :].float().cpu())
    return torch.cat(ss), torch.cat(hs)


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
    ap.add_argument("--tool", required=True)
    ap.add_argument("--vectors", default=str(HERE / "vectors_q10/vectors.pt"))
    ap.add_argument("--layer", type=int, default=22)
    ap.add_argument("--quantile", type=float, default=0.25)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    d = json.loads((HERE / f"data/heldout_{args.tool}.json").read_text())
    tok, model = load_model(args.device)
    tstar = tool_open_id(tok)
    layer_idx = args.layer + 1  # hidden_states index for the layer's output

    # 1-2: own-vector extraction in the single-tool env
    pool = d["extract_match"] + d["nonmatch"]
    prompts = [render_prompt(tok, q, [args.tool]) for q in pool]
    s, h = forward(tok, model, prompts, tstar, layer_idx)
    order = s.argsort()
    k = max(1, int(len(pool) * args.quantile))
    v_own = h[order[-k:]].mean(0) - h[order[:k]].mean(0)

    pack = torch.load(args.vectors, map_location="cpu", weights_only=False)
    v_menu = pack["v"][layer_idx]

    # 3: norm-match own to menu
    v_own_m = v_own * (v_menu.norm() / v_own.norm())
    cos = F.cosine_similarity(v_menu, v_own, dim=0).item()

    # 4: eval on held-out matching queries
    eval_prompts = [render_prompt(tok, q, [args.tool]) for q in d["eval_match"]]
    base = mean_logp(tok, model, eval_prompts, tstar)
    res = {"baseline": base, "cos_menu_own": cos,
           "norm_menu": v_menu.norm().item(), "norm_own": v_own.norm().item()}
    for name, v in [("menu", v_menu), ("own", v_own_m)]:
        with Steerer(model, args.layer, v) as st:
            for a in (-2.0, 2.0):
                st.alpha = a
                res[f"{name}_delta_{a:+.0f}"] = mean_logp(
                    tok, model, eval_prompts, tstar) - base
    (HERE / "results").mkdir(exist_ok=True)
    out = HERE / f"results/fig3_{args.tool}.json"
    out.write_text(json.dumps(res, indent=1))
    print(args.tool, json.dumps({k: round(v, 2) for k, v in res.items()}))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
