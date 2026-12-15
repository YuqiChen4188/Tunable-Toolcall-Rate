"""Is the direction stable across extraction choices?

Re-extracts the Qwen3-4B difference-of-means direction at layer 22 under variations
of the paper's recipe (vectors_q10: pool3000, menu [search, calculator, python],
neutral system prompt, balanced top/bottom 10% per question type) and reports the
cosine similarity to the paper's vector:
  bootstrap  5 resamples of the extraction pool (with replacement)
  half_pool  2 disjoint halves of the pool
  quantile   top/bottom 25% instead of 10%
  system     search-heavy system prompt instead of the neutral one
  tool_order menu rendered in reverse order (python, calculator, search)
Forward passes only. Writes results/e19_stability.json.
"""
import json
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))  # repo root: common
from common import MENU, SEARCH_HEAVY_SYSTEM, load_model, render_prompt, tool_open_id

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root
LAYER_IDX = 23  # hidden_states index of decoder layer 22's output
RNG = np.random.default_rng(0)


@torch.no_grad()
def scores_hiddens(tok, model, prompts, tstar, batch=16):
    ss, hs = [], []
    for b0 in range(0, len(prompts), batch):
        enc = tok(prompts[b0:b0 + batch], return_tensors="pt", padding=True).to(model.device)
        out = model(**enc, output_hidden_states=True)
        ss.append(torch.log_softmax(out.logits[:, -1].float(), -1)[:, tstar].cpu())
        hs.append(out.hidden_states[LAYER_IDX][:, -1].float().cpu())
    return torch.cat(ss).numpy(), torch.cat(hs).numpy()


def dom(s, h, types, idx, q):
    """Balanced top/bottom-q difference of means over the units in idx."""
    hi, lo = [], []
    for t in sorted(set(types)):
        sub = [i for i in idx if types[i] == t]
        k = max(1, int(len(sub) * q))
        o = sorted(sub, key=lambda i: s[i])
        lo += o[:k]
        hi += o[-k:]
    return h[hi].mean(0) - h[lo].mean(0)


def cos(a, b):
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def main():
    pool = json.loads((HERE / "data/pool3000.json").read_text())
    qs, types = [it["question"] for it in pool], [it["type"] for it in pool]
    ref = torch.load(HERE / "vectors_q10/vectors.pt", map_location="cpu", weights_only=False)["v"][LAYER_IDX].numpy()
    tok, model = load_model("cuda:0")
    tstar = tool_open_id(tok)
    n = len(qs)

    s, h = scores_hiddens(tok, model, [render_prompt(tok, q, MENU) for q in qs], tstar)
    res = {"recompute": cos(dom(s, h, types, list(range(n)), 0.10), ref)}
    res["bootstrap"] = [cos(dom(s, h, types, list(RNG.integers(0, n, n)), 0.10), ref) for _ in range(5)]
    perm = list(RNG.permutation(n))
    halves = [perm[: n // 2], perm[n // 2:]]
    hv = [dom(s, h, types, idx, 0.10) for idx in halves]
    res["half_pool"] = [cos(x, ref) for x in hv] + [cos(hv[0], hv[1])]
    res["quantile_0.25"] = cos(dom(s, h, types, list(range(n)), 0.25), ref)
    print({k: v for k, v in res.items()}, flush=True)

    s2, h2 = scores_hiddens(tok, model, [render_prompt(tok, q, MENU, system=SEARCH_HEAVY_SYSTEM) for q in qs], tstar)
    res["system_search_heavy"] = cos(dom(s2, h2, types, list(range(n)), 0.10), ref)
    s3, h3 = scores_hiddens(tok, model, [render_prompt(tok, q, list(reversed(MENU))) for q in qs], tstar)
    res["tool_order_reversed"] = cos(dom(s3, h3, types, list(range(n)), 0.10), ref)
    print(json.dumps(res, indent=1), flush=True)
    (HERE / "results/e19_stability.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
