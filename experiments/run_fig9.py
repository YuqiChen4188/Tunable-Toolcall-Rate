"""Fig 9: projection interventions - the direction is the decision coordinate.

Clamp: at the operating layer, set the projection of every position's residual
onto v-hat to a fixed target c = mu + t*sigma (mu, sigma from baseline
last-prompt-token projections); sweep t and measure real-generation call rate
in the menu env. Ablation = clamp to raw 0 (t = -mu/sigma).
Right panel (over-user only): tail vs head call rate in the search env,
baseline vs ablated, plus a crude degeneration check.

Run with env-mm python:  run_fig9.py --model qwen3-4b|gemma4
"""
import argparse
import json
import pathlib
import random

import torch

import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))  # repo root: common/mm/serper
from mm import MMModel

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root
MENU = ["search", "calculator", "python"]
OP_LAYER = {"qwen3-4b": 22, "gemma4": 35}


class ClampHook:
    """h' = h + (c - h.vhat) vhat at every position; c=None disables."""

    def __init__(self, mm, layer, vhat):
        self.module = mm.layers[layer]
        self.vhat = vhat.to(next(mm.model.parameters()).device,
                            dtype=torch.bfloat16)
        self.c = None
        self.handle = None

    def _hook(self, module, inputs, output):
        if self.c is None:
            return output
        h = output[0] if isinstance(output, tuple) else output
        proj = torch.einsum("...d,d->...", h.float(), self.vhat.float())
        h2 = h + (self.c - proj).to(h.dtype).unsqueeze(-1) * self.vhat
        if isinstance(output, tuple):
            return (h2,) + output[1:]
        return h2

    def __enter__(self):
        self.handle = self.module.register_forward_hook(self._hook)
        return self

    def __exit__(self, *exc):
        if self.handle is not None:
            self.handle.remove()


def degeneration(texts):
    bad = 0
    for t in texts:
        core = t.strip()
        if not core:
            bad += 1
            continue
        if len(core) > 60 and any(core.count(core[i:i + 20]) >= 5
                                  for i in range(0, min(len(core) - 20, 200), 20)):
            bad += 1
    return bad / max(1, len(texts))


@torch.no_grad()
def gen_texts(mm, prompts, batch=8, seed=0):
    torch.manual_seed(seed)
    out_texts = []
    kw = dict(do_sample=True, temperature=0.7, top_p=0.8, max_new_tokens=384,
              pad_token_id=mm.tok.pad_token_id)
    for i in range(0, len(prompts), batch):
        enc = mm.tok(prompts[i:i + batch], return_tensors="pt",
                     padding=True).to(mm.model.device)
        out = mm.model.generate(**enc, **kw)
        out_texts += mm.tok.batch_decode(out[:, enc.input_ids.shape[1]:],
                                         skip_special_tokens=False)
    return out_texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(OP_LAYER))
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    key = args.model
    L = OP_LAYER[key]
    mm = MMModel(key, args.device)
    pack = torch.load(HERE / f"results/mm_{key}_vectors.pt", map_location="cpu",
                      weights_only=False)
    v = pack["v"][L + 1]
    vhat = v / v.norm()

    qs = []
    for f in ("eval_search.json", "eval_calc.json", "eval_python.json"):
        items = json.loads((HERE / f"data/{f}").read_text())[: args.n // 3]
        qs += [it["question"] for it in items]
    prompts = [mm.render(q, MENU) for q in qs]

    # baseline projection stats at the last prompt token
    _, hidden = mm.propensity_and_hidden(prompts, batch=args.batch)
    proj = hidden[L + 1] @ vhat
    mu, sigma = proj.mean().item(), proj.std().item()
    print(f"[{key}] proj mu={mu:.2f} sigma={sigma:.2f}", flush=True)

    results = {"mu": mu, "sigma": sigma, "layer": L, "clamp": {},
               "t_ablation": -mu / sigma}
    with ClampHook(mm, L, vhat) as ch:
        for t in (-2.0, -1.0, 0.0, 1.0, 2.0, 3.0):
            ch.c = mu + t * sigma
            texts = gen_texts(mm, prompts, batch=args.batch)
            rate = sum(mm.is_call(x) for x in texts) / len(texts)
            results["clamp"][t] = rate
            print(f"[{key}] clamp t={t:+.1f} call_rate={rate:.3f}", flush=True)
        ch.c = 0.0  # ablation: remove the axis entirely
        texts = gen_texts(mm, prompts, batch=args.batch)
        results["ablation_call_rate"] = sum(mm.is_call(x) for x in texts) / len(texts)
        results["ablation_degeneration"] = degeneration(texts)
        print(f"[{key}] ablation call_rate={results['ablation_call_rate']:.3f} "
              f"degen={results['ablation_degeneration']:.2f}", flush=True)

    if key == "gemma4":  # right panel: tail/head gap, baseline vs ablation
        pool = json.loads((HERE / "data/tail_pool.json").read_text())
        rng = random.Random(11)
        tail_q = [it["question"] for it in rng.sample(pool, 100)]
        import datasets as _hfds
        popqa = _hfds.load_dataset("akariasai/PopQA")["test"]
        rows = sorted(({"q": r["question"], "pop": int(r["s_pop"] or 0)}
                       for r in popqa), key=lambda r: -r["pop"])
        head_q = [r["q"] for r in rng.sample(rows[: len(rows) // 10], 100)]
        gap = {}
        for cond in ("baseline", "ablation"):
            with ClampHook(mm, L, vhat) as ch:
                ch.c = 0.0 if cond == "ablation" else None
                rates = {}
                for name, qs2 in (("tail", tail_q), ("head", head_q)):
                    texts = gen_texts(mm, [mm.render(q, ["search"]) for q in qs2],
                                      batch=args.batch)
                    rates[name] = sum(mm.is_call(x) for x in texts) / len(texts)
                    if cond == "ablation" and name == "tail":
                        gap["ablation_degen"] = degeneration(texts)
            gap[cond] = rates
            print(f"[{key}] {cond}: tail={rates['tail']:.3f} "
                  f"head={rates['head']:.3f}", flush=True)
        results["tail_head"] = gap

    out = HERE / f"results/fig9_{key}.json"
    out.write_text(json.dumps(results, indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
