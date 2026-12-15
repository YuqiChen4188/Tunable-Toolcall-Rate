"""Does the knowledge-dependent call signal travel along v?

Additive steering (h + alpha v) shifts every query along v but keeps each query's
own projection onto v-hat; clamping (projection set to the same target c for every
query) removes that per-query variation. If the tail-vs-head difference in call
rates (rare vs popular PopQA entities) is carried by the projection onto v-hat,
clamping should shrink the gap relative to additive steering at a matched overall
call rate; directional ablation (c = 0) is reported too. 200 rare-tail + 200 head
questions (larger than the 100 + 100 of the paper's supplementary figure), single
search-tool prompt, real sampled generation (no search executed; a response counts
as a call if it contains the model's call marker). Models: Qwen3-4B, Gemma-4-E4B.
Writes results/e3_projection_selectivity_<model>.json.
"""
import argparse
import json
import pathlib
import random
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))  # repo root: mm
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from mm import MMModel, MMSteerer
from run_fig9 import ClampHook, gen_texts

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root


@torch.no_grad()
def projections(mm, prompts, layer, vhat, batch=8):
    out = []
    for b0 in range(0, len(prompts), batch):
        enc = mm.tok(prompts[b0:b0 + batch], return_tensors="pt", padding=True).to(mm.model.device)
        h = mm.model(**enc, output_hidden_states=True).hidden_states[layer + 1][:, -1, :].float()
        out += (h @ vhat.to(h.device).float()).tolist()
    return torch.tensor(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--alphas", default="0.5,1,1.5,2,2.5")
    ap.add_argument("--clamps", default="1,2,3,5,8,12")
    args = ap.parse_args()

    mm = MMModel(args.model)
    layer = json.loads((HERE / f"results/mm_{args.model}.json").read_text())["layer"]
    v = torch.load(HERE / f"results/mm_{args.model}_vectors.pt", map_location="cpu", weights_only=False)["v"][layer + 1].float()
    vhat = v / v.norm()

    rng = random.Random(11)
    tail = [it["question"] for it in rng.sample(json.loads((HERE / "data/tail_pool.json").read_text()), args.n)]
    full = json.loads((HERE / "data/popqa_full.json").read_text())
    head = [r["question"] for r in rng.sample([r for r in full if r["decile"] == 9], args.n)]
    prompts = {"tail": [mm.render(q, ["search"]) for q in tail], "head": [mm.render(q, ["search"]) for q in head]}

    proj = projections(mm, prompts["tail"] + prompts["head"], layer, vhat, args.batch)
    mu, sigma = proj.mean().item(), proj.std().item()
    print(f"[{args.model}] layer {layer}: baseline projection mu={mu:.2f} sigma={sigma:.2f}", flush=True)

    def rates():
        return {g: sum(mm.is_call(t) for t in gen_texts(mm, ps, batch=args.batch)) / len(ps) for g, ps in prompts.items()}

    res = {"layer": layer, "mu": mu, "sigma": sigma, "n_per_group": args.n, "additive": {}, "clamp": {}}
    res["baseline"] = rates()
    print(f"[{args.model}] baseline tail={res['baseline']['tail']:.3f} head={res['baseline']['head']:.3f}", flush=True)
    with MMSteerer(mm, layer, v) as st:
        for a in [float(x) for x in args.alphas.split(",")]:
            st.alpha = a
            r = rates()
            res["additive"][str(a)] = r
            print(f"[{args.model}] additive a={a:+.1f} tail={r['tail']:.3f} head={r['head']:.3f} gap={r['tail'] - r['head']:+.3f}", flush=True)
    with ClampHook(mm, layer, vhat) as ch:
        for t in [float(x) for x in args.clamps.split(",")] + ["ablation"]:
            ch.c = 0.0 if t == "ablation" else mu + t * sigma
            r = rates()
            res["clamp"][str(t)] = r
            print(f"[{args.model}] clamp {t} tail={r['tail']:.3f} head={r['head']:.3f} gap={r['tail'] - r['head']:+.3f}", flush=True)
    out = HERE / f"results/e3_projection_selectivity_{args.model}.json"
    out.write_text(json.dumps(res, indent=1))
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
