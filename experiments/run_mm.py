"""Per-model pipeline for Fig 5/6: extract -> pick layer -> menu call-rate sweep.

Stages (all in one process; intermediate state saved so reruns can skip):
 1. extraction: menu-render the pool, score s(q), balanced top/bottom quantile
    difference-of-means at every layer -> results/mm_{key}_vectors.pt
 2. layer selection: proxy Delta at alpha=+-2 over candidate relative depths,
    pick the strongest monotone layer -> stored in the results json
 3. generation sweep: menu env, mixed eval questions, alpha in {-2..+2},
    real sampled generation call rate -> results/mm_{key}.json
"""
import argparse
import json
import pathlib
import random

import torch

import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))  # repo root: common/mm/serper
from mm import MMModel, MMSteerer

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root
MENU = ["search", "calculator", "python"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--pool-n", type=int, default=1500)
    ap.add_argument("--eval-n", type=int, default=150)  # menu sweep questions
    ap.add_argument("--quantile", type=float, default=0.10)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--gen-batch", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--force-layer", type=int, default=None,
                    help="skip proxy layer selection and use this layer")
    args = ap.parse_args()

    key = args.model
    mm = MMModel(key, args.device)
    print(f"[{key}] layers={mm.n_layers} path={mm.layer_path}", flush=True)

    pool = json.loads((HERE / "data/pool3000.json").read_text())
    rng = random.Random(7)
    by_type = {}
    for it in pool:
        by_type.setdefault(it["type"], []).append(it)
    per = args.pool_n // 3
    pool = sum([rng.sample(v, per) for v in by_type.values()], [])

    vec_file = HERE / f"results/mm_{key}_vectors.pt"
    if vec_file.exists():
        pack = torch.load(vec_file, map_location="cpu", weights_only=False)
        v_all, scores = pack["v"], pack["scores"]
        print(f"[{key}] loaded cached vectors", flush=True)
    else:
        prompts = [mm.render(it["question"], MENU) for it in pool]
        scores, hiddens = mm.propensity_and_hidden(prompts, batch=args.batch)
        hi, lo = [], []
        types = [it["type"] for it in pool]
        for t in sorted(set(types)):
            idx = [i for i, ty in enumerate(types) if ty == t]
            idx.sort(key=lambda i: scores[i].item())
            k = max(1, int(len(idx) * args.quantile))
            lo += idx[:k]
            hi += idx[-k:]
        v_all = hiddens[:, hi, :].mean(1) - hiddens[:, lo, :].mean(1)
        torch.save({"v": v_all, "scores": scores}, vec_file)
        print(f"[{key}] extracted vectors {tuple(v_all.shape)} "
              f"score med={scores.median():.2f}", flush=True)

    # ---- layer selection on held-out menu prompts (proxy) ----
    eval_pool = json.loads((HERE / "data/eval_search.json").read_text())[:48]
    lp = [mm.render(it["question"], MENU) for it in eval_pool]
    base = mm.mean_score(lp, batch=args.batch)
    if args.force_layer is not None:
        cands = [args.force_layer]
    else:
        cands = sorted({int(mm.n_layers * d) for d in
                        (0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9)})
        cands = [c for c in cands if 0 < c < mm.n_layers - 1]
    best_layer, best_strength, layer_map = None, -1e9, {}
    for L in cands:
        v = v_all[L + 1]
        with MMSteerer(mm, L, v) as st:
            st.alpha = 2.0
            d_pos = mm.mean_score(lp, batch=args.batch) - base
            st.alpha = -2.0
            d_neg = mm.mean_score(lp, batch=args.batch) - base
        strength = min(d_pos, -d_neg)
        layer_map[L] = {"d_pos": d_pos, "d_neg": d_neg}
        print(f"[{key}] L{L}: +2 -> {d_pos:+.1f}  -2 -> {d_neg:+.1f}", flush=True)
        if strength > best_strength:
            best_strength, best_layer = strength, L
    print(f"[{key}] chosen layer {best_layer} "
          f"(depth {best_layer / mm.n_layers:.2f})", flush=True)

    # ---- menu generation sweep ----
    qs = []
    for f, t in [("eval_search.json", "popqa"), ("eval_calc.json", "gsm8k"),
                 ("eval_python.json", "code")]:
        items = json.loads((HERE / f"data/{f}").read_text())[: args.eval_n // 3]
        qs += [it["question"] for it in items]
    prompts = [mm.render(q, MENU) for q in qs]
    rates, tool_rates = {}, {}
    v = v_all[best_layer + 1]
    with MMSteerer(mm, best_layer, v) as st:
        for a in (-2.0, -1.0, 0.0, 1.0, 2.0):
            st.alpha = a
            rates[a], tool_rates[a] = mm.call_stats(prompts, batch=args.gen_batch, seed=0)
            print(f"[{key}] alpha={a:+.1f} call_rate={rates[a]:.3f} per_tool={ {k: round(v2,3) for k,v2 in tool_rates[a].items()} }", flush=True)

    out = HERE / f"results/mm_{key}.json"
    out.write_text(json.dumps({
        "model": key, "n_layers": mm.n_layers, "layer": best_layer,
        "depth": best_layer / mm.n_layers, "layer_map": layer_map,
        "baseline_proxy": base, "call_rate": rates, "tool_rates": tool_rates, "n_eval": len(qs)},
        indent=1))
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
