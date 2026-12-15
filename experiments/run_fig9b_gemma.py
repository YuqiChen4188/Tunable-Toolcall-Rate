"""Fig 9 follow-up: ALL-LAYER directional ablation on Gemma-4 (refusal-ablation
convention): at every decoder layer l, h' = h - (h . vhat_l) vhat_l with that
layer's own unit vector. Measures menu call rate, tail/head call rates, degen.
"""
import json
import pathlib
import random

import torch

import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))  # repo root: common/mm/serper
from mm import MMModel
from run_fig9 import degeneration, gen_texts

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root
MENU = ["search", "calculator", "python"]


class AllLayerAblation:
    def __init__(self, mm, vhats):
        self.mm = mm
        self.vhats = vhats  # {layer: unit vector tensor}
        self.handles = []
        self.on = False

    def _mk(self, vhat):
        dev = next(self.mm.model.parameters()).device
        vhat = vhat.to(dev, dtype=torch.bfloat16)

        def hook(module, inputs, output):
            if not self.on:
                return output
            h = output[0] if isinstance(output, tuple) else output
            proj = torch.einsum("...d,d->...", h.float(), vhat.float())
            h2 = h - proj.to(h.dtype).unsqueeze(-1) * vhat
            return (h2,) + output[1:] if isinstance(output, tuple) else h2
        return hook

    def __enter__(self):
        for L, vh in self.vhats.items():
            self.handles.append(
                self.mm.layers[L].register_forward_hook(self._mk(vh)))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()


def main():
    mm = MMModel("gemma4", "cuda:0")
    pack = torch.load(HERE / "results/mm_gemma4_vectors.pt", map_location="cpu",
                      weights_only=False)
    v_all = pack["v"]
    vhats = {L: v_all[L + 1] / v_all[L + 1].norm() for L in range(mm.n_layers)}

    qs = []
    for f in ("eval_search.json", "eval_calc.json", "eval_python.json"):
        items = json.loads((HERE / f"data/{f}").read_text())[:50]
        qs += [it["question"] for it in items]
    menu_prompts = [mm.render(q, MENU) for q in qs]

    pool = json.loads((HERE / "data/tail_pool.json").read_text())
    rng = random.Random(11)
    tail_q = [it["question"] for it in rng.sample(pool, 100)]
    import datasets as hfds
    popqa = hfds.load_dataset("akariasai/PopQA")["test"]
    rows = sorted(({"q": r["question"], "pop": int(r["s_pop"] or 0)}
                   for r in popqa), key=lambda r: -r["pop"])
    head_q = [r["q"] for r in rng.sample(rows[: len(rows) // 10], 100)]

    res = {}
    with AllLayerAblation(mm, vhats) as ab:
        for cond in ("baseline", "ablation"):
            ab.on = cond == "ablation"
            texts = gen_texts(mm, menu_prompts, batch=8)
            res[f"{cond}_menu_call"] = sum(mm.is_call(x) for x in texts) / len(texts)
            res[f"{cond}_menu_degen"] = degeneration(texts)
            th = {}
            for name, qs2 in (("tail", tail_q), ("head", head_q)):
                texts = gen_texts(mm, [mm.render(q, ["search"]) for q in qs2],
                                  batch=8)
                th[name] = sum(mm.is_call(x) for x in texts) / len(texts)
            res[f"{cond}_tail"] = th["tail"]
            res[f"{cond}_head"] = th["head"]
            print(f"{cond}: menu={res[f'{cond}_menu_call']:.3f} "
                  f"degen={res[f'{cond}_menu_degen']:.2f} "
                  f"tail={th['tail']:.3f} head={th['head']:.3f}", flush=True)

    out = HERE / "results/fig9b_gemma_alllayer.json"
    out.write_text(json.dumps(res, indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
