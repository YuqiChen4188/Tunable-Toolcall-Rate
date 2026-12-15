"""System prompts of graded strength vs steering.

Rare-tail PopQA, 3 seeds x 200 questions, five models. Each prompt in
common.SYSTEM_PROMPTS gives one operating point at alpha=0; the neutral-prompt
steering sweep gives a curve. Per seed we interpolate the steering curve's accuracy
at the prompt point's searches/question (cost) and report the difference
prompt - steering (mean and seed std; positive = the prompt is the better buy at
that cost). Prompts outside the steering curve's cost range get no comparison.
Also reports the spread over the three paraphrases of the heavy prompt
(heavy, heavy_p2, heavy_p3) as a measure of wording sensitivity.
Writes results/e10_prompts.json and a figure.
"""
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))  # repo root: common
from common import SYSTEM_PROMPTS

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root
R = HERE / "results"
MODELS = ["qwen3-4b", "qwen3-8b", "qwen3-30b", "gemma4", "gptoss"]
SEEDS = (0, 1, 2)
MARK = {"enc_mild": "^", "heavy": "s", "heavy_p2": "s", "heavy_p3": "s", "enc_strong": "D",
        "always": "*", "dis_mild": "v", "dis_strong": "v", "neutral": "o"}


def load(model, prompt, seed):
    """{alpha: (acc, searches per question)} or None if the run is missing."""
    if model == "qwen3-4b":
        f = R / f"fig1_right_{prompt}_seed{seed}.json"
        cost = "searches_per_q"
    else:
        suffix = "" if prompt == "neutral" else f"_sys{prompt}"
        f = R / f"mmagent/{model}_search_steer_seed{seed}{suffix}.json"
        cost = "calls_per_q"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    if d.get("partial"):
        return None
    return {float(k): (v["acc"], v[cost]) for k, v in d["results"].items()}


def interp(curve, x):
    pts = sorted(curve.values(), key=lambda p: p[1])
    xs, ys = np.array([p[1] for p in pts]), np.array([p[0] for p in pts])
    if x < xs[0] - 1e-9 or x > xs[-1] + 1e-9:
        return None
    return float(np.interp(x, xs, ys))


def main():
    out = {}
    fig, axes = plt.subplots(1, len(MODELS), figsize=(21, 4))
    for ax, m in zip(axes, MODELS):
        steer = [load(m, "neutral", s) for s in SEEDS]
        out[m] = {}
        print(f"\n===== {m}")
        for p in SYSTEM_PROMPTS:
            runs = [load(m, p, s) for s in SEEDS]
            if any(r is None for r in runs):
                continue
            pts = [r[0.0] for r in runs]
            acc, cost = np.mean([a for a, _ in pts]), np.mean([c for _, c in pts])
            diffs = [a - interp(st, c) for (a, c), st in zip(pts, steer) if interp(st, c) is not None]
            row = {"acc": float(acc), "cost": float(cost),
                   "acc_seed_std": float(np.std([a for a, _ in pts]))}
            if len(diffs) == len(SEEDS):
                row["vs_steer"] = (float(np.mean(diffs)), float(np.std(diffs)))
            out[m][p] = row
            vs = f"{row['vs_steer'][0]:+.3f} (sd {row['vs_steer'][1]:.3f})" if "vs_steer" in row else "  outside steering range"
            print(f"  {p:11s} acc {acc:.3f}  searches/q {cost:.2f}  | prompt - steering at same cost: {vs}")
        heavy = [p for p in ("heavy", "heavy_p2", "heavy_p3") if p in out[m]]
        if len(heavy) == 3:
            accs, costs = [out[m][p]["acc"] for p in heavy], [out[m][p]["cost"] for p in heavy]
            out[m]["heavy_paraphrase_range"] = {"acc": [min(accs), max(accs)], "cost": [min(costs), max(costs)]}
            print(f"  heavy paraphrases: acc {min(accs):.3f}-{max(accs):.3f}, searches/q {min(costs):.2f}-{max(costs):.2f}")
        # neutral steering curve (seed mean) and prompt points
        alphas = sorted(set.intersection(*[set(s) for s in steer]))
        xs = [np.mean([s[a][1] for s in steer]) for a in alphas]
        ys = [np.mean([s[a][0] for s in steer]) for a in alphas]
        ax.plot(xs, ys, "o-", color="#0072B2", ms=4, lw=1.6, label="steering (neutral prompt)")
        for p, row in out[m].items():
            if p in SYSTEM_PROMPTS and p != "neutral":
                ax.plot(row["cost"], row["acc"], MARK[p], color="#D55E00", ms=7, ls="none")
                ax.annotate(p, (row["cost"], row["acc"]), fontsize=6.5, xytext=(3, 3), textcoords="offset points")
        ax.set_title(m, fontsize=10)
        ax.set_xlabel("searches / question")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("accuracy (rare-tail PopQA)")
    axes[0].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(R / "e10_prompts.png", dpi=180)
    (R / "e10_prompts.json").write_text(json.dumps(out, indent=1))
    print(f"\nsaved {R / 'e10_prompts.json'}")


if __name__ == "__main__":
    main()
