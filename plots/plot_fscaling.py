"""Fig 4 (F_scaling_pareto): live-search PopQA cost/accuracy envelopes, five models.

All five models use the same setting:
PopQA rare tail, neutral system prompt, steering with each model's own vector,
3 evaluation seeds x 200 questions; a point is one alpha (seed mean, error bars =
std over seeds) and only non-dominated points are drawn.
  Qwen3-4B : results/fig1_right_neutral_seed{0,1,2}.json (Fig 2 runs, vectors_q10)
             plus the alpha=3.0/3.5 runs results/fig1_right_neutral_seed*_a3.json
  others   : results/mmagent/<model>_search_steer_seed{0,1,2}.json
Prints the numbers quoted in Sec 3.3. Outputs PDF + PNG.
"""
import glob
import json
import pathlib
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root
R = HERE / "results"
MODELS = [  # (key, label, color, marker)
    ("qwen3-4b", "Qwen3-4B", "#0072B2", "o"),
    ("qwen3-8b", "Qwen3-8B", "#009E73", "s"),
    ("qwen3-30b", "Qwen3-30B-A3B", "#E69F00", "^"),
    ("gemma4", "Gemma-4-E4B", "#CC79A7", "D"),
    ("gptoss", "gpt-oss-20b", "#D55E00", "v"),
]


def seed_runs(key):
    """{seed: {alpha: (searches/q, acc)}} for one model."""
    runs = {}
    if key == "qwen3-4b":
        for s in (0, 1, 2):
            pts = {}
            for f in (R / f"fig1_right_neutral_seed{s}.json", R / f"fig1_right_neutral_seed{s}_a3.json"):
                for a, r in json.loads(f.read_text())["results"].items():
                    pts[float(a)] = (r["searches_per_q"], r["acc"])
            runs[s] = pts
    else:
        for f in sorted(glob.glob(str(R / f"mmagent/{key}_search_steer_seed[0-9].json"))):
            d = json.loads(pathlib.Path(f).read_text())
            runs[d["seed"]] = {float(a): (r["calls_per_q"], r["acc"]) for a, r in d["results"].items()}
    return runs


def envelope(key):
    runs = seed_runs(key)
    alphas = sorted(set.intersection(*(set(r) for r in runs.values())))
    pts = []
    for a in alphas:
        cost = [runs[s][a][0] for s in runs]
        acc = [runs[s][a][1] for s in runs]
        pts.append({"alpha": a, "cost": statistics.mean(cost), "acc": statistics.mean(acc),
                    "acc_sd": statistics.stdev(acc), "cost_sd": statistics.stdev(cost)})
    front = [p for p in pts if not any(q is not p and q["cost"] <= p["cost"] and q["acc"] >= p["acc"]
                                        for q in pts)]
    return sorted(front, key=lambda p: p["cost"]), pts


def main():
    fig, ax = plt.subplots(figsize=(4.9, 3.5))
    summary = {}
    for key, label, color, marker in MODELS:
        front, allpts = envelope(key)
        ax.errorbar([p["cost"] for p in front], [p["acc"] for p in front], yerr=[p["acc_sd"] for p in front],
                    fmt=marker + "-", color=color, linewidth=2, markersize=6, markeredgecolor="white",
                    markeredgewidth=0.7, elinewidth=1, capsize=2, label=label)
        low = min(allpts, key=lambda p: (p["cost"], -p["acc"]))
        peak = max(front, key=lambda p: p["acc"])
        summary[key] = {"lowest_cost": low, "peak": peak, "front": front}
        print(f"{label:14s} lowest-cost point: acc={low['acc']:.3f} at {low['cost']:.2f} searches/q (alpha={low['alpha']:+g}); "
              f"peak: acc={peak['acc']:.3f}±{peak['acc_sd']:.3f} at {peak['cost']:.2f} searches/q (alpha={peak['alpha']:+g}); "
              f"gain x{peak['acc'] / low['acc']:.2f}")
    ax.set_xlabel("average searches / question", fontsize=11)
    ax.set_ylabel("Accuracy", fontsize=11)
    ax.set_xlim(-0.06, None)
    ax.grid(alpha=0.25, linewidth=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors="#666666", labelsize=9)
    ax.legend(loc="lower right", fontsize=8.5, frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        out = R / f"F_scaling_pareto_repro.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"saved {out}")
    (R / "F_scaling_pareto_repro.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
