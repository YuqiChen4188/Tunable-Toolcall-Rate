"""Combined replacement for the paper's Fig 1 (F1_headline), reproduction data only.

Left:  tool-call rate vs alpha for the three deployment envs (q10 vector, layer 22).
Right: cost/accuracy frontier with live Serper execution, mean +- std over 3 seeds.
No titles: the figure is captioned in the paper. Outputs PDF + PNG.
"""
import json
import pathlib
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root

# Okabe-Ito based, validated (CVD + contrast) for white surfaces
C_SEARCH, C_CALC, C_PY = "#0072B2", "#009E73", "#C28200"
C_NEUTRAL, C_HEAVY = "#0072B2", "#D55E00"
INK = "#444444"

LEFT_SERIES = [  # (results file, label, color, marker)
    ("fig1_left_search_q10.json", "search", C_SEARCH, "o"),
    ("fig1_left_calc_q10.json", "calculator", C_CALC, "s"),
    ("fig1_left_python_q10.json", "python", C_PY, "^"),
]
RIGHT_SERIES = [  # (glob pattern, label, color, marker)
    ("fig1_right_neutral_seed*.json", "neutral", C_NEUTRAL, "o"),
    ("fig1_right_heavy_seed*.json", "search-heavy", C_HEAVY, "s"),
]
# selective direct labels: (condition label, alpha, dx, dy, text)
ANNOT = [
    ("neutral", 0.0, 6, -14, r"$\alpha\leq 0$"),
    ("neutral", 1.0, 6, -12, "+1"),
    ("neutral", 1.5, 6, -12, "+1.5"),
    ("neutral", 2.0, 6, -12, "+2"),
    ("neutral", 2.5, 6, -12, "+2.5"),
    ("search-heavy", -1.0, -22, 6, "−1"),
    ("search-heavy", 0.0, -12, 9, "0"),
    ("search-heavy", 2.5, 0, 9, "+2.5"),
]


def despine(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#999999")
    ax.tick_params(colors="#666666", labelsize=10)
    ax.grid(alpha=0.25, linewidth=0.6)


def main():
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(12, 4.3))

    # ---- left: call rate vs alpha ----
    for fname, label, color, marker in LEFT_SERIES:
        d = json.loads((HERE / "results" / fname).read_text())
        rates = {float(k): v for k, v in d["call_rate"].items()}
        xs = sorted(rates)
        axl.plot(xs, [rates[a] for a in xs], marker=marker, color=color,
                 label=label, linewidth=2, markersize=7,
                 markeredgecolor="white", markeredgewidth=0.8, zorder=3)
    axl.set_xlabel(r"steering strength $\alpha$  (layer 22)", fontsize=11)
    axl.set_ylabel("tool-call rate", fontsize=11)
    axl.set_ylim(-0.03, 1.03)
    axl.legend(fontsize=10, loc="upper left", frameon=False)
    despine(axl)

    # ---- right: accuracy vs searches/question ----
    for pattern, label, color, marker in RIGHT_SERIES:
        per_alpha = defaultdict(list)
        for f in sorted((HERE / "results").glob(pattern)):
            d = json.loads(f.read_text())
            for a, r in d["results"].items():
                per_alpha[float(a)].append((r["searches_per_q"], r["acc"]))
        pts = []
        for a in sorted(per_alpha):
            xy = per_alpha[a]
            mx = sum(p[0] for p in xy) / len(xy)
            my = sum(p[1] for p in xy) / len(xy)
            sx = (sum((p[0] - mx) ** 2 for p in xy) / len(xy)) ** 0.5
            sy = (sum((p[1] - my) ** 2 for p in xy) / len(xy)) ** 0.5
            pts.append((a, mx, my, sx, sy))
        axr.errorbar([p[1] for p in pts], [p[2] for p in pts],
                     xerr=[p[3] for p in pts], yerr=[p[4] for p in pts],
                     fmt=marker + "-", color=color, label=label, linewidth=2,
                     markersize=7, markeredgecolor="white", markeredgewidth=0.8,
                     capsize=2.5, elinewidth=1, zorder=3)
        for cond, a, dx, dy, text in ANNOT:
            if cond != label:
                continue
            match = [p for p in pts if p[0] == a]
            if match:
                _, mx, my, _, _ = match[0]
                axr.annotate(text, (mx, my), xytext=(dx, dy),
                             textcoords="offset points", fontsize=8.5, color=INK)
    axr.set_xlabel("cost  (searches / question)", fontsize=11)
    axr.set_ylabel("answer accuracy", fontsize=11)
    axr.legend(fontsize=10, loc="lower right", frameon=False)
    despine(axr)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        out = HERE / f"results/F1_headline_repro.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"saved {out}")


if __name__ == "__main__":
    main()
