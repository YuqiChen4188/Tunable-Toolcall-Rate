"""Plot Fig 8 replacement: per-tool cost/accuracy frontier with local execution.
Three panels with small header labels (as in the original); no figure title."""
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root
PANELS = [("fig8_search", "search  ·  PopQA", "#0072B2", "o"),
          ("fig8_calc", "calculator  ·  GSM8K", "#009E73", "s"),
          ("fig8_python", "python  ·  BBH", "#C28200", "^")]


def main():
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))
    for ax, (key, label, color, mark) in zip(axes, PANELS):
        d = json.loads((HERE / f"results/{key}.json").read_text())["results"]
        pts = sorted(((float(a), r["calls_per_q"], r["acc"])
                      for a, r in d.items()))
        xs = [p[1] for p in pts]
        ys = [p[2] for p in pts]
        ax.plot(xs, ys, mark + "-", color=color, linewidth=2, markersize=7,
                markeredgecolor="white", markeredgewidth=0.8)
        used = []
        for a, x, y in pts:
            tag = fr"$\alpha={a:+g}$" + ("  (off)" if a == 0 else "")
            dy = 5
            while any(abs(x - ux) < 0.06 * max(xs + [0.1]) and abs(dy - udy) < 9
                      for ux, udy in used):
                dy -= 10
            used.append((x, dy))
            ax.annotate(tag, (x, y), xytext=(6, dy), textcoords="offset points",
                        fontsize=7.5, color="#555555")
        ax.set_title(label, fontsize=11, loc="left", fontweight="bold")
        ax.set_xlabel("tool calls / question", fontsize=10)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#999999")
        ax.tick_params(colors="#666666", labelsize=9)
        ax.grid(alpha=0.25, linewidth=0.6)
    axes[0].set_ylabel("task accuracy", fontsize=10)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        out = HERE / f"results/F8_multitool_pareto_repro.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"saved {out}")


if __name__ == "__main__":
    main()
