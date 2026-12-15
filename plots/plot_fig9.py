"""Plot Fig 9 replacement: clamp curves with ablation stars (left) and the
over-user's tail/head gap, baseline vs ablation (right). No titles."""
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root
C_GEMMA, C_QWEN = "#009E73", "#0072B2"
C_TAIL, C_HEAD = "#D55E00", "#56B4E9"


def main():
    g = json.loads((HERE / "results/fig9_gemma4.json").read_text())
    q = json.loads((HERE / "results/fig9_qwen3-4b.json").read_text())
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(11.5, 4.3))

    for d, name, color, mark in [(g, "Gemma-4-E4B (over-user)", C_GEMMA, "s"),
                                 (q, "Qwen3-4B (under-user)", C_QWEN, "o")]:
        ts = sorted(float(k) for k in d["clamp"])
        axl.plot(ts, [d["clamp"][f"{t:g}" if f"{t:g}" in d["clamp"] else str(t)]
                      for t in ts], mark + "-", color=color, linewidth=2.2,
                 markersize=7, markeredgecolor="white", markeredgewidth=0.8,
                 label=name)
        axl.plot([d["t_ablation"]], [d["ablation_call_rate"]], "*", color=color,
                 markersize=17, markeredgecolor="white", markeredgewidth=0.8,
                 zorder=5)
    axl.annotate("ablation\n(remove axis)", (q["t_ablation"], q["ablation_call_rate"]),
                 xytext=(-10, 26), textcoords="offset points", fontsize=9,
                 color="#777777",
                 arrowprops=dict(arrowstyle="-", color="#999999", lw=0.8))
    axl.set_xlabel(r"clamped projection onto $\hat v$  (std from baseline mean)",
                   fontsize=11)
    axl.set_ylabel("tool-call rate", fontsize=11)
    axl.legend(fontsize=9, frameon=False, loc="upper left")

    th = g["tail_head"]
    w = 0.36
    for j, (grp, color, label) in enumerate([
            ("tail", C_TAIL, "tail (model can't answer)"),
            ("head", C_HEAD, "head (model knows)")]):
        ys = [th["baseline"][grp], th["ablation"][grp]]
        axr.bar(np.arange(2) + (j - 0.5) * w, ys, width=w, color=color,
                label=label)
    for i, cond in enumerate(("baseline", "ablation")):
        gap = th[cond]["tail"] - th[cond]["head"]
        y = max(th[cond]["tail"], th[cond]["head"])
        axr.text(i, y + 0.03, f"gap {gap:+.2f}", ha="center", fontsize=10,
                 color="#555555")
    axr.set_xticks(range(2))
    axr.set_xticklabels(["baseline", "ablation"], fontsize=11)
    axr.set_ylabel("tool-call rate", fontsize=11)
    axr.set_ylim(0, 1.22)
    axr.legend(fontsize=9, frameon=False, loc="upper center",
               bbox_to_anchor=(0.5, 1.0))

    for ax in (axl, axr):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#999999")
        ax.tick_params(colors="#666666", labelsize=10)
        ax.grid(alpha=0.25, linewidth=0.6, axis="y")
        ax.set_axisbelow(True)
    axl.grid(alpha=0.25, linewidth=0.6)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        out = HERE / f"results/F9_projection_repro.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"saved {out}")


if __name__ == "__main__":
    main()
