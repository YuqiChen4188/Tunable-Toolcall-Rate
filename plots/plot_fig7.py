"""Plot Fig 7 replacement: baseline propensity per popularity decile (left) and
induced call rate by tail/mid/head at alpha=+1/+2 (right). No titles."""
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root
C1, C2 = "#56B4E9", "#0072B2"
GROUPS = [("tail\n(d0–4)", range(0, 5)), ("mid\n(d5–7)", range(5, 8)),
          ("head\n(d8–9)", range(8, 10))]


def main():
    d = json.loads((HERE / "results/fig7_knowledge.json").read_text())
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(11, 4.1))

    xs = sorted(int(k) for k in d["baseline_logp"])
    axl.plot(xs, [d["baseline_logp"][str(x)] for x in xs], "o-", color=C2,
             linewidth=2.2, markersize=7, markeredgecolor="white",
             markeredgewidth=0.8)
    axl.set_xlabel("PopQA popularity decile  (0 = rarest)", fontsize=11)
    axl.set_ylabel(r"baseline $\log P(\langle$tool_call$\rangle)$", fontsize=11)
    axl.set_xticks(xs)

    w = 0.36
    for j, (alpha, color) in enumerate([("1.0", C1), ("2.0", C2)]):
        rates = d["steered"][alpha]
        ys = [np.mean([rates[str(dec)] for dec in decs]) for _, decs in GROUPS]
        axr.bar(np.arange(len(GROUPS)) + (j - 0.5) * w, ys, width=w, color=color,
                label=fr"$\alpha=+{alpha[0]}$")
    axr.set_xticks(range(len(GROUPS)))
    axr.set_xticklabels([g for g, _ in GROUPS], fontsize=10)
    axr.set_ylabel("induced tool-call rate", fontsize=11)
    axr.legend(fontsize=10, frameon=False)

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
        out = HERE / f"results/F7_knowledge_selective_repro.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"saved {out}")


if __name__ == "__main__":
    main()
