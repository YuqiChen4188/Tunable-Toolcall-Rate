"""Plot Fig 4 replacement: whether moves, which doesn't (two-tool menu).
No title (captioned in the paper). Outputs PDF + PNG."""
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root
C_WHETHER, C_WHICH = "#0072B2", "#D55E00"


def main():
    d = json.loads((HERE / "results/fig4_dissociation.json").read_text())["two_tool"]
    alphas = sorted(float(a) for a in d)
    call = [d[f"{a:g}" if f"{a:g}" in d else str(a)]["call_rate"] for a in alphas]
    appr = [d[f"{a:g}" if f"{a:g}" in d else str(a)]["appropriate_given_called"]
            for a in alphas]

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.axvspan(min(alphas) - 0.2, 0.45, color="#000000", alpha=0.05, zorder=0)
    ax.text(-1.0, 0.38, "$\\approx$ 0 calls\n(choice undefined)", fontsize=9,
            color="#777777", ha="center")
    ax.plot(alphas, call, "o-", color=C_WHETHER, linewidth=2, markersize=8,
            markeredgecolor="white", markeredgewidth=0.8,
            label="total tool-call rate  (WHETHER)")
    # WHICH is only meaningful where a non-trivial fraction of questions called
    d_all = json.loads((HERE / "results/fig4_dissociation.json").read_text())["two_tool"]
    xs = [a for a, c, p in zip(alphas, call, appr) if p is not None and c >= 0.10]
    ys = [p for c, p in zip(call, appr) if p is not None and c >= 0.10]
    ax.plot(xs, ys, "s-", color=C_WHICH, linewidth=2, markersize=8,
            markeredgecolor="white", markeredgewidth=0.8,
            label="tool choice appropriate | called  (WHICH)")
    ax.set_xlabel(r"steering strength $\alpha$  ($v_{\mathrm{menu}}$, "
                  "search+calculator menu)", fontsize=11)
    ax.set_ylabel("rate", fontsize=11)
    ax.set_ylim(-0.04, 1.06)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#999999")
    ax.tick_params(colors="#666666", labelsize=10)
    ax.grid(alpha=0.25, linewidth=0.6)
    ax.legend(fontsize=9, frameon=False, loc="upper left",
              bbox_to_anchor=(0.02, 0.90))
    fig.tight_layout()
    for ext in ("pdf", "png"):
        out = HERE / f"results/F4_dissociation_repro.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"saved {out}")


if __name__ == "__main__":
    main()
