"""Steering vs first-position logit bias vs token ban on PopQA rare tail,
all five paper models (live search, 3 seeds, n=200 per seed).

Qwen3-4B steering/bias come from the paper-pipeline runs (fig1_right_neutral_seed*,
vectors_q10; bias = E8); everything else from results/mmagent/. Reports, per model:
seed-mean cost/accuracy curves, accuracy at matched searches/question, the best
accuracy each knob reaches, and the suppression end (call rate, accuracy, and the
share of answers where a call was attempted but none executed).
Writes results/mm_popqa_compare.{png,json}.
"""
import glob
import gzip
import json
import pathlib
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root
R = HERE / "results"
MODELS = ["qwen3-4b", "qwen3-8b", "qwen3-30b", "gemma4", "gptoss"]
LABEL = {"qwen3-4b": "Qwen3-4B", "qwen3-8b": "Qwen3-8B", "qwen3-30b": "Qwen3-30B-A3B",
         "gemma4": "Gemma-4-E4B", "gptoss": "gpt-oss-20b"}
COLORS = {"steer": "#0072B2", "bias": "#D55E00", "ban": "#009E73"}
CALL_TEXT = ("tool_call", "to=functions", '"name"')


def runs(model, knob):
    if model == "qwen3-4b" and knob in ("steer", "bias"):
        pat = "fig1_right_neutral_seed[0-9].json" if knob == "steer" else "fig1_right_neutral_seed[0-9]_bias.json"
        return [json.loads(pathlib.Path(f).read_text()) for f in sorted(glob.glob(str(R / pat)))]
    return [json.loads(pathlib.Path(f).read_text())
            for f in sorted(glob.glob(str(R / f"mmagent/{model}_search_{knob}_seed[0-9].json")))]


def curve(rs):
    """Seed-mean (key, cost, acc, call_rate) per grid position."""
    out = []
    for j in range(min(len(r["results"]) for r in rs)):
        pts = [list(r["results"].values())[j] for r in rs]
        cost = st.mean(p.get("searches_per_q", p.get("calls_per_q")) for p in pts)
        out.append((list(rs[0]["results"])[j], cost, st.mean(p["acc"] for p in pts),
                    st.mean(p["call_rate"] for p in pts)))
    return out


def interp(pts, x):
    pts = sorted((c, a) for _, c, a, _ in pts)
    for (c0, a0), (c1, a1) in zip(pts, pts[1:]):
        if c0 <= x <= c1 and c1 > c0:
            return a0 + (a1 - a0) * (x - c0) / (c1 - c0)
    return None


def attempted_not_executed(model, knob, key):
    """Share of answers with no executed call whose trajectory still contains call text."""
    n = hit = 0
    tag = f"a{float(key):+.2f}" if knob == "steer" else f"b{float(key):+.2f}"
    for f in sorted(glob.glob(str(R / f"mmagent/traj/{model}_search_{knob}_seed[0-9]_{tag}.jsonl.gz"))):
        seed = f.split("_seed")[1][0]
        recs = json.loads((R / f"mmagent/{model}_search_{knob}_seed{seed}.json").read_text())["results"][key]["records"]
        for line, r in zip(gzip.open(f, "rt"), recs):
            if r["calls"] == 0:
                n += 1
                hit += any(m in json.loads(line)["traj"] for m in CALL_TEXT)
    return hit / n if n else None


def main():
    out = {}
    fig, axes = plt.subplots(1, 5, figsize=(21, 3.9))
    for ax, m in zip(axes, MODELS):
        cur = {k: curve(runs(m, k)) for k in ("steer", "bias", "ban")}
        base = next(p for p in cur["bias"] if float(p[0]) == 0.0)
        best = {k: max(cur[k], key=lambda p: p[2]) for k in ("steer", "bias")}
        matched = {x: (interp(cur["steer"], x), interp(cur["bias"], x)) for x in (0.3, 0.6, 0.9, 1.2)}
        sup = {"steer -1": next((p for p in cur["steer"] if float(p[0]) == -1.0), None),
               "steer -2": next((p for p in cur["steer"] if float(p[0]) == -2.0), None),
               "bias -20": next((p for p in cur["bias"] if float(p[0]) == -20.0), None),
               "ban -100": next((p for p in cur["ban"] if float(p[0]) == -100.0), None)}
        broken = {"steer -2": attempted_not_executed(m, "steer", "-2.0") if m != "qwen3-4b" else None,
                  "ban -100": attempted_not_executed(m, "ban", "-100.0")}
        out[m] = {"curves": cur, "baseline": base, "best": best, "matched": matched,
                  "suppression": sup, "attempted_not_executed": broken}

        print(f"\n== {LABEL[m]}  baseline: acc={base[2]:.3f} searches/q={base[1]:.2f} call_rate={base[3]:.2f}")
        for k in ("steer", "bias"):
            b = best[k]
            print(f"   best {k:5s}: acc={b[2]:.3f} at {b[1]:.2f} searches/q ({k}={float(b[0]):g})")
        print("   matched cost (steer / bias): " + "  ".join(
            f"{x}: {s:.3f}/{b:.3f}" for x, (s, b) in matched.items() if s is not None and b is not None))
        print("   suppression (call rate / acc): " + "  ".join(
            f"{k}: {p[3]:.2f}/{p[2]:.3f}" for k, p in sup.items() if p))
        print("   attempted but not executed: " + "  ".join(
            f"{k}: {v:.1%}" for k, v in broken.items() if v is not None))

        for k, c in cur.items():
            pts = sorted((cost, acc) for _, cost, acc, _ in c)
            ax.plot(*zip(*pts), "o-", color=COLORS[k], ms=4, lw=1.8,
                    label={"steer": "steering", "bias": "logit bias (first pos.)", "ban": "token ban"}[k])
        ax.set_title(LABEL[m], fontsize=10)
        ax.set_xlabel("searches / question")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("PopQA tail accuracy")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(R / "mm_popqa_compare.png", dpi=180)
    (R / "mm_popqa_compare.json").write_text(json.dumps(out, indent=1))
    print(f"\nsaved {R / 'mm_popqa_compare.png'} and .json")


if __name__ == "__main__":
    main()
