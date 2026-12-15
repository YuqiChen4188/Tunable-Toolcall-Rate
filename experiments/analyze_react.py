"""Plain-text ReAct agents, steering vs format-retargeted bias / ban.

Input: results/react/<model>_<env>_<knob>_seed<s>.json from run_react.py.
Per model and env:
  range     call rate reached by each knob at its weakest and strongest setting
            (can the knob move the call rate down to ~0 and up to ~1?)
  matched   accuracy at matched call rate, steering minus the other knob,
            interpolated per seed along each curve and averaged over the seeds
            present (bias on the induction side, ban on the suppression side;
            first-position bias as well on the suppression side), with a paired
            bootstrap 95% CI over questions
  loops     share of questions that hit the turn cap (>= 3 calls, cap 4 segments)
            at the point closest to call rate 0.9 on the induction side
Writes results/react_compare.json.
"""
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from analyze_dense import TARGETS, compare

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root
R = HERE / "results" / "react"
MODELS = ["qwen3-4b", "qwen3-8b", "qwen3-30b", "gemma4"]


def load(model, env, knob, side=None):
    seeds = []
    for s in (0, 1, 2):
        f = R / f"{model}_{env}_{knob}_seed{s}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        if d.get("partial"):
            continue
        pts = {float(k): v["records"] for k, v in d["results"].items()
               if side is None or (float(k) >= 0 if side == "up" else float(k) <= 0)}
        keys = sorted(pts)
        seeds.append((np.array([[x["calls"] > 0 for x in pts[k]] for k in keys], float),
                      np.array([[x["correct"] for x in pts[k]] for k in keys], float),
                      np.array([[x["calls"] >= 3 for x in pts[k]] for k in keys], float)))
    return seeds or None


def main():
    out = {}
    for m in MODELS:
        for env in ("calc", "search"):
            st = load(m, env, "steer")
            if st is None:
                continue
            row = {"n_seeds": len(st), "range": {}, "matched": {}, "loops_at_0.9": {}}
            for knob in ("steer", "bias", "ban"):
                k = load(m, env, knob)
                if k is None:
                    continue
                rates = np.mean([s[0].mean(1) for s in k], 0) if len({s[0].shape[0] for s in k}) == 1 else k[0][0].mean(1)
                row["range"][knob] = (float(rates.min()), float(rates.max()))
                up = load(m, env, knob, "up")
                if up and knob != "ban":
                    i = [int(np.argmin(abs(s[0].mean(1) - 0.9))) for s in up]
                    row["loops_at_0.9"][knob] = (float(np.mean([s[0][j].mean() for s, j in zip(up, i)])),
                                                 float(np.mean([s[2][j].mean() for s, j in zip(up, i)])),
                                                 float(np.mean([s[1][j].mean() for s, j in zip(up, i)])))
            base = float(np.mean([s[0][0].mean() for s in load(m, env, "steer", "up")]))
            for side, others in (("up", ("bias",)), ("down", ("ban", "bias"))):
                st_side = load(m, env, "steer", side)
                for other in others:
                    ot = load(m, env, other, side)
                    if ot is None or len(ot) != len(st_side):
                        continue
                    for c in TARGETS:
                        if (side == "up" and c <= base + 0.02) or (side == "down" and c >= base - 0.02):
                            continue
                        r = compare([s[:2] for s in st_side], [o[:2] for o in ot], c)
                        if r:
                            row["matched"].setdefault(f"{side}/steer-{other}", {})[c] = r
            out[f"{m}/{env}"] = row
            print(f"\n===== {m} {env} ({row['n_seeds']} seed(s)), unsteered call rate {base:.2f}")
            print("  call-rate range: " + "  ".join(f"{k} {a:.2f}-{b:.2f}" for k, (a, b) in row["range"].items()))
            print("  near call rate 0.9: " + "  ".join(f"{k}: rate {r:.2f}, >=3 calls {l:.2f}, acc {a:.2f}"
                                                     for k, (r, l, a) in row["loops_at_0.9"].items()))
            for name, cells in row["matched"].items():
                print(f"  {name:16s} " + "  ".join(f"{c:g}: {r[0]:+.3f}{'*' if r[1] > 0 or r[2] < 0 else ' '}"
                                                 for c, r in cells.items()))
    (HERE / "results" / "react_compare.json").write_text(json.dumps(out, indent=1))
    print("\n* = 95% CI excludes 0;  saved results/react_compare.json")


if __name__ == "__main__":
    main()
