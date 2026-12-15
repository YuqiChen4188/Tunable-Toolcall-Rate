"""Call-rate-matched dense grids for steering, logit bias and token ban.

The comparison at matched cost interpolates each knob's curve between measured
points; steering uses a fixed alpha grid while the bias grid is placed at
first-token-gap quantiles, so the two knobs are unequally sampled. This script
reads the existing seed-level call-rate curves (results/mmagent/) and, for each
target call rate c, interpolates the knob value that should reach c, for every
knob symmetrically:
  induction side (c above the unsteered rate): steering alpha > 0, bias beta > 0
  suppression side (c below it): steering alpha < 0, token ban beta < 0
Values already measured (or within 0.05 of one) are skipped. Prints one line per
job: model env knob seed comma-separated-values. Unreachable targets are dropped.
"""
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root
R = HERE / "results" / "mmagent"
TARGETS = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
SIDE = {"steer": "both", "bias": "up", "ban": "down"}


def curve(model, env, knob, seed):
    f = R / f"{model}_{env}_{knob}_seed{seed}.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    pts = sorted((float(k), v["call_rate"]) for k, v in d["results"].items())
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])


def value_for(x, r, c):
    """Knob value reaching call rate c on the monotone envelope of the curve, or None."""
    if r[-1] >= r[0]:
        mono = np.maximum.accumulate(r)
        if c < mono[0] or c > mono[-1]:
            return None
        i = int(np.argmax(mono >= c))
        if i == 0:
            return float(x[0])
        return float(x[i - 1] + (x[i] - x[i - 1]) * (c - mono[i - 1]) / (mono[i] - mono[i - 1])) if mono[i] > mono[i - 1] else None
    return None


def main():
    models = ["qwen3-4b", "qwen3-8b", "qwen3-30b", "gemma4", "gptoss"]
    envs = ["calc", "python", "search"]
    for m in models:
        for env in envs:
            if m == "qwen3-4b" and env == "search":
                continue  # Qwen3-4B PopQA runs use the paper pipeline; densified separately
            for knob in ("steer", "bias", "ban"):
                for s in (0, 1, 2):
                    cur = curve(m, env, knob, s)
                    base = curve(m, env, "steer", s)
                    if cur is None or base is None:
                        continue
                    x, r = cur
                    base_rate = float(base[1][list(base[0]).index(0.0)])
                    side = SIDE[knob]
                    keep_x = x[x >= 0] if side == "up" else (x[x <= 0] if side == "down" else x)
                    keep_r = r[x >= 0] if side == "up" else (r[x <= 0] if side == "down" else r)
                    order = np.argsort(keep_x)
                    keep_x, keep_r = keep_x[order], keep_r[order]
                    vals = []
                    for c in TARGETS:
                        if side == "up" and c <= base_rate + 0.02:
                            continue
                        if side == "down" and c >= base_rate - 0.02:
                            continue
                        v = value_for(keep_x, keep_r, c)
                        if v is None:
                            continue
                        if np.min(np.abs(x - v)) < 0.05 or any(abs(v - u) < 0.05 for u in vals):
                            continue
                        vals.append(round(v, 3))
                    if vals:
                        print(m, env, knob, s, ",".join(f"{v:g}" for v in sorted(vals)))


if __name__ == "__main__":
    sys.exit(main())
