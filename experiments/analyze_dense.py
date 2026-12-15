"""Accuracy at matched call rate with the call-rate-matched dense grids.

Merges each run results/mmagent/<model>_<env>_<knob>_seed<s>.json with its dense
companion (..._dense.json, knob values placed by make_dense_grid.py so that every
knob is sampled near the same target call rates). Knob values differ per seed, so
the comparison is done per seed: along each knob's (call rate, accuracy) curve the
accuracy is interpolated at target call rate c, then averaged over the 3 seeds.
  induction side  (c above the unsteered rate): steering (alpha >= 0) vs first-position bias (beta >= 0)
  suppression side (c below it):                steering (alpha <= 0) vs token ban (beta <= 0)
95% CIs from a paired bootstrap over questions within each seed (same items for
both knobs), B = 1000. Settings with malformed rate > 0.2 are dropped (degenerate
over-steering). Writes results/dense_compare.json.
"""
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root
R = HERE / "results" / "mmagent"
RNG = np.random.default_rng(0)
B = 1000
MODELS = ["qwen3-4b", "qwen3-8b", "qwen3-30b", "gemma4", "gptoss"]
ENVS = {"gsm8k": "calc", "bbh": "python", "popqa": "search", "popqa_full": "search_full_paper"}
TARGETS = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]


def run_file(model, env, knob, s, suffix):
    if env == "search_full_paper":  # Qwen3-4B full PopQA, paper pipeline (run_fig1_right.py)
        return HERE / "results" / f"fig1_right_neutral_seed{s}_full{'_bias' if knob == 'bias' else ''}{suffix}.json"
    return R / f"{model}_{env}_{knob}_seed{s}{suffix}.json"


def load(model, env, knob, side):
    """Per seed: (called [n_pts, n_q], correct [n_pts, n_q]) for the points on the given side of 0."""
    if env == "search_full_paper" and knob == "ban":
        return None
    seeds = []
    for s in (0, 1, 2):
        pts = {}
        for suffix in ("", "_dense"):
            f = run_file(model, env, knob, s, suffix)
            if not f.exists():
                if suffix == "":
                    return None
                continue
            d = json.loads(f.read_text())
            if d.get("partial"):
                return None
            for k, v in d["results"].items():
                k = float(k)
                if (k >= 0 if side == "up" else k <= 0) and v.get("malformed_rate", 0.0) <= 0.2:
                    pts[k] = v["records"]
        keys = sorted(pts)
        seeds.append((np.array([[x.get("calls", x.get("searches", 0)) > 0 for x in pts[k]] for k in keys], float),
                      np.array([[x["correct"] for x in pts[k]] for k in keys], float)))
    return seeds


def acc_at(called, correct, c):
    r, a = called.mean(1), correct.mean(1)
    o = np.argsort(r)
    r, a = r[o], a[o]
    if c < r[0] - 1e-9 or c > r[-1] + 1e-9:
        return np.nan
    return float(np.interp(c, r, a))


def compare(st, other, c):
    pt = np.mean([acc_at(*s, c) - acc_at(*o, c) for s, o in zip(st, other)])
    if np.isnan(pt):
        return None
    vals = []
    for _ in range(B):
        ds = []
        for s, o in zip(st, other):
            idx = RNG.integers(0, s[0].shape[1], s[0].shape[1])
            ds.append(acc_at(s[0][:, idx], s[1][:, idx], c) - acc_at(o[0][:, idx], o[1][:, idx], c))
        if not np.isnan(ds).any():
            vals.append(np.mean(ds))
    if len(vals) < 0.8 * B:
        return None
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(pt), float(lo), float(hi)


def main():
    out = {}
    for m in MODELS:
        for task, env in ENVS.items():
            if (m == "qwen3-4b" and env == "search") or (m != "qwen3-4b" and env == "search_full_paper"):
                continue  # Qwen3-4B PopQA: paper pipeline, full pool only (tail grid not densified)
            row = {}
            for side, other_knob in (("up", "bias"), ("down", "ban")):
                st, ot = load(m, env, "steer", side), load(m, env, other_knob, side)
                if st is None or ot is None:
                    continue
                base = np.mean([s[0][0].mean() if side == "up" else s[0][-1].mean() for s in st])
                res = {}
                for c in TARGETS:
                    if (side == "up" and c <= base + 0.02) or (side == "down" and c >= base - 0.02):
                        continue
                    r = compare(st, ot, c)
                    if r:
                        res[c] = r
                row[side] = {"vs": other_knob, "base_call_rate": float(base), "matched": res}
            if not row:
                continue
            out[f"{m}/{task}"] = row
            for side, v in row.items():
                cells = "  ".join(f"{c:g}: {r[0]:+.3f}{'*' if r[1] > 0 or r[2] < 0 else ' '}" for c, r in v["matched"].items())
                print(f"{m:9s} {task:6s} {side:4s} steer-{v['vs']:4s} (base {v['base_call_rate']:.2f}) | {cells or '-'}")
    (HERE / "results" / "dense_compare.json").write_text(json.dumps(out, indent=1))
    print("\n* = 95% CI excludes 0;  saved results/dense_compare.json")


if __name__ == "__main__":
    main()
