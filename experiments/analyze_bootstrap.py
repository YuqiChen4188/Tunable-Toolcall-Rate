"""Paired bootstrap confidence intervals for the main comparisons.

Unit = one (seed, question); every method sees the same questions for a given
seed, so resampling units with replacement keeps the pairing. B = 2000 resamples,
95% percentile intervals. CPU only, from saved per-question records.

  A  PopQA steering vs first-position logit bias: accuracy difference at matched
     searches/question (linear interpolation along each curve, recomputed inside
     every resample) and peak-accuracy difference (each method's best operating
     point re-selected inside every resample, so the selection is part of the CI)
  B  suppression: accuracy(steer alpha=-1 / -2) - accuracy(token ban beta=-100), and
     the share of answers with call text but no executed call, per task
  C  multi-turn (Qwen3-8B, PopQA tail): P(search again | first result already
     contains the answer), steering alpha=+1 vs the bias point with call rate ~1
Writes results/bootstrap_ci.json.
"""
import glob
import gzip
import json
import pathlib
import random
import re

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root
R = HERE / "results"
B = 2000
RNG = np.random.default_rng(0)
CALL_TEXT = ("tool_call", "to=functions", '"name"')


def ci(samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"mean": float(np.mean(samples)), "lo": float(lo), "hi": float(hi)}


def fmt(c):
    star = " *" if c["lo"] > 0 or c["hi"] < 0 else ""
    return f"{c['mean']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}]{star}"


# ---------------------------------------------------------------- loading
def mm_points(model, env, knob, seeds=(0, 1, 2)):
    """Grid-ordered list of points; each point = (cost array, correct array) over units."""
    runs = []
    for s in seeds:
        f = R / f"mmagent/{model}_{env}_{knob}_seed{s}.json"
        if not f.exists():
            return None
        d = json.loads(f.read_text())
        if d.get("partial"):  # unfinished run: skip until all seeds are complete
            return None
        runs.append(d["results"])
    n_pts = min(len(r) for r in runs)
    pts = []
    for j in range(n_pts):
        recs = [rec for r in runs for rec in list(r.values())[j]["records"]]
        pts.append((np.array([x["calls"] for x in recs], float), np.array([x["correct"] for x in recs], float)))
    return pts


def q4b_full_points(knob, seeds=(0, 1)):
    runs = [json.loads((R / f"fig1_right_neutral_seed{s}_full{'_bias' if knob == 'bias' else ''}.json").read_text())["results"]
            for s in seeds]
    n_pts = min(len(r) for r in runs)
    pts = []
    for j in range(n_pts):
        recs = [rec for r in runs for rec in list(r.values())[j]["records"]]
        pts.append((np.array([x["searches"] for x in recs], float), np.array([x["correct"] for x in recs], float)))
    return pts


# ---------------------------------------------------------------- A: frontiers
def interp(costs, accs, x):
    o = np.argsort(costs)
    c, a = costs[o], accs[o]
    if x < c[0] or x > c[-1]:
        return np.nan
    return float(np.interp(x, c, a))


def frontier_stats(steer, bias, xs):
    n = len(steer[0][0])
    idx_all = np.arange(n)
    out = {f"cost={x}": [] for x in xs}
    out["peak"] = []
    for b in range(B + 1):
        idx = idx_all if b == 0 else RNG.integers(0, n, n)
        sc = np.array([p[0][idx].mean() for p in steer]); sa = np.array([p[1][idx].mean() for p in steer])
        bc = np.array([p[0][idx].mean() for p in bias]); ba = np.array([p[1][idx].mean() for p in bias])
        if b == 0:
            continue
        for x in xs:
            out[f"cost={x}"].append(interp(sc, sa, x) - interp(bc, ba, x))
        out["peak"].append(sa.max() - ba.max())
    return {k: ci([v for v in vals if not np.isnan(v)]) for k, vals in out.items()
            if sum(not np.isnan(v) for v in vals) > B * 0.9}


# ---------------------------------------------------------------- B: suppression
def attempted_flags(model, env, knob, tag, seeds=(0, 1, 2)):
    flags = []
    for s in seeds:
        recs = json.loads((R / f"mmagent/{model}_{env}_{knob}_seed{s}.json").read_text())["results"]
        key = next(k for k in recs if f"{float(k):+.2f}" == tag[1:])
        trajs = [json.loads(l)["traj"] for l in gzip.open(R / f"mmagent/traj/{model}_{env}_{knob}_seed{s}_{tag}.jsonl.gz", "rt")]
        for rec, t in zip(recs[key]["records"], trajs):
            flags.append(float(rec["calls"] == 0 and any(m in t for m in CALL_TEXT)))
    return np.array(flags)


def correct_at(model, env, knob, key, seeds=(0, 1, 2)):
    out = []
    for s in seeds:
        out += [x["correct"] for x in json.loads((R / f"mmagent/{model}_{env}_{knob}_seed{s}.json").read_text())["results"][key]["records"]]
    return np.array(out, float)


def call_rate_at(model, env, knob, key, seeds=(0, 1, 2)):
    recs = [x for s in seeds for x in
            json.loads((R / f"mmagent/{model}_{env}_{knob}_seed{s}.json").read_text())["results"][key]["records"]]
    return sum(x["calls"] > 0 for x in recs) / len(recs)


def paired_diff(a, b):
    n = len(a)
    return ci([(a[i] - b[i]).mean() for i in (RNG.integers(0, n, n) for _ in range(B))])


# ---------------------------------------------------------------- C: multi-turn
RESP_QWEN = re.compile(r"<tool_response>\n(.*?)\n</tool_response>", re.S)


def again_if_sufficient(model, knob, key_fn, seeds=(0, 1, 2)):
    pool = json.loads((HERE / "data/tail_pool.json").read_text())
    flags = []
    for s in seeds:
        d = json.loads((R / f"mmagent/{model}_search_{knob}_seed{s}.json").read_text())
        key = key_fn(d["results"])
        tag = f"a{float(key):+.2f}" if knob == "steer" else f"b{float(key):+.2f}"
        items = random.Random(s).sample(pool, d["n"])
        trajs = [json.loads(l)["traj"] for l in gzip.open(R / f"mmagent/traj/{model}_search_{knob}_seed{s}_{tag}.jsonl.gz", "rt")]
        for it, t in zip(items, trajs):
            res = RESP_QWEN.findall(t)
            if not res:
                continue
            al = [str(a).lower() for a in json.loads(it["possible_answers"])]
            if any(a in res[0].lower() for a in al):
                flags.append(float(len(res) >= 2))
    return np.array(flags)


def main():
    out = {"A": {}, "B": {}, "C": {}}
    print("A. PopQA, steering minus logit bias (accuracy); * = 95% CI excludes 0")
    xs = (0.3, 0.6, 0.9)
    sets = [("qwen3-4b full (seeds 0-1)", q4b_full_points("steer"), q4b_full_points("bias"))]
    for m in ("qwen3-8b", "qwen3-30b", "gemma4", "gptoss"):
        sets.append((f"{m} tail", mm_points(m, "search", "steer"), mm_points(m, "search", "bias")))
        full_s, full_b = mm_points(m, "search_full", "steer"), mm_points(m, "search_full", "bias")
        if full_s and full_b:
            sets.append((f"{m} full", full_s, full_b))
    for name, st, bi in sets:
        if not st or not bi:
            continue
        r = frontier_stats(st, bi, xs)
        out["A"][name] = r
        print(f"  {name:28s} " + "  ".join(f"{k}: {fmt(v)}" for k, v in r.items()))

    print("\nB. suppression: accuracy(steer) - accuracy(token ban, beta=-100); attempted-but-not-executed rates")
    for m in ("qwen3-4b", "qwen3-8b", "qwen3-30b", "gemma4", "gptoss"):
        for env in ("calc", "python", "search"):
            try:
                ban = correct_at(m, env, "ban", "-100.0")
                row = {f"steer{a}-ban": paired_diff(correct_at(m, env, "steer", a), ban) for a in ("-1.0", "-2.0")}
                row["call_rate"] = {k: call_rate_at(m, env, kn, key) for k, kn, key in
                                    (("steer-1", "steer", "-1.0"), ("steer-2", "steer", "-2.0"), ("ban", "ban", "-100.0"))}
                fb = attempted_flags(m, env, "ban", "b-100.00")
                fs = attempted_flags(m, env, "steer", "a-2.00")
                row["attempted ban"] = ci([fb[RNG.integers(0, len(fb), len(fb))].mean() for _ in range(B)])
                row["attempted steer-2"] = ci([fs[RNG.integers(0, len(fs), len(fs))].mean() for _ in range(B)])
            except (FileNotFoundError, StopIteration, KeyError):
                continue
            out["B"][f"{m} {env}"] = row
            cr = row["call_rate"]
            mark = "" if cr["steer-1"] <= 0.05 else f" (steer-1 still calls {cr['steer-1']:.2f}: not comparable)"
            print(f"  {m:9s} {env:6s} calls s-1/s-2/ban={cr['steer-1']:.2f}/{cr['steer-2']:.2f}/{cr['ban']:.2f}  "
                  f"steer-1 - ban: {fmt(row['steer-1.0-ban'])}{mark}  steer-2 - ban: {fmt(row['steer-2.0-ban'])}  "
                  f"attempted: ban {row['attempted ban']['mean']:.3f} [{row['attempted ban']['lo']:.3f}, {row['attempted ban']['hi']:.3f}]"
                  f"  steer-2 {row['attempted steer-2']['mean']:.3f}")

    print("\nC. multi-turn, Qwen3-8B PopQA tail: P(search again | first result sufficient)")
    s = again_if_sufficient("qwen3-8b", "steer", lambda r: "1.0")
    b = again_if_sufficient("qwen3-8b", "bias", lambda r: max(r, key=lambda k: (r[k]["call_rate"], float(k))))
    cs = ci([s[RNG.integers(0, len(s), len(s))].mean() for _ in range(B)])
    cb = ci([b[RNG.integers(0, len(b), len(b))].mean() for _ in range(B)])
    out["C"] = {"steer a=+1": cs, "bias max-beta": cb, "n_steer": len(s), "n_bias": len(b)}
    print(f"  steer a=+1: {cs['mean']:.3f} [{cs['lo']:.3f}, {cs['hi']:.3f}] (n={len(s)})   "
          f"bias max beta: {cb['mean']:.3f} [{cb['lo']:.3f}, {cb['hi']:.3f}] (n={len(b)})")
    (R / "bootstrap_ci.json").write_text(json.dumps(out, indent=1))
    print(f"\nsaved {R / 'bootstrap_ci.json'}")


if __name__ == "__main__":
    main()
