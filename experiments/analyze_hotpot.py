"""HotpotQA multi-hop search agents.

Input: results/mmagent/<model>_hotpot_{steer,bias,ban}_seed{0,1,2}.json (local BM25
search over the HotpotQA dev paragraphs, max 6 segments; bias = first position of
every assistant turn, ban = every position). Each logged query is re-run against the
same index to recover which paragraphs the model saw.
  matched   accuracy at matched searches/question, steering minus bias (induction
            side) and minus token ban (suppression side); per-seed interpolation,
            paired bootstrap 95% CI over questions
  behaviour at each knob's setting closest to 1.0 and 1.5 searches/question:
            complete   share of searching questions whose searches retrieved both
                       supporting paragraphs (the second hop was made)
            p_more|complete / p_more|incomplete
                       after a search, probability of searching again given that
                       both supporting paragraphs are / are not yet in hand
                       (a well-controlled agent stops when complete, continues when not)
            dup        share of searches that repeat an earlier query of the same episode
Writes results/hotpot_compare.json.
"""
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))  # repo root: local_search
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import local_search
from analyze_dense import compare

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root
R = HERE / "results" / "mmagent"
MODELS = ["qwen3-4b", "qwen3-8b", "qwen3-30b", "gemma4", "gptoss"]
COSTS = [0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
ITEMS = {it["question"]: it for it in json.loads((HERE / "data/hotpot_dev.json").read_text())}
DEV = json.loads((HERE / "data/hotpot_dev.json").read_text())


def items_for(seed, n=200):
    import random
    return random.Random(seed).sample(DEV, n)


def load(model, knob, side=None):
    seeds = []
    for s in (0, 1, 2):
        d = json.loads((R / f"{model}_hotpot_{knob}_seed{s}.json").read_text())
        pts = {float(k): v["records"] for k, v in d["results"].items()
               if v.get("malformed_rate", 0) <= 0.2 and (side is None or (float(k) >= 0 if side == "up" else float(k) <= 0))}
        seeds.append({k: pts[k] for k in sorted(pts)})
    return seeds


def as_mats(seeds):
    return [(np.array([[x["calls"] for x in recs] for recs in s.values()], float),
             np.array([[x["correct"] for x in recs] for recs in s.values()], float)) for s in seeds]


def norm_q(a):
    q = a.get("query", "") if isinstance(a, dict) else str(a)
    return " ".join(str(q).lower().split())


def behaviour(recs, items):
    complete, n_called, more_c, n_c, more_i, n_i, dup, n_s = 0, 0, 0, 0, 0, 0, 0, 0
    for r, it in zip(recs, items):
        qs = [norm_q(a) for a in r["args"]]
        if not qs:
            continue
        n_called += 1
        gold, seen, prev = set(it["supporting_titles"]), set(), set()
        for j, q in enumerate(qs):
            n_s += 1
            dup += q in prev
            prev.add(q)
            seen |= set(local_search.search_titles(q or "none", 3))
            again = j < len(qs) - 1
            if gold <= seen:
                n_c += 1
                more_c += again
            else:
                n_i += 1
                more_i += again
        complete += gold <= seen
    f = lambda a, b: a / b if b else float("nan")
    return {"complete": f(complete, n_called), "p_more|complete": f(more_c, n_c),
            "p_more|incomplete": f(more_i, n_i), "dup": f(dup, n_s)}


def main():
    out = {}
    for m in MODELS:
        row = {"matched": {}, "behaviour": {}}
        st_all = load(m, "steer")
        base_cost = float(np.mean([np.mean([x["calls"] for x in s[0.0]]) for s in st_all]))
        base_acc = float(np.mean([np.mean([x["correct"] for x in s[0.0]]) for s in st_all]))
        for side, other in (("up", "bias"), ("down", "ban")):
            st, ot = as_mats(load(m, "steer", side)), as_mats(load(m, other, side))
            for c in COSTS:
                if (side == "up" and c <= base_cost + 0.05) or (side == "down" and c >= base_cost - 0.05):
                    continue
                r = compare(st, ot, c)
                if r:
                    row["matched"].setdefault(f"steer-{other}", {})[c] = r
        for knob in ("steer", "bias", "ban"):
            seeds = load(m, knob)
            for target in (1.0, 1.5):
                beh, picks = [], []
                for si, s in enumerate(seeds):
                    k = min(s, key=lambda kk: abs(np.mean([x["calls"] for x in s[kk]]) - target))
                    recs = s[k]
                    cost = np.mean([x["calls"] for x in recs])
                    if abs(cost - target) > 0.3:
                        continue
                    b = behaviour(recs, items_for(si))
                    b.update(cost=float(cost), acc=float(np.mean([x["correct"] for x in recs])))
                    beh.append(b)
                    picks.append(k)
                if beh:
                    row["behaviour"][f"{knob}@{target}"] = {kk: float(np.nanmean([b[kk] for b in beh])) for kk in beh[0]} | {"settings": picks}
        out[m] = row
        print(f"\n===== {m}   unsteered: searches/q {base_cost:.2f}  acc {base_acc:.3f}")
        for name, cells in row["matched"].items():
            print(f"  {name:11s} acc diff at searches/q " + "  ".join(
                f"{c:g}: {r[0]:+.3f}{'*' if r[1] > 0 or r[2] < 0 else ' '}" for c, r in cells.items()))
        for name, b in row["behaviour"].items():
            print(f"  {name:10s} cost {b['cost']:.2f} acc {b['acc']:.3f} | both hops retrieved {b['complete']:.2f}  "
                  f"P(search again | complete) {b['p_more|complete']:.2f}  P(again | incomplete) {b['p_more|incomplete']:.2f}  "
                  f"repeated query {b['dup']:.2f}  settings {[round(x, 2) for x in b['settings']]}")
    (HERE / "results" / "hotpot_compare.json").write_text(json.dumps(out, indent=1))
    print("\n* = 95% CI excludes 0;  saved results/hotpot_compare.json")


if __name__ == "__main__":
    main()
