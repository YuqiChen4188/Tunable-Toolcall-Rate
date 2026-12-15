"""Does the knob keep the second-search decision
content-dependent once a tool result is in context? CPU only, saved trajectories.

For every question that searched at least once, the first tool result is called
"sufficient" when it already contains a gold PopQA alias. A content-sensitive
policy re-searches mostly when the first result is insufficient; a blanket push
re-searches regardless. Per operating point we report the call rate, P(search
again | first result sufficient / insufficient), their gap, and accuracy when the
first result was sufficient (did the model use it). Points are pooled over seeds
and compared between steering and the first-position logit bias.

Data: PopQA rare tail from results/mmagent/ (Qwen3-8B, Qwen3-30B, Gemma-4-E4B,
gpt-oss-20b; seeds 0-2) and, for Qwen3-4B, full PopQA from the paper pipeline
(E1 steering vs E8 bias; seeds 0-1; same questions per seed).
Writes results/multiturn_compare.json.
"""
import glob
import gzip
import json
import pathlib
import random
import re

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root
R = HERE / "results"
RESP = {
    "qwen": re.compile(r"<tool_response>\n(.*?)\n</tool_response>", re.S),
    "gemma": re.compile(r'<\|tool_response>response:\w+\{value:<\|"\|>(.*?)<\|"\|>\}<tool_response\|>', re.S),
    "harmony": re.compile(r"<\|start\|>functions\.\w+ to=assistant<\|channel\|>commentary<\|message\|>(.*?)<\|end\|>", re.S),
}
STYLE = {"qwen3-4b": "qwen", "qwen3-8b": "qwen", "qwen3-30b": "qwen", "gemma4": "gemma", "gptoss": "harmony"}


def aliases(item):
    try:
        return [str(a).lower() for a in json.loads(item["possible_answers"]) if str(a).strip()]
    except (json.JSONDecodeError, KeyError):
        return []


def responses(style, traj):
    out = RESP[style].findall(traj)
    if style == "harmony":
        dec = []
        for r in out:
            try:
                dec.append(json.loads(r))
            except json.JSONDecodeError:
                dec.append(r)
        out = dec
    return out


def point_stats(style, items, trajs, recs):
    rows = []
    for it, t, r in zip(items, trajs, recs):
        res = responses(style, t)
        if not res:
            continue
        al = aliases(it)
        rows.append({"sufficient": any(a in res[0].lower() for a in al),
                     "again": len(res) >= 2, "correct": r["correct"]})
    return rows


def summarize(rows, n_total):
    def p(sub, key):
        return (sum(x[key] for x in sub) / len(sub)) if sub else None
    suf = [x for x in rows if x["sufficient"]]
    ins = [x for x in rows if not x["sufficient"]]
    a, b = p(suf, "again"), p(ins, "again")
    return {"call_rate": len(rows) / n_total, "n_called": len(rows), "n_sufficient": len(suf),
            "again_if_sufficient": a, "again_if_insufficient": b,
            "gap": (b - a) if a is not None and b is not None else None,
            "acc_if_sufficient": p(suf, "correct"), "acc_if_insufficient": p(ins, "correct")}


def mmagent_points(model, knob):
    pool = json.loads((HERE / "data/tail_pool.json").read_text())
    pts = {}
    for f in sorted(glob.glob(str(R / f"mmagent/{model}_search_{knob}_seed[0-9].json"))):
        d = json.loads(pathlib.Path(f).read_text())
        items = random.Random(d["seed"]).sample(pool, d["n"])
        for key, res in d["results"].items():
            tag = f"a{float(key):+.2f}" if knob == "steer" else f"b{float(key):+.2f}"
            tf = R / f"mmagent/traj/{model}_search_{knob}_seed{d['seed']}_{tag}.jsonl.gz"
            trajs = [json.loads(l)["traj"] for l in gzip.open(tf, "rt")]
            pts.setdefault(key, [[], 0])
            pts[key][0] += point_stats(STYLE[model], items, trajs, res["records"])
            pts[key][1] += len(items)
    return {k: summarize(rows, n) for k, (rows, n) in pts.items()}


def qwen4b_points(knob):
    pool = json.loads((HERE / "data/popqa_full.json").read_text())
    pts = {}
    for s in (0, 1):
        name = f"fig1_right_neutral_seed{s}_full" + ("_bias" if knob == "bias" else "")
        d = json.loads((R / f"{name}.json").read_text())
        items = random.Random(s).sample(pool, d["n"])
        for key, res in d["results"].items():
            tag = f"a{float(key):+.1f}" if knob == "steer" else f"b{float(key):.2f}"
            trajs = [json.loads(l)["traj"] for l in gzip.open(R / f"traj/{name}_{tag}.jsonl.gz", "rt")]
            pts.setdefault(key, [[], 0])
            pts[key][0] += point_stats("qwen", items, trajs, res["records"])
            pts[key][1] += len(items)
    return {k: summarize(rows, n) for k, (rows, n) in pts.items()}


def main():
    out = {}
    f = lambda v: "  -  " if v is None else f"{v:5.2f}"
    for model in ("qwen3-4b", "qwen3-8b", "qwen3-30b", "gemma4", "gptoss"):
        out[model] = {}
        print(f"\n== {model}" + ("  (full PopQA, seeds 0-1)" if model == "qwen3-4b" else "  (PopQA tail, seeds 0-2)"))
        print(f"   {'knob':5s} {'value':>8s} {'call':>5s} {'n':>5s} {'suff':>5s} | {'again|suff':>10s} "
              f"{'again|insuff':>12s} {'gap':>6s} | {'acc|suff':>8s} {'acc|insuff':>10s}")
        for knob in ("steer", "bias"):
            pts = qwen4b_points(knob) if model == "qwen3-4b" else mmagent_points(model, knob)
            out[model][knob] = pts
            for key, s in sorted(pts.items(), key=lambda kv: float(kv[0])):
                if s["n_called"] < 30:
                    continue
                print(f"   {knob:5s} {float(key):8.2f} {s['call_rate']:5.2f} {s['n_called']:5d} {s['n_sufficient']:5d} | "
                      f"{f(s['again_if_sufficient']):>10s} {f(s['again_if_insufficient']):>12s} {f(s['gap']):>6s} | "
                      f"{f(s['acc_if_sufficient']):>8s} {f(s['acc_if_insufficient']):>10s}")
    (R / "multiturn_compare.json").write_text(json.dumps(out, indent=1))
    print(f"\nsaved {R / 'multiturn_compare.json'}")


if __name__ == "__main__":
    main()
