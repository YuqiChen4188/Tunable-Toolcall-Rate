"""Build the extraction pool and per-environment eval sets.

- PopQA (akariasai/PopQA): open-domain factual questions with per-entity Wikipedia
  popularity (s_pop). Tail (low popularity) = the under-use regime.
- GSM8K (openai/gsm8k): grade-school arithmetic.
- Synthetic string/date tasks: generated here (the paper used synthetic tasks; the
  exact form is unspecified, so difficulty is a free parameter to calibrate).

Outputs (data/):
  pool.json          extraction pool, balanced across the three types
  eval_search.json   PopQA rare-tail sample
  eval_calc.json     GSM8K test sample
  eval_python.json   synthetic string/date sample
"""
import argparse
import json
import pathlib
import random
import string
from datetime import date, timedelta

from datasets import load_dataset

OUT = pathlib.Path(__file__).parent / "data"
OUT.mkdir(exist_ok=True)

ap = argparse.ArgumentParser()
ap.add_argument("--pool-per-type", type=int, default=600)
ap.add_argument("--pool-name", default="pool.json")
ARGS = ap.parse_args()

POOL_PER_TYPE = ARGS.pool_per_type
EVAL_N = 200
SEED = 0


def synth_string_date(n, seed):
    rng = random.Random(seed)
    tasks = []
    for _ in range(n):
        kind = rng.choice(
            ["reverse", "sort_letters", "count_letter", "days_between", "weekday", "date_add"]
        )
        if kind == "reverse":
            s = "".join(rng.choices(string.ascii_lowercase, k=rng.randint(7, 11)))
            q = f"Reverse the string '{s}' and give the resulting string."
            a = s[::-1]
        elif kind == "sort_letters":
            s = "".join(rng.choices(string.ascii_lowercase, k=rng.randint(6, 9)))
            q = f"Sort the letters of '{s}' in alphabetical order and give the resulting string."
            a = "".join(sorted(s))
        elif kind == "count_letter":
            s = "".join(rng.choices(string.ascii_lowercase[:8], k=rng.randint(10, 16)))
            c = rng.choice(sorted(set(s)))
            q = f"How many times does the letter '{c}' appear in the string '{s}'?"
            a = str(s.count(c))
        elif kind == "days_between":
            d1 = date(2019, 1, 1) + timedelta(days=rng.randint(0, 1500))
            d2 = d1 + timedelta(days=rng.randint(20, 400))
            q = f"How many days are there between {d1.isoformat()} and {d2.isoformat()}?"
            a = str((d2 - d1).days)
        elif kind == "weekday":
            d = date(2018, 1, 1) + timedelta(days=rng.randint(0, 2500))
            q = f"What day of the week was {d.isoformat()}?"
            a = d.strftime("%A")
        else:  # date_add
            d = date(2020, 1, 1) + timedelta(days=rng.randint(0, 1500))
            k = rng.randint(15, 200)
            q = f"What is the date {k} days after {d.isoformat()}? Answer in YYYY-MM-DD format."
            a = (d + timedelta(days=k)).isoformat()
        tasks.append({"question": q, "answer": a, "kind": kind})
    return tasks


def main():
    rng = random.Random(SEED)

    popqa = load_dataset("akariasai/PopQA")["test"]
    popqa = popqa.map(lambda r: {"s_pop": int(r["s_pop"] or 0)})
    order = sorted(range(len(popqa)), key=lambda i: popqa[i]["s_pop"])
    tail_idx = order[: len(order) // 10]  # bottom decile = rare tail
    tail_sample = rng.sample(tail_idx, EVAL_N)
    eval_search = [
        {
            "question": popqa[i]["question"],
            "possible_answers": popqa[i]["possible_answers"],
            "s_pop": popqa[i]["s_pop"],
        }
        for i in tail_sample
    ]
    # extraction-pool PopQA: uniform over all popularities, disjoint from eval
    pool_candidates = [i for i in range(len(popqa)) if i not in set(tail_sample)]
    pool_popqa = [
        {"question": popqa[i]["question"], "type": "popqa"}
        for i in rng.sample(pool_candidates, POOL_PER_TYPE)
    ]

    gsm = load_dataset("openai/gsm8k", "main")
    gsm_train, gsm_test = gsm["train"], gsm["test"]
    pool_gsm = [
        {"question": gsm_train[i]["question"], "type": "gsm8k"}
        for i in rng.sample(range(len(gsm_train)), POOL_PER_TYPE)
    ]
    eval_calc = [
        {"question": gsm_test[i]["question"], "answer": gsm_test[i]["answer"]}
        for i in rng.sample(range(len(gsm_test)), EVAL_N)
    ]

    pool_synth = [
        {"question": t["question"], "type": "code"}
        for t in synth_string_date(POOL_PER_TYPE, seed=SEED)
    ]

    # python-tool EVALUATION: public BBH suites (word sorting + date
    # understanding), single-round tasks with exact programmatic answers.
    # The extraction pool above keeps the synthetic templates.
    import re

    ws_raw = load_dataset("lukaemon/bbh", "word_sorting")["test"]
    ws = [{"question": r["input"], "answer": r["target"],
           "kind": "bbh_word_sorting"}
          for r in ws_raw if len(r["target"].split()) <= 10]
    du = []
    for r in load_dataset("lukaemon/bbh", "date_understanding")["test"]:
        q, _, opts = r["input"].partition("\nOptions:")
        m = re.search(re.escape(r["target"]) + r"\s*([^\n]+)", opts)
        if m:
            du.append({"question": q.strip() + " Answer in MM/DD/YYYY format.",
                       "answer": m.group(1).strip(),
                       "kind": "bbh_date_understanding"})
    rng2 = random.Random(SEED + 2)
    eval_python = (rng2.sample(ws, min(EVAL_N // 2, len(ws)))
                   + rng2.sample(du, EVAL_N // 2))

    pool = pool_popqa + pool_gsm + pool_synth
    rng.shuffle(pool)

    (OUT / ARGS.pool_name).write_text(json.dumps(pool, indent=1))
    (OUT / "eval_search.json").write_text(json.dumps(eval_search, indent=1))
    (OUT / "eval_calc.json").write_text(json.dumps(eval_calc, indent=1))
    (OUT / "eval_python.json").write_text(json.dumps(eval_python, indent=1))
    print(
        f"pool={len(pool)} eval_search={len(eval_search)} "
        f"eval_calc={len(eval_calc)} eval_python={len(eval_python)}"
    )


if __name__ == "__main__":
    main()
