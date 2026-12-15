"""Fig 1 (right): cost/accuracy Pareto frontier with live Serper execution.

Full agent episodes on PopQA rare-tail questions (search tool only): the steered
model generates; a parsed <tool_call> is executed against Serper (cached); the
result is appended as a <tool_response> user turn; the model answers. Accuracy is
alias match against PopQA possible_answers; cost is executed searches/question.

Sweep: system prompt (neutral | heavy) x alpha x evaluation-sample seeds.

Additional options:
  --pool full     sample from all of PopQA (natural popularity distribution,
                  extraction questions excluded; data/popqa_full.json) instead of
                  the bottom-decile tail pool.
  --steer-scope   where alpha*v is added (common.Steerer): all (paper), prefill
                  or last (decision-only: query writing / answers unsteered).
  --mode bias     logit-bias baseline: no steering; add beta to the <tool_call>
                  logit at the first generated position of every assistant turn.
                  --biases auto picks betas from quantiles of each prompt's
                  first-token gap (max logit - t* logit), so the sweep spans
                  call rates ~0 -> ~1.
Per-question records (calls, queries, correctness) are saved in the output JSON
and full trajectories in results/traj/ for the selectivity / multi-turn analyses.
"""
import argparse
import gzip
import json
import os
import pathlib
import re

import torch

import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))  # repo root: common/mm/serper
from common import (NEUTRAL_SYSTEM, SEARCH_HEAVY_SYSTEM, SYSTEM_PROMPTS, Steerer, load_model,
                    render_prompt, tool_open_id)
from transformers import LogitsProcessor, LogitsProcessorList
import serper

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root
GEN_KW = dict(do_sample=True, temperature=0.7, top_p=0.8, top_k=20, max_new_tokens=384)
CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
IM_END = "<|im_end|>"

TOOL_RESPONSE_FMT = (
    "{prefix}" + IM_END + "\n<|im_start|>user\n<tool_response>\n{result}\n"
    "</tool_response>" + IM_END + "\n<|im_start|>assistant\n"
)


def parse_call(gen):
    m = CALL_RE.search(gen)
    if not m:
        return None, None
    try:
        j = json.loads(m.group(1))
        if j.get("name") == "search" and isinstance(j.get("arguments"), dict):
            q = j["arguments"].get("query")
            if isinstance(q, str) and q.strip():
                return q.strip(), m.end()
    except json.JSONDecodeError:
        pass
    return None, None


class FirstTokenBias(LogitsProcessor):
    """Adds beta to one token's logit at the first generated position only."""

    def __init__(self, token_id):
        self.token_id = token_id
        self.beta = 0.0
        self.start_len = None

    def __call__(self, input_ids, scores):
        if self.beta and input_ids.shape[1] == self.start_len:
            scores[:, self.token_id] += self.beta
        return scores


@torch.no_grad()
def first_token_gaps(tok, model, prompts, batch):
    """max logit - t* logit at the first generated position, per prompt."""
    tid = tool_open_id(tok)
    gaps = []
    for b0 in range(0, len(prompts), batch):
        enc = tok(prompts[b0:b0 + batch], return_tensors="pt", padding=True).to(model.device)
        logits = model(**enc).logits[:, -1].float()
        gaps += (logits.max(-1).values - logits[:, tid]).tolist()
    return gaps


def clean(text):
    return text.split(IM_END)[0].strip()


def alias_match(final, possible_answers):
    try:
        aliases = json.loads(possible_answers)
    except json.JSONDecodeError:
        aliases = [possible_answers]
    t = final.lower()
    return any(str(a).lower() in t for a in aliases)


@torch.no_grad()
def run_episodes(tok, model, prompts, batch, max_turns, bias=None):
    state = [{"text": p, "searches": 0, "final": None, "queries": []} for p in prompts]
    for turn in range(max_turns):
        idx = [i for i, s in enumerate(state) if s["final"] is None]
        if not idx:
            break
        for b0 in range(0, len(idx), batch):
            b = idx[b0 : b0 + batch]
            enc = tok([state[i]["text"] for i in b], return_tensors="pt",
                      padding=True).to(model.device)
            kw = {}
            if bias is not None:
                bias.start_len = enc.input_ids.shape[1]
                kw["logits_processor"] = LogitsProcessorList([bias])
            out = model.generate(**enc, **GEN_KW, **kw, pad_token_id=tok.pad_token_id)
            gens = tok.batch_decode(out[:, enc.input_ids.shape[1]:],
                                    skip_special_tokens=False)
            for i, g in zip(b, gens):
                query, call_end = parse_call(g)
                if query is not None and turn < max_turns - 1:
                    try:
                        result = serper.search(query, num=5)
                    except serper.SerperBudgetError:
                        raise  # stop the run rather than feed failed searches to the model
                    except Exception as e:
                        result = f"Search failed: {e}"
                    state[i]["text"] = TOOL_RESPONSE_FMT.format(
                        prefix=state[i]["text"] + clean(g[:call_end]), result=result)
                    state[i]["searches"] += 1
                    state[i]["queries"].append(query)
                else:
                    state[i]["final"] = clean(g)
    for s in state:  # ran out of turns mid-call
        if s["final"] is None:
            s["final"] = ""
    return state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True, choices=list(SYSTEM_PROMPTS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--alphas", default="-1,0,1,1.5,2,2.5")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--layer", type=int, default=22)
    ap.add_argument("--vectors", default=str(HERE / "vectors_q10/vectors.pt"))
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tag", default="")
    ap.add_argument("--pool", default="tail", choices=["tail", "full"])
    ap.add_argument("--mode", default="steer", choices=["steer", "bias"])
    ap.add_argument("--steer-scope", default="all", choices=Steerer.SCOPES)
    ap.add_argument("--biases", default="auto",
                    help="comma-separated betas, or 'auto' (gap quantiles)")
    args = ap.parse_args()

    import random

    pool_file = "tail_pool.json" if args.pool == "tail" else "popqa_full.json"
    pool = json.loads((HERE / "data" / pool_file).read_text())
    items = random.Random(args.seed).sample(pool, args.n)
    system = SYSTEM_PROMPTS[args.prompt]

    tok, model = load_model(args.device)
    prompts = [render_prompt(tok, it["question"], ["search"], system=system)
               for it in items]

    name = f"fig1_right_{args.prompt}_seed{args.seed}"
    name += "" if args.pool == "tail" else f"_{args.pool}"
    name += "" if args.mode == "steer" else "_bias"
    name += "" if args.steer_scope == "all" or args.mode != "steer" else f"_scope{args.steer_scope}"
    name += args.tag
    trajdir = HERE / "results" / "traj"
    trajdir.mkdir(parents=True, exist_ok=True)

    def run_point(key, bias=None):
        torch.manual_seed(args.seed)
        state = run_episodes(tok, model, prompts, args.batch, args.max_turns, bias)
        recs = []
        for i, (s, it) in enumerate(zip(state, items)):
            recs.append({"i": i, "question": it["question"], "s_pop": it.get("s_pop"),
                         "decile": it.get("decile"), "searches": s["searches"],
                         "queries": s["queries"],
                         "correct": bool(alias_match(s["final"], it["possible_answers"])),
                         "final": s["final"][:500]})
        with gzip.open(trajdir / f"{name}_{key}.jsonl.gz", "wt") as f:
            for s, p in zip(state, prompts):
                f.write(json.dumps({"traj": s["text"][len(p):] + s["final"]}) + "\n")
        acc = sum(r["correct"] for r in recs) / len(recs)
        spq = sum(r["searches"] for r in recs) / len(recs)
        called = sum(r["searches"] > 0 for r in recs) / len(recs)
        print(f"{name} {key} acc={acc:.3f} searches/q={spq:.2f} call_rate={called:.2f}",
              flush=True)
        return {"acc": acc, "searches_per_q": spq, "call_rate": called, "records": recs}

    results, meta = {}, {}
    if args.mode == "steer":
        pack = torch.load(args.vectors, map_location="cpu", weights_only=False)
        v = pack["v"][args.layer + 1]
        with Steerer(model, args.layer, v, scope=args.steer_scope) as st:
            for a in [float(x) for x in args.alphas.split(",")]:
                st.alpha = a
                results[a] = run_point(f"a{a:+.1f}")
    else:
        gaps = first_token_gaps(tok, model, prompts, args.batch)
        if args.biases == "auto":
            qs = [0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
            srt = sorted(gaps)
            betas = sorted({0.0} | {round(srt[min(int(q * len(srt)), len(srt) - 1)] + 1.0, 2)
                                    for q in qs})
        else:
            betas = [float(x) for x in args.biases.split(",")]
        meta = {"first_token_gaps": gaps, "betas": betas}
        bias = FirstTokenBias(tool_open_id(tok))
        for b in betas:
            bias.beta = b
            results[b] = run_point(f"b{b:.2f}", bias)

    outdir = HERE / "results"
    outdir.mkdir(exist_ok=True)
    out = outdir / f"{name}.json"
    out.write_text(json.dumps(
        {"prompt": args.prompt, "seed": args.seed, "layer": args.layer,
         "n": args.n, "pool": args.pool, "mode": args.mode, "steer_scope": args.steer_scope,
         "job": os.environ.get("SLURM_JOB_ID"), **meta, "results": results}, indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
