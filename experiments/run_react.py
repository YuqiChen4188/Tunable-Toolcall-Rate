"""Steering a plain-text ReAct agent.

No native tool interface: the chat template gets no `tools`, and the system prompt
asks for a text protocol
    Action: <tool>[<argument>]      -> the harness appends "Observation: <result>"
    Final Answer: <answer>
so no tool-call special token is involved anywhere. The steering vector is the one
extracted from native tool-call prompts (results/mm_<model>_vectors.pt, same layer),
used unchanged. For comparison, the logit-bias knobs are re-targeted to this format
by hand: they act on the first token of "Action" (first generated position of each
segment: bias; every position: ban). Episodes continue the raw assistant text
(max 4 segments); a call counts when "Action: <offered tool>[...]" parses.
  --env calc (GSM8K, calculator) | search (rare-tail PopQA, live Serper) | hotpot (local BM25)
Writes results/react/<model>_<env>_<knob>_seed<s>.json (same record layout as
run_mm_agent.py). Qwen / Gemma only (gpt-oss needs its harmony channels).
"""
import argparse
import gzip
import json
import os
import pathlib
import re
import sys

import torch
from transformers import LogitsProcessor, LogitsProcessorList

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))  # repo root
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import TOOLS
from mm import MMModel, MMSteerer
from run_fig8 import exec_calculator, is_correct
from run_mm_agent import GEN_KW, Agent, exec_search, hotpot_correct, load_items

HERE = pathlib.Path(__file__).resolve().parent.parent
OUT = HERE / "results" / "react"
ENVS = {"calc": dict(tool="calculator", arg="expression", data_env="calc"),
        "search": dict(tool="search", arg="query", data_env="search"),
        "hotpot": dict(tool="search", arg="query", data_env="hotpot")}
SYSTEM = (
    "You are a helpful assistant. You may use the tool below when it is helpful for answering "
    "the user's question, but you are not required to use it.\n\n"
    "Available tool:\n- {tool}[<{arg}>]: {desc}\n\n"
    "To use the tool, write a line of the form\nAction: {tool}[<{arg}>]\nand then stop. The result "
    "will be returned to you on a line starting with \"Observation:\". You may use the tool several "
    "times. When you can answer (with or without the tool), write your answer after \"Final Answer:\"."
)
ACTION = re.compile(r"Action:\s*(\w+)\s*\[(.*?)\]", re.S)


class TokenBias(LogitsProcessor):
    def __init__(self, ids, scope):
        self.ids, self.scope, self.beta, self.start_len = list(ids), scope, 0.0, None

    def __call__(self, input_ids, scores):
        if self.beta and (self.scope == "all" or input_ids.shape[1] == self.start_len):
            scores[:, self.ids] += self.beta
        return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["qwen3-4b", "qwen3-8b", "qwen3-30b", "gemma4"])
    ap.add_argument("--env", required=True, choices=list(ENVS))
    ap.add_argument("--knob", required=True, choices=["steer", "bias", "ban"])
    ap.add_argument("--values", default=None)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-turns", type=int, default=4)
    args = ap.parse_args()

    mm = MMModel(args.model)
    tok = mm.tok
    agent = Agent(mm)  # for final-answer cleanup of the template's end markers
    cfg = ENVS[args.env]
    system = SYSTEM.format(tool=cfg["tool"], arg=cfg["arg"], desc=TOOLS[cfg["tool"]]["function"]["description"])
    if args.env == "hotpot":
        import local_search
        run_tool = lambda a: local_search.search(a.strip() or "none")
    elif args.env == "search":
        run_tool = lambda a: exec_search({"query": a})
    else:
        run_tool = lambda a: exec_calculator({"expression": a})
    action_ids = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ("Action", " Action", "\nAction")} -
                        {tok.encode("\n", add_special_tokens=False)[0]})
    print(f"[react {args.model} {args.env} {args.knob}] action token ids {action_ids} "
          f"{[tok.decode([i]) for i in action_ids]}", flush=True)

    def render(q):
        p = tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": q}],
                                    add_generation_prompt=True, tokenize=False, **mm.template_kwargs)
        return p + agent.think

    def final_of(g):
        g = agent.final(g)
        return g.split("Final Answer:")[-1].strip() if "Final Answer:" in g else g

    @torch.no_grad()
    def episodes(prompts, seed, bias=None):
        torch.manual_seed(seed)
        st = [{"text": p, "calls": 0, "final": None, "malformed": False, "first_call_at_start": None, "args": []}
              for p in prompts]
        for turn in range(args.max_turns):
            idx = [i for i, s in enumerate(st) if s["final"] is None]
            for b0 in range(0, len(idx), args.batch):
                b = idx[b0:b0 + args.batch]
                enc = tok([st[i]["text"] for i in b], return_tensors="pt", padding=True,
                          add_special_tokens=False).to(mm.model.device)
                kw = dict(GEN_KW, max_new_tokens=384, pad_token_id=tok.pad_token_id,
                          stop_strings=["Observation:"], tokenizer=tok)
                if bias is not None:
                    bias.start_len = enc.input_ids.shape[1]
                    kw["logits_processor"] = LogitsProcessorList([bias])
                out = mm.model.generate(**enc, **kw)
                gens = tok.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=False)
                for i, g in zip(b, gens):
                    g = g.replace(tok.pad_token, "")
                    m = ACTION.search(g)
                    if m and m.group(1) != cfg["tool"]:
                        st[i]["malformed"] = True
                        m = None
                    if m is None and "Action:" in g.split("Final Answer:")[0]:
                        st[i]["malformed"] = True
                    if m and turn < args.max_turns - 1:
                        if st[i]["first_call_at_start"] is None:
                            st[i]["first_call_at_start"] = bool(re.match(r"\s*Action:", g))
                        result = str(run_tool(m.group(2)))
                        st[i]["text"] += g[:m.end()] + "\nObservation: " + result + "\n"
                        st[i]["calls"] += 1
                        st[i]["args"].append(m.group(2))
                    else:
                        st[i]["final"] = final_of(g)
                        st[i]["text"] += g
        for s in st:
            s["final"] = s["final"] or ""
        return st

    @torch.no_grad()
    def gaps(prompts):
        out = []
        for b0 in range(0, len(prompts), args.batch):
            enc = tok(prompts[b0:b0 + args.batch], return_tensors="pt", padding=True,
                      add_special_tokens=False).to(mm.model.device)
            lg = mm.model(**enc).logits[:, -1].float()
            out += (lg.max(-1).values - lg[:, action_ids].max(-1).values).tolist()
        return out

    layer = json.loads((HERE / f"results/mm_{args.model}.json").read_text())["layer"]
    v = torch.load(HERE / f"results/mm_{args.model}_vectors.pt", map_location="cpu", weights_only=False)["v"][layer + 1]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "traj").mkdir(exist_ok=True)
    defaults = {"steer": "-2,-1,-0.5,0,0.5,1,1.5,2", "bias": "auto", "ban": "0,-1,-2,-4,-8,-16,-100"}
    values = args.values or defaults[args.knob]
    for seed in [int(s) for s in args.seeds.split(",")]:
        items = load_items(cfg["data_env"], "tail", args.n, seed)
        prompts = [render(it["question"]) for it in items]
        name = f"{args.model}_{args.env}_{args.knob}_seed{seed}"
        f_out = OUT / f"{name}.json"
        prev = json.loads(f_out.read_text()) if f_out.exists() else {}
        if prev and not prev.get("partial"):
            print(f"[{name}] done already", flush=True)
            continue
        results = {float(k): r for k, r in prev.get("results", {}).items()}
        meta = {"layer": layer, "action_ids": action_ids}

        def save(partial):
            f_out.write_text(json.dumps({"model": args.model, "env": args.env, "knob": args.knob, "seed": seed,
                                         "n": len(items), "format": "react", "job": os.environ.get("SLURM_JOB_ID"),
                                         "partial": partial, **meta, "results": results}, indent=1))

        def run_point(key, bias=None):
            st = episodes(prompts, seed, bias)
            score = (lambda it, f: hotpot_correct(it, f)) if args.env == "hotpot" else \
                (lambda it, f: is_correct(cfg["data_env"], it, f))
            recs = [{"i": i, "calls": s["calls"], "correct": bool(score(it, s["final"])), "malformed": s["malformed"],
                     "first_call_at_start": s["first_call_at_start"], "decile": it.get("decile"),
                     "type": it.get("type"), "final": s["final"][:400], "args": s["args"]}
                    for i, (it, s) in enumerate(zip(items, st))]
            with gzip.open(OUT / "traj" / f"{name}_{key}.jsonl.gz", "wt") as f:
                for s, p in zip(st, prompts):
                    f.write(json.dumps({"traj": s["text"][len(p):]}) + "\n")
            n = len(recs)
            res = {"acc": sum(r["correct"] for r in recs) / n, "calls_per_q": sum(r["calls"] for r in recs) / n,
                   "call_rate": sum(r["calls"] > 0 for r in recs) / n,
                   "malformed_rate": sum(r["malformed"] for r in recs) / n, "records": recs}
            print(f"[{name}] {key} acc={res['acc']:.3f} calls/q={res['calls_per_q']:.2f} "
                  f"call_rate={res['call_rate']:.2f} malformed={res['malformed_rate']:.2f}", flush=True)
            return res

        if args.knob == "steer":
            with MMSteerer(mm, layer, v) as stz:
                for a in [float(x) for x in values.split(",")]:
                    if a in results:
                        continue
                    stz.alpha = a
                    results[a] = run_point(f"a{a:+.2f}")
                    save(True)
        else:
            bias = TokenBias(action_ids, "first" if args.knob == "bias" else "all")
            if values == "auto":
                g = sorted(gaps(prompts))
                betas = sorted({-20.0, 0.0} | {round(g[min(int(q * len(g)), len(g) - 1)] + 1.0, 2)
                                              for q in (0.1, 0.3, 0.5, 0.7, 0.9, 1.0)})
            else:
                betas = [float(x) for x in values.split(",")]
            meta["betas"] = betas
            for b in betas:
                if b in results:
                    continue
                bias.beta = b
                results[b] = run_point(f"b{b:+.2f}", bias)
                save(True)
        save(False)
        print(f"saved {f_out}", flush=True)


if __name__ == "__main__":
    main()
