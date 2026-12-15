"""Tool-use agent for every paper model, with three call-rate knobs.

  --model  qwen3-4b | qwen3-8b | qwen3-30b | gemma4 | gptoss   (env-mm venv)
  --env    search (PopQA, live Serper; --pool tail|full) | calc (GSM8K) | python (BBH)
  --knob   steer : add alpha * v at the model's operating layer, every position
           bias  : add beta to the call-decision token at the first generated
                   position of each assistant turn (first-position bias);
                   --values auto = {-20, 0} + first-token-gap quantiles + 1
           ban   : add beta (< 0) to the decision token at every position
           biasall: add beta (> 0) to the decision token at every position (ban's scope)
The call-decision token is <tool_call> (Qwen) or <|tool_call> (Gemma). gpt-oss
has no single call token: it writes "<|channel|>commentary to=functions.X" for a
call and "<|channel|>final" for an answer, so for gpt-oss both bias and ban act
at its routing positions (after <|channel|>: "comment"; after "commentary": " to";
after an assistant header: " to") and use explicit beta grids.

Episodes continue the raw generated text: the generation is cut at the end of a
parsed call and the tool result is appended in the model's own chat-template
format, so text written before a call ("I'll search ...") stays in context.
Per-question records and trajectories go to results/mmagent/. Searches use the
Serper budget guard (SERPER_MIN_BALANCE): a budget stop aborts the run.
"""
import argparse
import gzip
import json
import os
import pathlib
import random
import re
import sys

import torch
from transformers import LogitsProcessor, LogitsProcessorList

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))  # repo root: common/mm/serper
from mm import HARMONY_BYPASS, MMModel, MMSteerer
from common import SYSTEM_PROMPTS
import serper
from run_fig8 import exec_calculator, exec_python, is_correct

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root
OUT = HERE / "results" / "mmagent"
GEN_KW = dict(do_sample=True, temperature=0.7, top_p=0.8, top_k=20)
ENVS = {
    "search": dict(tool="search", max_new_tokens=384),
    "calc": dict(tool="calculator", data="eval_calc.json", max_new_tokens=384),
    "python": dict(tool="python", data="eval_python.json", max_new_tokens=512),
    # multi-hop QA over a local BM25 index of the HotpotQA dev paragraphs (no Serper)
    "hotpot": dict(tool="search", data="hotpot_dev.json", max_new_tokens=384, max_turns=6),
}
QWEN_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
GEMMA_CALL = re.compile(r"<\|tool_call>call:(\w+)\{(.*?)\}<tool_call\|>", re.S)
GEMMA_ARG = re.compile(r'(\w+):(?:<\|"\|>(.*?)<\|"\|>|([^,}]+))', re.S)
HARMONY_CALL = re.compile(r"to=functions\.(\w+).*?<\|message\|>(.*?)<\|call\|>", re.S)
HARMONY_FINAL = re.compile(r"<\|channel\|>final<\|message\|>(.*?)(?:<\|return\|>|<\|end\|>|$)", re.S)
CALL_MARKERS = {"qwen": "<tool_call>", "gemma": "<|tool_call>", "harmony": "to=functions."}
CALL_START = {"qwen": re.compile(r"\s*<tool_call>"), "gemma": re.compile(r"\s*<\|tool_call>"),
              "harmony": re.compile(r"\s*(<\|channel\|>commentary\s+)?to=")}  # call with no text before it


def exec_search(args_):
    query = str(args_.get("query", "")).strip()
    if not query:  # over-steered calls can carry an empty query; Serper rejects it (HTTP 400)
        return "No results."
    return serper.search(query, num=5)  # budget stop propagates


EXEC = {"search": exec_search, "calculator": exec_calculator, "python": exec_python}


class DecisionBias(LogitsProcessor):
    """beta on the call-decision token: first generated position, every position,
    or (gpt-oss) every routing position given by `route` = {(prev tokens): token}."""

    def __init__(self, token_id, scope, route=None):
        self.token_id, self.scope, self.route = token_id, scope, route or {}
        self.beta, self.start_len = 0.0, None

    def __call__(self, input_ids, scores):
        if not self.beta:
            return scores
        if self.scope == "first":
            if input_ids.shape[1] == self.start_len:
                scores[:, self.token_id] += self.beta
        elif self.scope == "all":
            scores[:, self.token_id] += self.beta
        else:  # route: gpt-oss routing positions
            for prev, tok in self.route.items():
                rows = (input_ids[:, -len(prev):] == torch.tensor(prev, device=input_ids.device)).all(-1)
                scores[rows, tok] += self.beta
        return scores


class Agent:
    def __init__(self, mm):
        self.mm, self.tok, self.style = mm, mm.tok, mm.style
        self.decision_id = mm.tid_to if self.style == "harmony" else mm.tstar
        self.route = None
        if self.style == "harmony":
            enc = lambda x: self.tok.encode(x, add_special_tokens=False)
            channel = self.tok.convert_tokens_to_ids("<|channel|>")
            comment, ary = enc("commentary")
            self.route = {(channel,): comment, (comment, ary): mm.tid_to,
                          (enc("assistant")[0],): mm.tid_to}
        self.exec = dict(EXEC)
        self.think = "<think>\n\n</think>\n\n" if mm.template_kwargs.get("enable_thinking") is False else ""

    def parse(self, gen, tool):
        """(args dict | None, end index of the call, malformed flag)."""
        if self.style == "qwen":
            m = QWEN_CALL.search(gen)
            if m:
                try:
                    j = json.loads(m.group(1))
                    if j.get("name") == tool and isinstance(j.get("arguments"), dict):
                        return j["arguments"], m.end(), False
                except json.JSONDecodeError:
                    pass
        elif self.style == "gemma":
            m = GEMMA_CALL.search(gen)
            if m and m.group(1) == tool:
                args_ = {k: (a if a or not b else b.strip()) for k, a, b in GEMMA_ARG.findall(m.group(2))}
                return args_, m.end(), False
        else:
            m = HARMONY_CALL.search(gen)
            if m and m.group(1) == tool:
                try:
                    j = json.loads(m.group(2))
                    if isinstance(j, dict):
                        return j, m.end(), False
                except json.JSONDecodeError:
                    pass
        return None, None, CALL_MARKERS[self.style] in gen

    def response(self, tool, result):
        """Text appended after a call, copied from each chat template's rendering."""
        if self.style == "qwen":
            return ("<|im_end|>\n<|im_start|>user\n<tool_response>\n" + result +
                    "\n</tool_response><|im_end|>\n<|im_start|>assistant\n" + self.think)
        if self.style == "gemma":
            return ('<|tool_response>response:' + tool + '{value:<|"|>' + result +
                    '<|"|>}<tool_response|>')
        return ("<|start|>functions." + tool + " to=assistant<|channel|>commentary<|message|>" +
                json.dumps(result) + "<|end|><|start|>assistant" + HARMONY_BYPASS)

    def final(self, gen):
        if self.style == "qwen":
            return gen.split("<|im_end|>")[0].strip()
        if self.style == "gemma":
            return gen.split("<turn|>")[0].strip()
        m = HARMONY_FINAL.search(gen)
        return (m.group(1) if m else re.sub(r"<\|[^|]*\|>", " ", gen)).strip()

    @torch.no_grad()
    def gaps(self, prompts, batch):
        out = []
        for b0 in range(0, len(prompts), batch):
            enc = self.tok(prompts[b0:b0 + batch], return_tensors="pt", padding=True,
                           add_special_tokens=False).to(self.mm.model.device)
            lg = self.mm.model(**enc).logits[:, -1].float()
            out += (lg.max(-1).values - lg[:, self.decision_id]).tolist()
        return out

    @torch.no_grad()
    def episodes(self, prompts, tool, batch, max_new_tokens, seed, bias=None, max_turns=4):
        torch.manual_seed(seed)
        st = [{"text": p, "calls": 0, "final": None, "malformed": False,
               "first_call_at_start": None, "args": []} for p in prompts]
        for turn in range(max_turns):
            idx = [i for i, s in enumerate(st) if s["final"] is None]
            for b0 in range(0, len(idx), batch):
                b = idx[b0:b0 + batch]
                enc = self.tok([st[i]["text"] for i in b], return_tensors="pt", padding=True,
                               add_special_tokens=False).to(self.mm.model.device)
                kw = dict(GEN_KW, max_new_tokens=max_new_tokens, pad_token_id=self.tok.pad_token_id)
                if bias is not None:
                    bias.start_len = enc.input_ids.shape[1]
                    kw["logits_processor"] = LogitsProcessorList([bias])
                out = self.mm.model.generate(**enc, **kw)
                gens = self.tok.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=False)
                for i, g in zip(b, gens):
                    g = g.replace(self.tok.pad_token, "")
                    args_, end, malformed = self.parse(g, tool)
                    st[i]["malformed"] |= malformed
                    if args_ is not None and turn < max_turns - 1:
                        if st[i]["first_call_at_start"] is None:
                            st[i]["first_call_at_start"] = bool(CALL_START[self.style].match(g))
                        result = self.exec[tool](args_)
                        st[i]["text"] += g[:end] + self.response(tool, str(result))
                        st[i]["calls"] += 1
                        st[i]["args"].append(args_)
                    else:
                        st[i]["final"] = self.final(g)
                        st[i]["text"] += g
        for s in st:
            s["final"] = s["final"] or ""
        return st


def hotpot_correct(item, final):
    norm = lambda x: " ".join(re.sub(r"\b(a|an|the)\b", " ", re.sub(r"[^a-z0-9 ]", " ", x.lower())).split())
    return norm(item["answer"]) in norm(final)


def load_items(env, pool, n, seed):
    if env == "hotpot":
        return random.Random(seed).sample(json.loads((HERE / "data" / ENVS[env]["data"]).read_text()), n)
    if env == "search":
        name = "tail_pool.json" if pool == "tail" else "popqa_full.json"
        return random.Random(seed).sample(json.loads((HERE / "data" / name).read_text()), n)
    return json.loads((HERE / "data" / ENVS[env]["data"]).read_text())[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--env", required=True, choices=list(ENVS))
    ap.add_argument("--pool", default="tail", choices=["tail", "full"])
    ap.add_argument("--knob", required=True, choices=["steer", "bias", "ban", "biasall"],
                    help="biasall: positive beta on the decision token at every position (same scope as ban)")
    ap.add_argument("--values", default=None, help="alphas/betas, comma-separated (bias: auto)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--tag", default="")
    ap.add_argument("--system", default="neutral",
                    help="system prompt name(s) from common.SYSTEM_PROMPTS, comma-separated; "
                         "each non-neutral one is a separate run named _sys<name> (one model load)")
    args = ap.parse_args()
    mm = None
    for sysname in args.system.split(","):
        mm = run(args, sysname, mm)


def run(args, sysname, mm=None):

    defaults = {"steer": "-2,-1,-0.5,0,0.5,1,1.5,2", "bias": "auto", "ban": "0,-1,-2,-4,-8,-16,-100",
                "biasall": "0,0.5,1,2,3,4,6"}
    values = args.values or defaults[args.knob]
    mm = mm or MMModel(args.model)
    if mm.style == "harmony" and values == "auto":  # no single first-token decision to calibrate
        values = "-20,0,1,2,3,4,6,8,12"
    agent = Agent(mm)
    if args.env == "hotpot":
        import local_search
        agent.exec["search"] = lambda a: local_search.search(str(a.get("query", "")).strip() or "none")
    cfg = ENVS[args.env]
    items = load_items(args.env, args.pool, args.n, args.seed)
    prompts = [mm.render(it["question"], [cfg["tool"]], system=SYSTEM_PROMPTS[sysname]) for it in items]
    env_name = "search_full" if args.env == "search" and args.pool == "full" else args.env
    name = f"{args.model}_{env_name}_{args.knob}_seed{args.seed}{'' if sysname == 'neutral' else '_sys' + sysname}{args.tag}"
    (OUT / "traj").mkdir(parents=True, exist_ok=True)
    print(f"[{name}] style={mm.style} layers={mm.n_layers} decision_id={agent.decision_id}", flush=True)

    def run_point(key, bias=None):
        st = agent.episodes(prompts, cfg["tool"], args.batch, cfg["max_new_tokens"], args.seed, bias,
                            max_turns=cfg.get("max_turns", 4))
        score = (lambda it, f: hotpot_correct(it, f)) if args.env == "hotpot" else (lambda it, f: is_correct(args.env, it, f))
        recs = [{"i": i, "calls": s["calls"], "correct": bool(score(it, s["final"])), "type": it.get("type"),
                 "malformed": s["malformed"], "first_call_at_start": s["first_call_at_start"],
                 "decile": it.get("decile"), "s_pop": it.get("s_pop"), "final": s["final"][:400],
                 "args": s["args"]} for i, (it, s) in enumerate(zip(items, st))]
        with gzip.open(OUT / "traj" / f"{name}_{key}.jsonl.gz", "wt") as f:
            for s, p in zip(st, prompts):
                f.write(json.dumps({"traj": s["text"][len(p):]}) + "\n")
        n = len(recs)
        res = {"acc": sum(r["correct"] for r in recs) / n,
               "calls_per_q": sum(r["calls"] for r in recs) / n,
               "call_rate": sum(r["calls"] > 0 for r in recs) / n,
               "malformed_rate": sum(r["malformed"] for r in recs) / n, "records": recs}
        print(f"[{name}] {key} acc={res['acc']:.3f} calls/q={res['calls_per_q']:.2f} "
              f"call_rate={res['call_rate']:.2f} malformed={res['malformed_rate']:.2f}", flush=True)
        return res

    results, meta = {}, {"layer": None}
    prev = OUT / f"{name}.json"
    if prev.exists():  # resume: keep finished operating points of an interrupted run
        old_run = json.loads(prev.read_text())
        if old_run.get("partial"):
            results = {float(k): v for k, v in old_run["results"].items()}
            meta.update({k: old_run[k] for k in ("layer", "betas", "scope", "first_token_gaps") if k in old_run})
            print(f"[{name}] resuming: {len(results)} points already done", flush=True)

    def save(partial):
        (OUT / f"{name}.json").write_text(json.dumps(
            {"model": args.model, "env": args.env, "pool": args.pool, "knob": args.knob, "seed": args.seed,
             "n": len(items), "job": os.environ.get("SLURM_JOB_ID"), "partial": partial, **meta,
             "results": results}, indent=1))
    if args.knob == "steer":
        layer = json.loads((HERE / f"results/mm_{args.model}.json").read_text())["layer"]
        v = torch.load(HERE / f"results/mm_{args.model}_vectors.pt", map_location="cpu",
                       weights_only=False)["v"][layer + 1]
        meta["layer"] = layer
        with MMSteerer(mm, layer, v) as stz:
            for a in [float(x) for x in values.split(",")]:
                if a in results:
                    continue
                stz.alpha = a
                results[a] = run_point(f"a{a:+.2f}")
                save(partial=True)
    else:
        scope = "route" if mm.style == "harmony" else ("first" if args.knob == "bias" else "all")
        bias = DecisionBias(agent.decision_id, scope, agent.route)
        if values == "auto" and "betas" in meta:  # resumed run: reuse the calibrated grid
            betas = meta["betas"]
        elif values == "auto":
            gaps = sorted(agent.gaps(prompts, args.batch))
            meta["first_token_gaps"] = gaps
            betas = sorted({-20.0, 0.0} | {round(gaps[min(int(q * len(gaps)), len(gaps) - 1)] + 1.0, 2)
                                          for q in (0.1, 0.3, 0.5, 0.7, 0.9, 1.0)})
        else:
            betas = [float(x) for x in values.split(",")]
        meta.update(scope=scope, betas=betas)
        for b in betas:
            if b in results:
                continue
            bias.beta = b
            results[b] = run_point(f"b{b:+.2f}", bias)
            save(partial=True)

    save(partial=False)
    print(f"saved {OUT / name}.json", flush=True)
    return mm


if __name__ == "__main__":
    main()
