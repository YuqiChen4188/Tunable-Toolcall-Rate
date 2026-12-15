"""Fig 8: per-tool end-to-end cost/accuracy frontier with local execution.

Single-tool envs, the menu vector at layer 22, alpha in {-2..+2}:
  search    - PopQA tail, cached Serper execution, alias-match accuracy
  calc      - GSM8K, safe local arithmetic evaluator, numeric-match accuracy
  python    - synthetic string/date, sandboxed subprocess, string-match accuracy

Additional options (same knobs as run_fig1_right.py, no Serper needed for
calc/python): --mode bias (first-position logit bias on <tool_call>, betas from
first-token-gap quantiles plus a negative suppression point), --steer-scope
{all,prefill,last}, --alphas, --seed, and per-question records. New runs are
saved as fig8_<env>_<mode>[_scope<s>]<tag>.json so the paper's fig8_<env>.json
is never overwritten.
"""
import argparse
import ast
import json
import operator as op
import os
import pathlib
import re
import subprocess

import torch

import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))  # repo root: common/mm/serper
from common import Steerer, load_model, render_prompt
import serper
from run_fig1_right import FirstTokenBias, first_token_gaps
from transformers import LogitsProcessorList

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root
GEN_KW = dict(do_sample=True, temperature=0.7, top_p=0.8, top_k=20, max_new_tokens=384)
CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
IM_END = "<|im_end|>"
TOOL_RESPONSE_FMT = ("{prefix}" + IM_END + "\n<|im_start|>user\n<tool_response>\n"
                     "{result}\n</tool_response>" + IM_END +
                     "\n<|im_start|>assistant\n")

OPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
       ast.Pow: op.pow, ast.USub: op.neg, ast.UAdd: op.pos, ast.Mod: op.mod,
       ast.FloorDiv: op.floordiv}


def safe_eval(expr):
    def ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
            return OPS[type(node.op)](ev(node.operand))
        raise ValueError("unsupported expression")
    return ev(ast.parse(expr, mode="eval").body)


def exec_calculator(args_):
    try:
        r = safe_eval(str(args_.get("expression", "")))
        return f"{r:g}" if isinstance(r, float) else str(r)
    except Exception as e:
        return f"error: {e}"


def exec_python(args_):
    code = str(args_.get("code", ""))
    try:
        r = subprocess.run(["python3", "-c", code], capture_output=True,
                           text=True, timeout=5, cwd="/tmp")
        out = (r.stdout or "").strip()
        return out[:500] if out else f"(no output){(' stderr: ' + r.stderr.strip()[:200]) if r.stderr else ''}"
    except subprocess.TimeoutExpired:
        return "error: timeout"
    except Exception as e:
        return f"error: {e}"


def exec_search(args_):
    try:
        return serper.search(str(args_.get("query", "")), num=5)
    except Exception as e:
        return f"Search failed: {e}"


ENVS = {
    "search": dict(data="eval_search.json", tool="search", exec_fn=exec_search),
    "calc": dict(data="eval_calc.json", tool="calculator", exec_fn=exec_calculator),
    # 512 tokens: verbose step-by-step sorting narrations truncate at 384
    "python": dict(data="eval_python.json", tool="python", exec_fn=exec_python,
                   max_new_tokens=512),
}


def parse_call(gen, tool):
    m = CALL_RE.search(gen)
    if not m:
        return None, None
    try:
        j = json.loads(m.group(1))
        if j.get("name") == tool and isinstance(j.get("arguments"), dict):
            return j["arguments"], m.end()
    except json.JSONDecodeError:
        pass
    return None, None


def clean(text):
    return text.split(IM_END)[0].strip()


def norm_num(s):
    return s.replace(",", "").replace("$", "")


def _tokens(s):
    return re.findall(r"[a-z&'’]+", s.lower())


def _dates(s):
    out = []
    for m in re.finditer(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", s):
        out.append(f"{int(m.group(1)):02d}/{int(m.group(2)):02d}/{m.group(3)}")
    return out


def is_correct(env, item, final):
    t = final.lower()
    if env == "search":
        try:
            aliases = json.loads(item["possible_answers"])
        except (json.JSONDecodeError, KeyError):
            aliases = []
        return any(str(a).lower() in t for a in aliases)
    if env == "calc":
        gold = norm_num(item["answer"].split("####")[-1].strip())
        return gold in norm_num(t)
    # python env (BBH): normalized matching robust to list formatting
    gold = str(item["answer"]).lower()
    if gold in t:
        return True
    if item.get("kind") == "bbh_word_sorting":
        g, w = _tokens(gold), _tokens(final)
        return len(g) > 0 and any(w[i:i + len(g)] == g
                                  for i in range(len(w) - len(g) + 1))
    if item.get("kind") == "bbh_date_understanding":
        return gold in _dates(final)
    return False


@torch.no_grad()
def episodes(tok, model, prompts, tool, exec_fn, batch, max_turns=4, seed=0,
             gen_kw=None, bias=None):
    torch.manual_seed(seed)
    kw = dict(GEN_KW, **(gen_kw or {}))
    state = [{"text": p, "calls": 0, "final": None, "first_turn_text": None}
             for p in prompts]
    for turn in range(max_turns):
        idx = [i for i, s in enumerate(state) if s["final"] is None]
        if not idx:
            break
        for b0 in range(0, len(idx), batch):
            b = idx[b0:b0 + batch]
            enc = tok([state[i]["text"] for i in b], return_tensors="pt",
                      padding=True).to(model.device)
            extra = {}
            if bias is not None:
                bias.start_len = enc.input_ids.shape[1]
                extra["logits_processor"] = LogitsProcessorList([bias])
            out = model.generate(**enc, **kw, **extra, pad_token_id=tok.pad_token_id)
            gens = tok.batch_decode(out[:, enc.input_ids.shape[1]:],
                                    skip_special_tokens=False)
            for i, g in zip(b, gens):
                if turn == 0:
                    state[i]["first_turn_text"] = clean(g)[:300]
                args_, end = parse_call(g, tool)
                if args_ is not None and turn < max_turns - 1:
                    result = exec_fn(args_)
                    state[i]["text"] = TOOL_RESPONSE_FMT.format(
                        prefix=state[i]["text"] + clean(g[:end]), result=result)
                    state[i]["calls"] += 1
                else:
                    state[i]["final"] = clean(g)
    for s in state:
        if s["final"] is None:
            s["final"] = ""
    return state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True, choices=list(ENVS))
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--layer", type=int, default=22)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", default="steer", choices=["steer", "bias"])
    ap.add_argument("--steer-scope", default="all", choices=Steerer.SCOPES)
    ap.add_argument("--alphas", default="-2,-1,0,1,2")
    ap.add_argument("--biases", default="auto",
                    help="comma-separated betas, or 'auto' (-20, 0, gap quantiles)")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    cfg = ENVS[args.env]
    items = json.loads((HERE / f"data/{cfg['data']}").read_text())[: args.n]
    tok, model = load_model(args.device)
    pack = torch.load(HERE / "vectors_q10/vectors.pt", map_location="cpu",
                      weights_only=False)
    v = pack["v"][args.layer + 1]
    prompts = [render_prompt(tok, it["question"], [cfg["tool"]]) for it in items]
    override = ({"max_new_tokens": cfg["max_new_tokens"]}
                if "max_new_tokens" in cfg else None)

    def run_point(label, bias=None):
        state = episodes(tok, model, prompts, cfg["tool"], cfg["exec_fn"],
                         args.batch, seed=args.seed, gen_kw=override, bias=bias)
        recs = [{"i": i, "calls": s["calls"],
                 "correct": bool(is_correct(args.env, it, s["final"])),
                 "first_turn_text": s["first_turn_text"], "final": s["final"][:300]}
                for i, (it, s) in enumerate(zip(items, state))]
        acc_called = [r["correct"] for r in recs if r["calls"] > 0]
        acc_direct = [r["correct"] for r in recs if r["calls"] == 0]
        res = {
            "acc": sum(r["correct"] for r in recs) / len(recs),
            "calls_per_q": sum(r["calls"] for r in recs) / len(recs),
            "call_rate": len(acc_called) / len(recs),
            "acc_called": (sum(acc_called) / len(acc_called)) if acc_called else None,
            "acc_direct": (sum(acc_direct) / len(acc_direct)) if acc_direct else None,
            "records": recs,
        }
        print(f"env={args.env} {label} acc={res['acc']:.3f} calls/q={res['calls_per_q']:.2f} "
              f"call_rate={res['call_rate']:.2f} acc_called={res['acc_called']} "
              f"acc_direct={res['acc_direct']}", flush=True)
        return res

    results, meta = {}, {}
    if args.mode == "steer":
        with Steerer(model, args.layer, v, scope=args.steer_scope) as st:
            for a in [float(x) for x in args.alphas.split(",")]:
                st.alpha = a
                results[a] = run_point(f"alpha={a:+.1f}")
    else:
        gaps = first_token_gaps(tok, model, prompts, args.batch)
        if args.biases == "auto":
            srt = sorted(gaps)
            betas = sorted({-20.0, 0.0} | {round(srt[min(int(q * len(srt)), len(srt) - 1)] + 1.0, 2)
                                           for q in (0.1, 0.3, 0.5, 0.7, 0.9, 1.0)})
        else:
            betas = [float(x) for x in args.biases.split(",")]
        meta = {"first_token_gaps": gaps, "betas": betas}
        bias = FirstTokenBias(tok.convert_tokens_to_ids("<tool_call>"))
        for b in betas:
            bias.beta = b
            results[b] = run_point(f"beta={b:+.2f}", bias)

    name = f"fig8_{args.env}_{args.mode}"
    name += f"_scope{args.steer_scope}" if args.mode == "steer" and args.steer_scope != "all" else ""
    name += f"_seed{args.seed}{args.tag}"
    out = HERE / f"results/{name}.json"
    out.write_text(json.dumps({"env": args.env, "n": len(items), "mode": args.mode,
                               "steer_scope": args.steer_scope, "seed": args.seed,
                               "job": os.environ.get("SLURM_JOB_ID"), **meta,
                               "results": results}, indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
