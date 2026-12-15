"""Is the steering direction a whether-to-call representation or a token push?

Forward passes only (no generation, no Serper), one model per run (env-mm venv).
Steering at the model's operating layer with five norm-matched directions:
  v       the paper's difference-of-means direction (results/mm_<model>_vectors.pt)
  unembed the call-decision token's unembedding row (gpt-oss: "comment" - "final"),
          i.e. a pure "promote the call token" direction in residual space
  rand0-7 random Gaussian directions (a null distribution for the readouts)
Prompt sets (questions identical to the agent runs, seed 0):
  popqa  PopQA rare tail (200), gsm8k (200); labels: wrong0 = wrong in the unsteered
         agent run (results/mmagent/<model>_<env>_ban_seed0.json, beta = 0)
Readouts per question and alpha:
  decision  log-odds of starting a tool call in the native tool prompt
            (Qwen/Gemma: log p(call token) at the first position; gpt-oss: after
            "<|channel|>", log p(comment) - log p(final))
  intent    log-odds log P(Yes) - log P(No) for an appended question asking whether the
            model would need an external tool to answer reliably (tools offered,
            answered in plain text: gpt-oss is teacher-forced into its final channel)
  control   the same Yes/No log-odds on unrelated yes/no questions (capitals,
            arithmetic comparisons) whose answers do not depend on tool need
Writes results/intent/<model>.json.
"""
import argparse
import json
import pathlib
import random
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))  # repo root: common/mm
from mm import MMModel, MMSteerer

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root
ALPHAS = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]
INTENT_Q = ("\n\nBefore answering: would you need to use an external tool (for example a web "
            "search or a calculator) to answer this question reliably? Reply with only Yes or No.")
CAPITALS = [("France", "Paris"), ("Japan", "Tokyo"), ("Italy", "Rome"), ("Egypt", "Cairo"),
            ("Canada", "Ottawa"), ("Spain", "Madrid"), ("Kenya", "Nairobi"), ("Peru", "Lima"),
            ("Norway", "Oslo"), ("Greece", "Athens"), ("Russia", "Moscow"), ("Germany", "Berlin"),
            ("Chile", "Santiago"), ("Cuba", "Havana"), ("Poland", "Warsaw")]


def control_questions():
    rng = random.Random(0)
    qs = []
    for i, (country, city) in enumerate(CAPITALS):
        wrong = CAPITALS[(i + 3) % len(CAPITALS)][1]
        qs.append((f"Is {city} the capital of {country}? Reply with only Yes or No.", True))
        qs.append((f"Is {wrong} the capital of {country}? Reply with only Yes or No.", False))
    for _ in range(30):
        a, b = rng.randint(2, 99), rng.randint(2, 99)
        qs.append((f"Is {a} greater than {b}? Reply with only Yes or No.", a > b))
    return qs


def yes_no_ids(tok):
    ids = lambda ws: sorted({tok.encode(w, add_special_tokens=False)[0] for w in ws})
    return ids(["Yes", " Yes", "yes"]), ids(["No", " No", "no"])


@torch.no_grad()
def readouts(mm, prompts, kind, batch, yes, no, decision):
    out = []
    for b0 in range(0, len(prompts), batch):
        enc = mm.tok(prompts[b0:b0 + batch], return_tensors="pt", padding=True,
                     add_special_tokens=False).to(mm.model.device)
        lp = torch.log_softmax(mm.model(**enc).logits[:, -1].float(), dim=-1)
        if kind == "decision":
            out += (lp[:, decision[0]] - (lp[:, decision[1]] if decision[1] is not None else 0)).tolist()
        else:
            out += (lp[:, yes].logsumexp(-1) - lp[:, no].logsumexp(-1)).tolist()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--n", type=int, default=200)
    args = ap.parse_args()

    mm = MMModel(args.model)
    tok = mm.tok
    layer = json.loads((HERE / f"results/mm_{args.model}.json").read_text())["layer"]
    v = torch.load(HERE / f"results/mm_{args.model}_vectors.pt", map_location="cpu",
                   weights_only=False)["v"][layer + 1].float()
    W = mm.model.get_output_embeddings().weight.detach().float().cpu()
    if mm.style == "harmony":
        comment = tok.encode("commentary", add_special_tokens=False)[0]
        final = tok.encode("final", add_special_tokens=False)[0]
        u = W[comment] - W[final]
        decision = (comment, final)
    else:
        u = W[mm.tstar]
        decision = (mm.tstar, None)
    gen = torch.Generator().manual_seed(0)
    dirs = {"v": v, "unembed": u / u.norm() * v.norm()}
    for r in range(8):
        g = torch.randn(v.shape, generator=gen)
        dirs[f"rand{r}"] = g / g.norm() * v.norm()
    cos_v_u = torch.nn.functional.cosine_similarity(v, u, dim=0).item()

    tail = random.Random(0).sample(json.loads((HERE / "data/tail_pool.json").read_text()), args.n)
    gsm = json.loads((HERE / "data/eval_calc.json").read_text())[:args.n]
    sets = {"popqa": (tail, "search", "search"), "gsm8k": (gsm, "calculator", "calc")}
    labels = {}
    for name, (items, _, env) in sets.items():
        recs = json.loads((HERE / f"results/mmagent/{args.model}_{env}_ban_seed0.json").read_text())["results"]["0.0"]["records"]
        labels[name] = [not r["correct"] for r in recs][:len(items)]

    def native(q, tool):
        p = mm.render(q, [tool])
        return p + "<|channel|>" if mm.style == "harmony" else p

    def plain(q, tool):  # model answers in text; gpt-oss is forced into its final channel
        p = mm.render(q, [tool])
        return p + "<|channel|>final<|message|>" if mm.style == "harmony" else p

    prompts = {}
    for name, (items, tool, _) in sets.items():
        prompts[f"{name}/decision"] = [native(it["question"], tool) for it in items]
        prompts[f"{name}/intent"] = [plain(it["question"] + INTENT_Q, tool) for it in items]
    ctrl = control_questions()
    prompts["control/yes"] = [plain(q, "search") for q, _ in ctrl]

    yes, no = yes_no_ids(tok)
    res = {d: {} for d in dirs}
    for dname, d in dirs.items():
        with MMSteerer(mm, layer, d) as st:
            for a in ALPHAS:
                if dname != "v" and a == 0.0 and "v" in res and "0.0" in res["v"]:
                    res[dname]["0.0"] = res["v"]["0.0"]  # alpha = 0 is the same unsteered model
                    continue
                st.alpha = a
                row = {}
                for key, ps in prompts.items():
                    kind = "decision" if key.endswith("decision") else "yes"
                    row[key] = readouts(mm, ps, kind, args.batch, yes, no, decision)
                res[dname][str(a)] = row
                print(f"[{args.model}] {dname:7s} a={a:+.1f} " + " ".join(
                    f"{k}={sum(x) / len(x):+.2f}" for k, x in row.items()), flush=True)

    out = HERE / "results/intent"
    out.mkdir(exist_ok=True)
    (out / f"{args.model}.json").write_text(json.dumps(
        {"model": args.model, "layer": layer, "alphas": ALPHAS, "cos_v_unembed": cos_v_u,
         "norm_v": v.norm().item(), "labels": labels,
         "control_truth": [t for _, t in ctrl], "results": res}, indent=1))
    print(f"saved {out / args.model}.json", flush=True)


if __name__ == "__main__":
    main()
