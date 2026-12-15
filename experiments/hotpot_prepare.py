"""HotpotQA data + local search corpus.

The search tool for the HotpotQA runs is a local BM25 index over every Wikipedia
paragraph that appears in the HotpotQA dev set (distractor setting: 10 paragraphs per
question, 2 gold + 8 retrieved distractors; ~66k unique paragraphs pooled over all
7405 questions). It is free, deterministic and multi-hop: one query rarely returns
both supporting paragraphs. Writes
  data/hotpot_dev.json      600 sampled dev questions (seed 0; 200 per run seed)
  data/hotpot_corpus.json   [{"title", "text"}] unique paragraphs
CPU only.
"""
import json
import pathlib
import random

from datasets import load_dataset

HERE = pathlib.Path(__file__).resolve().parent.parent  # repo root


def main():
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    corpus, seen = [], set()
    for ex in ds:
        for title, sents in zip(ex["context"]["title"], ex["context"]["sentences"]):
            if title in seen:
                continue
            seen.add(title)
            corpus.append({"title": title, "text": "".join(sents).strip()})
    rows = [{"id": ex["id"], "question": ex["question"], "answer": ex["answer"], "type": ex["type"],
             "level": ex["level"], "supporting_titles": sorted(set(ex["supporting_facts"]["title"]))}
            for ex in ds]
    sample = random.Random(0).sample(rows, 600)
    (HERE / "data/hotpot_dev.json").write_text(json.dumps(sample, indent=1))
    (HERE / "data/hotpot_corpus.json").write_text(json.dumps(corpus))
    print(f"{len(rows)} dev questions, {len(corpus)} unique paragraphs; sampled {len(sample)} "
          f"({sum(r['type'] == 'bridge' for r in sample)} bridge / {sum(r['type'] == 'comparison' for r in sample)} comparison)")


if __name__ == "__main__":
    main()
