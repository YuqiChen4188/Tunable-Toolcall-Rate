"""Local BM25 search over the HotpotQA dev-set Wikipedia paragraphs (data/hotpot_corpus.json).

search(query, k=3) returns the top-k paragraphs as "Title: text" blocks, the same
plain-text shape as serper.search. The title is indexed together with the text.
Built once per process (~66k paragraphs, a few seconds).
"""
import json
import pathlib
import re
from collections import Counter

import numpy as np
from scipy import sparse

HERE = pathlib.Path(__file__).resolve().parent
TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("a an the of in on at to for and or is are was were be by with as from that this which who what "
           "when where how did does do its it his her their".split())
K1, B = 1.2, 0.75
_INDEX = None


def _tok(s):
    return [t for t in TOKEN.findall(s.lower()) if t not in STOP]


def _build():
    docs = json.loads((HERE / "data/hotpot_corpus.json").read_text())
    vocab, rows, cols, vals, lens = {}, [], [], [], []
    for i, d in enumerate(docs):
        c = Counter(_tok(d["title"] + " " + d["text"]))
        lens.append(sum(c.values()))
        for t, n in c.items():
            rows.append(i)
            cols.append(vocab.setdefault(t, len(vocab)))
            vals.append(n)
    tf = sparse.csr_matrix((vals, (rows, cols)), shape=(len(docs), len(vocab)), dtype=np.float32)
    lens = np.array(lens, np.float32)
    df = np.bincount(tf.indices, minlength=len(vocab))
    idf = np.log(1 + (len(docs) - df + 0.5) / (df + 0.5)).astype(np.float32)
    tf = tf.tocoo()
    norm = K1 * (1 - B + B * lens[tf.row] / lens.mean())
    w = tf.data * (K1 + 1) / (tf.data + norm) * idf[tf.col]
    return docs, vocab, sparse.csc_matrix((w, (tf.row, tf.col)), shape=tf.shape)


def search(query, k=3):
    global _INDEX
    if _INDEX is None:
        _INDEX = _build()
    docs, vocab, W = _INDEX
    q = [vocab[t] for t in set(_tok(str(query))) if t in vocab]
    if not q:
        return "No results."
    scores = np.asarray(W[:, q].sum(1)).ravel()
    top = np.argsort(-scores)[:k]
    return "\n\n".join(f"{docs[i]['title']}: {docs[i]['text'][:700]}" for i in top if scores[i] > 0) or "No results."


def search_titles(query, k=3):
    """Titles of the top-k paragraphs (for retrieval diagnostics)."""
    search(query, k)  # builds the index
    docs, vocab, W = _INDEX
    q = [vocab[t] for t in set(_tok(str(query))) if t in vocab]
    if not q:
        return []
    scores = np.asarray(W[:, q].sum(1)).ravel()
    return [docs[i]["title"] for i in np.argsort(-scores)[:k] if scores[i] > 0]
