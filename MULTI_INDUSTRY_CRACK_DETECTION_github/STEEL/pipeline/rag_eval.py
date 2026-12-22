r"""RAG search test (no app change). Same file in the STEEL, CONCRETE and SOLAR projects.

1) questions:  Qwen3-VL-2B writes ONE question for each of N random passages of this project's document library
   (fixed seed; passages with >= 120 words). Cached in results\rag_eval\questions.json.
2) search:     for every question, each method returns its top 6 passages (one per page, like the app). A method
   scores when the passage the question was written from (same document + page) is among them.
   Methods: dense (= current app: e5-small-v2 + FAISS), bm25 (keywords), hybrid (dense + bm25, reciprocal rank
   fusion), dense+rerank, hybrid+rerank (cross-encoder ms-marco-MiniLM-L-6-v2 re-orders the top 30).
   Questions 0, 2, 4 ... = Validation (choose), 1, 3, 5 ... = Test (measure).

Run:  .\.venv\Scripts\python.exe pipeline\rag_eval.py questions [--n 120]     (needs the GPU, ~1 s per question)
      .\.venv\Scripts\python.exe pipeline\rag_eval.py search --reranker <folder>   (processor only)
Writes results\rag_eval\rag_eval.md / .json
"""
import argparse
import json
import math
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT  # noqa: E402

OUT = ROOT / "results/rag_eval"
K, POOL = 6, 30
TOK = re.compile(r"[a-z0-9]+")
STOP = set("a an the of and or to in on for with by is are was were be been it its this that these those as at from "
           "which what how why when where who can should could would may might do does did into than then there their "
           "about between after before during not no".split())


def toks(s):
    return [t for t in TOK.findall(s.lower()) if t not in STOP and len(t) > 1]


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = [Counter(toks(d)) for d in docs]
        self.len = np.array([sum(c.values()) for c in self.docs], float)
        self.avg = self.len.mean()
        df = Counter(t for c in self.docs for t in c)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.k1, self.b = k1, b

    def scores(self, q):
        s = np.zeros(len(self.docs))
        for t in set(toks(q)):
            if t not in self.idf:
                continue
            for i, c in enumerate(self.docs):
                f = c.get(t)
                if f:
                    s[i] += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return s


def make_questions(n):
    import rag_module
    from vlm_module import QwenVL
    chunks = json.loads((rag_module.INDEX_DIR / "chunks.json").read_text(encoding="utf-8"))
    cand = [i for i, c in enumerate(chunks) if len(c["text"].split()) >= 120]
    ids = random.Random(2026).sample(cand, min(n, len(cand)))
    vlm = QwenVL()
    qs = []
    for i in ids:
        prompt = ("Below is a passage from a technical document.\nWrite ONE short question (at most 20 words) that an "
                  "inspector or engineer might ask and that this passage answers. Use your own words; do not copy long "
                  "phrases from the passage. Output only the question.\n\nPASSAGE:\n" + chunks[i]["text"])
        q = vlm.ask(prompt, (), max_new_tokens=48).strip().split("\n")[0].strip(' "')
        qs.append({"chunk": i, "source": chunks[i]["source"], "page": chunks[i]["page"], "question": q})
    vlm.close()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "questions.json").write_text(json.dumps(qs, indent=1, ensure_ascii=False), encoding="utf-8")
    print(len(qs), "questions written")


def top_pages(order, chunks, k=K):
    out, seen = [], set()
    for i in order:
        key = (chunks[i]["source"], chunks[i]["page"])
        if key in seen:
            continue
        seen.add(key)
        out.append(int(i))
        if len(out) == k:
            break
    return out


def search(reranker_dir):
    import faiss
    import torch
    import rag_module
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    qs = json.loads((OUT / "questions.json").read_text(encoding="utf-8"))
    chunks = json.loads((rag_module.INDEX_DIR / "chunks.json").read_text(encoding="utf-8"))
    index = faiss.read_index(str(rag_module.INDEX_DIR / "faiss.index"))
    emb = rag_module._FastE5()
    bm = BM25([c["text"] for c in chunks])
    tok = AutoTokenizer.from_pretrained(reranker_dir)
    ce = AutoModelForSequenceClassification.from_pretrained(reranker_dir).eval()

    def rerank(q, cand):
        with torch.inference_mode():
            b = tok([q] * len(cand), [chunks[i]["text"] for i in cand], padding=True, truncation=True, max_length=384,
                    return_tensors="pt")
            s = ce(**b).logits[:, 0].numpy()
        return [cand[j] for j in np.argsort(-s)]

    methods = ["dense (current)", "bm25", "hybrid", "dense+rerank", "hybrid+rerank"]
    res = {m: [] for m in methods}
    secs = {m: 0.0 for m in methods}
    for q in qs:
        target = (q["source"], q["page"])
        t = time.time()
        v = emb.encode(["query: " + q["question"]]).astype(np.float32)
        _, ids = index.search(v, index.ntotal)
        dense = [int(i) for i in ids[0]]
        t_d = time.time() - t
        t = time.time()
        bs = bm.scores(q["question"])
        bmo = [int(i) for i in np.argsort(-bs)]
        t_b = time.time() - t
        rr = {}
        for r, i in enumerate(dense[:200]):
            rr[i] = rr.get(i, 0) + 1 / (60 + r)
        for r, i in enumerate(bmo[:200]):
            rr[i] = rr.get(i, 0) + 1 / (60 + r)
        hyb = sorted(rr, key=lambda i: -rr[i])
        runs = {"dense (current)": (top_pages(dense, chunks), t_d), "bm25": (top_pages(bmo, chunks), t_b),
                "hybrid": (top_pages(hyb, chunks), t_d + t_b)}
        for name, base, tb in (("dense+rerank", dense, t_d), ("hybrid+rerank", hyb, t_d + t_b)):
            t = time.time()
            runs[name] = (top_pages(rerank(q["question"], top_pages(base, chunks, POOL)), chunks), tb + time.time() - t)
        for m, (top, s) in runs.items():
            pages = [(chunks[i]["source"], chunks[i]["page"]) for i in top]
            res[m].append(pages.index(target) + 1 if target in pages else 0)
            secs[m] += s
    out = {"questions": len(qs), "k": K, "methods": {}}
    for m in methods:
        for split, sl in (("val", slice(0, None, 2)), ("test", slice(1, None, 2))):
            r = res[m][sl]
            out["methods"].setdefault(m, {})[split] = {
                "recall_at_6": round(sum(x > 0 for x in r) / len(r), 3),
                "mrr": round(sum(1 / x for x in r if x) / len(r), 3), "n": len(r)}
        out["methods"][m]["seconds_per_question"] = round(secs[m] / len(qs), 3)
    best = max(methods, key=lambda m: (out["methods"][m]["val"]["recall_at_6"], out["methods"][m]["val"]["mrr"]))
    out["chosen_on_val"] = best
    (OUT / "rag_eval.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    L = [f"# RAG search test - {ROOT.name}", "",
         f"{len(qs)} questions written by Qwen3-VL-2B from random passages; hit = the source page is in the top {K}.",
         f"Chosen on Validation (even-numbered questions): **{best}**.", "",
         "| Method | Val recall@6 | Val MRR | Test recall@6 | Test MRR | s per question |", "|---|---|---|---|---|---|"]
    for m in methods:
        o = out["methods"][m]
        L.append(f"| {m} | {o['val']['recall_at_6']} | {o['val']['mrr']} | **{o['test']['recall_at_6']}** | {o['test']['mrr']} | "
                 f"{o['seconds_per_question']} |")
    (OUT / "rag_eval.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["questions", "search"])
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--reranker", default=str(Path(__file__).resolve().parents[2] / "STEEL/models/reranker_ms-marco-MiniLM-L-6-v2"))
    a = ap.parse_args()
    make_questions(a.n) if a.step == "questions" else search(a.reranker)
