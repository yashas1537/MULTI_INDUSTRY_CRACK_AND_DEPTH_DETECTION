r"""PART 4 - Build the local RAG index and test it with one question.

Run:  .\.venv\Scripts\python.exe pipeline\part4_rag.py ["your question"]
Outputs (results\rag\): index\ (FAISS + chunks), sources.md, answer.md, answer.json
"""
import gc
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT  # noqa: E402  (sets model cache location)
from rag_module import (SOURCES, Retriever, answer_question, build_index,  # noqa: E402
                        sources_markdown)
from vlm_module import MODEL_ID, QwenVL  # noqa: E402

OUT = ROOT / "results/rag"
QUESTION = "How should a surface crack in steel be inspected and repaired?"


def main():
    q = sys.argv[1] if len(sys.argv) > 1 else QUESTION
    OUT.mkdir(parents=True, exist_ok=True)
    print("1) Building index from rag_documents\\ ...")
    cfg = build_index()
    print(json.dumps(cfg, indent=2))

    lines = ["# RAG documents and sources", "",
             "All documents are free and publicly available. Stored in `rag_documents\\`.", "",
             "| File | Title | Publisher | Source | Chunks |", "|---|---|---|---|---|"]
    for f, (title, pub, url) in SOURCES.items():
        lines.append(f"| `{f}` | {title} | {pub} | {url} | {cfg['chunks_per_document'].get(f, 0)} |")
    lines += ["", f"Embedding model: `{cfg['embedding_model']}` (CPU). Vector store: {cfg['vector_store']}. "
              f"Chunks: {cfg['chunk_words']} words, {cfg['overlap_words']} overlap, total {cfg['total_chunks']}.",
              "", "The 3 `.md` files are short summaries written in the earlier project notebook (cell 79); "
              "the full ISO/ASTM standards are paid and are NOT included."]
    (OUT / "sources.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("2) Retrieving ...")
    retriever = Retriever()
    hits = retriever.search(q, k=6, group="inspection_repair")
    del retriever          # free RAM before loading Qwen (this laptop has a small page file)
    gc.collect()
    for n, h in enumerate(hits, 1):
        print(f"   [{n}] {h['score']:.3f} {h['source']} p.{h['page']}")

    print(f"3) Writing answer with {MODEL_ID} (4-bit) ...")
    vlm = QwenVL()
    t = time.time()
    prompt, ans = answer_question(vlm, q, hits)
    secs = round(time.time() - t, 1)
    vlm.close()

    md = (f"# RAG test answer\n\n**Question:** {q}\n\n## Answer\n\n{ans}\n\n## Retrieved sources\n\n"
          f"{sources_markdown(hits)}\n\n_Answer written by {MODEL_ID} (4-bit, local) from the retrieved text only. "
          f"AI-generated guidance - a qualified inspector/engineer must confirm._\n")
    (OUT / "answer.md").write_text(md, encoding="utf-8")
    (OUT / "answer.json").write_text(json.dumps({"question": q, "answer": ans, "seconds": secs,
                                                 "hits": hits, "prompt": prompt}, indent=2, ensure_ascii=False),
                                     encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
