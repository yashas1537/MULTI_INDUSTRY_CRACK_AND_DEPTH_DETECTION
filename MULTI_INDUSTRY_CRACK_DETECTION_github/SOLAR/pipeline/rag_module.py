"""Local RAG: e5-small-v2 embeddings (CPU) + FAISS vector store + Qwen3-VL-2B as answer writer.

Settings reused from the earlier Colab notebook: intfloat/e5-small-v2, chunks of 220 words with
40-word overlap, one chunk set per PDF page (so every answer can cite document + page).
SOLAR project: its OWN documents (rag_documents\\) and its OWN index (results\\rag\\index\\).
"""
import ast
import json
import re
from pathlib import Path

import numpy as np

from common import ROOT

DOC_DIR = ROOT / "rag_documents"
INDEX_DIR = ROOT / "results/rag/index"
EMBED_MODEL = "intfloat/e5-small-v2"
CHUNK_WORDS, OVERLAP_WORDS = 220, 40
PAGE_FILTER = {}   # (no long multi-topic manuals in the SOLAR set)

SOURCES = {  # filename -> (title, publisher, url)   ALL free downloads; checked 14 Dec 2026
    "IEA_PVPS_T13-01_2014_Review_of_Failures_of_PV_Modules.pdf": (
        "Review of Failures of Photovoltaic Modules (IEA-PVPS T13-01:2014)",
        "IEA PVPS Task 13 (free download; local non-commercial study use)",
        "https://iea-pvps.org/wp-content/uploads/2020/01/IEA-PVPS_T13-01_2014_Review_of_Failures_of_Photovoltaic_Modules_Final.pdf"),
    "IEA_PVPS_T13-10_2018_Review_IR_EL_Imaging_PV_Field.pdf": (
        "Review on Infrared and Electroluminescence Imaging for PV Field Applications (IEA-PVPS T13-10:2018)",
        "IEA PVPS Task 13 (free download; local non-commercial study use)",
        "https://iea-pvps.org/wp-content/uploads/2020/01/Review_on_IR_and_EL_Imaging_for_PV_Field_Applications_by_Task_13.pdf"),
    "IEA_PVPS_T13-21_2022_Soiling_Losses_PV_Plants.pdf": (
        "Soiling Losses - Impact on the Performance of Photovoltaic Power Plants (IEA-PVPS T13-21:2022)",
        "IEA PVPS Task 13 (free download; local non-commercial study use)",
        "https://iea-pvps.org/wp-content/uploads/2023/01/IEA-PVPS-T13-21-2022-REPORT-Soiling-Losses-PV-Plants.pdf"),
    "Wikipedia_Solar_panel.txt": ("Solar panel", "Wikipedia (CC BY-SA 4.0)", "https://en.wikipedia.org/wiki/Solar_panel"),
    "Wikipedia_Photovoltaic_module.txt": ("Photovoltaic module", "Wikipedia (CC BY-SA 4.0)",
                                          "https://en.wikipedia.org/wiki/Photovoltaic_module"),
    "Wikipedia_Photovoltaic_system.txt": ("Photovoltaic system", "Wikipedia (CC BY-SA 4.0)",
                                          "https://en.wikipedia.org/wiki/Photovoltaic_system"),
    "Wikipedia_Solar_cell.txt": ("Solar cell", "Wikipedia (CC BY-SA 4.0)", "https://en.wikipedia.org/wiki/Solar_cell"),
    "Wikipedia_Soiling_solar_energy.txt": ("Soiling (solar energy)", "Wikipedia (CC BY-SA 4.0)",
                                           "https://en.wikipedia.org/wiki/Soiling_(solar_energy)"),
    "Wikipedia_Potential-induced_degradation.txt": ("Potential-induced degradation", "Wikipedia (CC BY-SA 4.0)",
                                                    "https://en.wikipedia.org/wiki/Potential-induced_degradation"),
}
NOTES_FILE = None

# Document groups: "causes" = why defects happen; "inspection_repair" = how to inspect / clean / repair / replace.
_ALL = list(SOURCES)
DOC_GROUPS = {"inspection_repair": _ALL, "causes": _ALL}


# ----------------------------------------------------------------------------- documents
def restore_notebook_notes():
    """(CONCRETE only) - the SOLAR project has no old notes."""
    return []


def chunk_words(text):
    words = text.split()
    out, start = [], 0
    while start < len(words):
        end = min(start + CHUNK_WORDS, len(words))
        out.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - OVERLAP_WORDS
    return out


def load_chunks():
    import logging
    from pypdf import PdfReader
    logging.getLogger("pypdf").setLevel(logging.ERROR)   # hide harmless "Multiple definitions" warnings
    chunks = []
    for p in sorted(DOC_DIR.iterdir()):
        if p.suffix.lower() == ".pdf":
            pages = [(i + 1, pg.extract_text() or "") for i, pg in enumerate(PdfReader(str(p)).pages)]
        elif p.suffix.lower() in (".md", ".txt"):
            pages = [(1, p.read_text(encoding="utf-8", errors="ignore"))]
        else:
            continue
        if p.name not in SOURCES:            # only the listed (licence-checked) documents
            continue
        word, need = PAGE_FILTER.get(p.name, (None, 0))
        for page, text in pages:
            text = re.sub(r"\s+", " ", text).strip()
            if word and text.lower().count(word) < need:   # long manual: keep only its concrete pages
                continue
            if len(text.split()) < 25:          # skip empty / cover / blank pages
                continue
            for c in chunk_words(text):
                chunks.append({"source": p.name, "page": page, "text": c})
    return chunks


# ----------------------------------------------------------------------------- index
def _embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL, device="cpu")   # small model; CPU keeps the GPU free


class _FastE5:
    """Same embeddings as SentenceTransformer(e5-small-v2) (mean pooling + L2 normalise, max 512 tokens),
    but built on plain transformers: importing sentence_transformers took ~20 s from the pendrive."""

    def __init__(self):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(EMBED_MODEL)
        self.net = AutoModel.from_pretrained(EMBED_MODEL).eval()

    def encode(self, texts, normalize_embeddings=True, **_):
        t = self.torch
        b = self.tok(list(texts), padding=True, truncation=True, max_length=512, return_tensors="pt")
        with t.inference_mode():
            h = self.net(**b).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1).to(h.dtype)
        v = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
        if normalize_embeddings:
            v = t.nn.functional.normalize(v, p=2, dim=1)
        return v.numpy()


def build_index():
    import faiss
    DOC_DIR.mkdir(exist_ok=True)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    notes = restore_notebook_notes()
    chunks = load_chunks()
    emb = _embedder().encode(["passage: " + c["text"] for c in chunks], batch_size=16,
                             normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    index = faiss.IndexFlatIP(emb.shape[1])     # cosine similarity (vectors are normalised)
    index.add(emb)
    faiss.write_index(index, str(INDEX_DIR / "faiss.index"))
    (INDEX_DIR / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    (INDEX_DIR / "sources.json").write_text(json.dumps(SOURCES, indent=2), encoding="utf-8")
    per_doc = {}
    for c in chunks:
        per_doc[c["source"]] = per_doc.get(c["source"], 0) + 1
    cfg = {"embedding_model": EMBED_MODEL, "vector_store": "FAISS IndexFlatIP (cosine)",
           "chunk_words": CHUNK_WORDS, "overlap_words": OVERLAP_WORDS, "total_chunks": len(chunks),
           "chunks_per_document": per_doc, "notes_restored_from_notebook": notes}
    (INDEX_DIR / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return cfg


class Retriever:
    def __init__(self):
        import faiss
        if not (INDEX_DIR / "faiss.index").exists():
            build_index()
        self.index = faiss.read_index(str(INDEX_DIR / "faiss.index"))
        self.chunks = json.loads((INDEX_DIR / "chunks.json").read_text(encoding="utf-8"))
        self.sources = json.loads((INDEX_DIR / "sources.json").read_text(encoding="utf-8"))
        try:
            self.model = _FastE5()
        except Exception:  # noqa: BLE001 - fall back to the original (slower to import) library
            self.model = _embedder()

    def search(self, query, k=6, max_per_page=1, group=None):
        """Top-k passages. group = a DOC_GROUPS key (or None for all documents)."""
        allowed = set(DOC_GROUPS[group]) if group else None
        q = self.model.encode(["query: " + query], normalize_embeddings=True).astype(np.float32)
        n = self.index.ntotal if allowed else k * 4      # with a filter, rank everything (only ~1.5k chunks)
        scores, ids = self.index.search(q, n)
        hits, seen = [], {}
        for s, i in zip(scores[0], ids[0]):
            if i < 0:
                continue
            c = self.chunks[int(i)]
            if allowed is not None and c["source"] not in allowed:
                continue
            key = (c["source"], c["page"])
            if seen.get(key, 0) >= max_per_page:     # avoid near-duplicate overlapping chunks
                continue
            seen[key] = seen.get(key, 0) + 1
            title, publisher, url = self.sources.get(c["source"], (c["source"], "", ""))
            hits.append({**c, "score": round(float(s), 4), "title": title, "publisher": publisher, "url": url})
            if len(hits) == k:
                break
        return hits


def build_answer_prompt(question, hits, extra=""):
    ctx = "\n\n".join(f"[{n}] ({h['source']}, page {h['page']})\n{h['text']}" for n, h in enumerate(hits, 1))
    return f"""You answer questions about SOLAR PANEL defect inspection and maintenance using ONLY the numbered sources below.

SOURCES:
{ctx}
{extra}
QUESTION: {question}

INSTRUCTIONS:
- Use only facts found in the sources above.
- Write two parts with these headings: "Inspection" and "Repair".
- Each part has at most 6 numbered steps in simple English. Do not repeat a step.
- End EVERY step with the number of the source it came from in square brackets.
  Example: "1. Measure the crack width with a crack comparator card [2]."
- If the sources do not cover something, write "not covered by the sources".
"""

CLOSING = "A qualified inspector or engineer must confirm the method and acceptance criteria."


def _dedupe_lines(text):
    out, seen = [], set()
    for line in text.splitlines():
        key = re.sub(r"^[\s\-\*\d\.\)]+", "", line).strip().lower()
        if key and key in seen:
            continue
        seen.add(key)
        out.append(line)
    return "\n".join(out).strip()


def answer_question(vlm, question, hits, extra="", max_new_tokens=550):
    prompt = build_answer_prompt(question, hits, extra)
    ans = vlm.ask(prompt, images=(), max_new_tokens=max_new_tokens,
                  repetition_penalty=1.1, no_repeat_ngram_size=12)
    ans = "\n".join(l for l in _dedupe_lines(ans).splitlines() if "qualified inspector or engineer" not in l.lower())
    return prompt, ans.strip() + "\n\n" + CLOSING


def sources_markdown(hits):
    lines = ["| # | Document | Page | Publisher | Similarity |", "|---|---|---|---|---|"]
    for n, h in enumerate(hits, 1):
        lines.append(f"| [{n}] | [{h['title']}]({h['url']}) (`{h['source']}`) | {h['page']} | {h['publisher']} | {h['score']} |")
    return "\n".join(lines)
