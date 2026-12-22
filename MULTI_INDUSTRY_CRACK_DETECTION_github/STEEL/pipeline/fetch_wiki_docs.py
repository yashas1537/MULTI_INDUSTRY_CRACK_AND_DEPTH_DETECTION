r"""Download a few free Wikipedia articles (CC BY-SA 4.0) about crack causes as plain text into rag_documents\.

Run:  .\.venv\Scripts\python.exe pipeline\fetch_wiki_docs.py
"""
import json
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "rag_documents"
ARTICLES = {"Welding defect": "Wikipedia_Welding_defect.txt",
            "Fatigue (material)": "Wikipedia_Fatigue_material.txt",
            "Stress corrosion cracking": "Wikipedia_Stress_corrosion_cracking.txt",
            "Hydrogen embrittlement": "Wikipedia_Hydrogen_embrittlement.txt"}
UA = "SteelCrackRAG/1.0 (local offline document index; educational use)"


def main():
    for title, fname in ARTICLES.items():
        q = urllib.parse.urlencode({"action": "query", "prop": "extracts", "explaintext": 1, "format": "json",
                                    "titles": title, "redirects": 1})
        req = urllib.request.Request(f"https://en.wikipedia.org/w/api.php?{q}", headers={"User-Agent": UA})
        data = json.load(urllib.request.urlopen(req, timeout=60))
        page = next(iter(data["query"]["pages"].values()))
        text = page.get("extract", "")
        url = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(page.get("title", title).replace(" ", "_"))
        header = (f"Title: {page.get('title', title)} (Wikipedia)\nSource: Wikipedia, licence CC BY-SA 4.0\n"
                  f"Source URL: {url}\nDownloaded as plain text for local retrieval.\n\n")
        (OUT / fname).write_text(header + text, encoding="utf-8")
        print(f"{fname}: {len(text.split())} words")


if __name__ == "__main__":
    main()
