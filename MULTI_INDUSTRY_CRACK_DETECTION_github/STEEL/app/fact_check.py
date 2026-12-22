"""Fact-check AI text with the simple rules in app/fact_rules.json.

Each line is split into sentences. A rule fires on a sentence when all 'all_of' patterns match and no
'none_of' pattern matches. 'replace' swaps the sentence for the corrected text; 'note' keeps it and adds a note.
Every change is recorded so the report and the reviewer can see what was corrected.
"""
import json
import re
from pathlib import Path

RULES_PATH = Path(__file__).resolve().parent / "fact_rules.json"
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")


def load_rules():
    return json.loads(RULES_PATH.read_text(encoding="utf-8"))["rules"]


def _fires(rule, sentence):
    return (all(re.search(p, sentence, re.I) for p in rule["all_of"])
            and not any(re.search(p, sentence, re.I) for p in rule.get("none_of", [])))


def fact_check(text, section, rules=None):
    """Return (corrected_text, corrections list)."""
    rules = [r for r in (rules or load_rules()) if section in r.get("sections", [section])]
    corrections, out_lines = [], []
    for line in text.splitlines():
        m = re.match(r"^(\s*(?:[-*•]|\d+[.)])?\s*)(.*)$", line)
        prefix, body = m.group(1), m.group(2)
        new_sents = []
        for s in _SENT.split(body) if body else []:
            new = s
            for r in rules:
                if _fires(r, new):
                    cites = "".join(dict.fromkeys(re.findall(r"\[\d+\]", new)))
                    if r["action"] == "replace":
                        new = r["text"] + (f" {cites}" if cites else "") + " ✔fact-checked"
                    else:
                        new = new + " " + r["text"]
                    corrections.append({"rule": r["id"], "section": section, "original": s, "corrected": new,
                                        "why": r["why"]})
                    break   # one rule per sentence is enough
            new_sents.append(new)
        out_lines.append(prefix + " ".join(new_sents) if body else line)
    return "\n".join(out_lines), corrections
