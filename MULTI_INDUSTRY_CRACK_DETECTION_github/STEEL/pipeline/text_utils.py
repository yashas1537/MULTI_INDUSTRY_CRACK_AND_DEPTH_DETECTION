"""Small text helpers with no heavy imports (no PyTorch), shared by run_pipeline.py and the web app."""
import html
import re


def md_to_html(text):
    """Very small Markdown -> HTML (headings, bold, numbered/bullet lists, [n] citations)."""
    out, in_list = [], False
    for raw in text.splitlines():
        line = html.escape(raw.strip())
        line = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", line)
        line = re.sub(r"\[(\d+)\]", r'<a class="cite" href="#src\1">[\1]</a>', line)
        if not line:
            continue
        m = re.match(r"^(#{1,4})\s*(.+)$", line)
        li = re.match(r"^(?:\d+[\.\)]|[-*•])\s+(.+)$", line)
        if li:
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{li.group(1)}</li>")
            continue
        if in_list:
            out.append("</ul>")
            in_list = False
        out.append(f"<h4>{m.group(2)}</h4>" if m else f"<p>{line}</p>")
    if in_list:
        out.append("</ul>")
    return "\n".join(out)
