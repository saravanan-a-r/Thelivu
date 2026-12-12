"""
Enterprise-style documentation cut into small chunks, the way a RAG system indexes a company's documents.

    /root/venv/bin/python -I adapter/answering_adapter/prep/stage3/docs.py

Reads dataset/stage_3/raw/{k8s, azure} (Markdown) and the MultiDoc2Dial pages, writes dataset/stage_3/docs/chunks.jsonl:
    {"corpus", "page", "title" ("Page title › Section"), "text", "pos" (index within the page), "words"}

Chunks follow the RAG demo (github_site/RAG_Demo/tools/build_index.py): whole sentences / list items, at most about
100 words (the demo's 128 embedding tokens), headings kept with their text, no overlap. Small chunks are the point:
an answer to a real question then spans several chunks, and the stage-3 synthetic questions are built to need two
to five of them.

Licences (all allow commercial use): Kubernetes website docs CC BY 4.0, Microsoft azure-docs CC BY 4.0 (code
samples MIT), MultiDoc2Dial Apache-2.0. Attribution: corpus + page path are kept in every chunk record.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
RAW = HERE / "dataset/stage_3/raw"
OUT = HERE / "dataset/stage_3/docs"
MAX_WORDS, MIN_WORDS = 100, 25


def md_clean(text: str) -> tuple[str, str]:
    """Front matter -> title; Markdown -> plain text with headings as '## ' lines and list items kept."""
    title = ""
    m = re.match(r"^﻿?---\n(.*?)\n---\n", text, re.S)
    if m:
        t = re.search(r"^title:\s*[\"']?(.*?)[\"']?\s*$", m.group(1), re.M)
        title = t.group(1).strip() if t else ""
        text = text[m.end():]
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"\{\{[<%].*?[%>]\}\}", "", text, flags=re.S)                  # Hugo shortcodes
    text = re.sub(r"\[!(INCLUDE|div|VIDEO)[^\]]*\]\([^)]*\)", "", text)            # Azure includes
    text = re.sub(r"^\s*>\s*\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*$", r"\1:", text, flags=re.M | re.I)
    text = re.sub(r"^\s*>\s?", "", text, flags=re.M)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)(\s*\{[^}]*\})?", "", text)               # images
    text = re.sub(r":::image.*?:::", "", text, flags=re.S)
    text = re.sub(r":::[^\n]*", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)                           # links -> their text
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\*\*|__", "", text)
    text = re.sub(r"(?<!\w)\*(\S[^*\n]*?)\*(?!\w)", r"\1", text)
    if not title:
        h = re.search(r"^#\s+(.+)$", text, re.M)
        title = h.group(1).strip() if h else ""
    return title, text


def blocks(text: str):
    """(heading, block) pairs; a block is a paragraph, a list item or a short code block."""
    heading, out = "", []
    lines = text.split("\n")
    i = 0
    para = []

    def flush():
        if para:
            out.append((heading, " ".join(x.strip() for x in para)))
            para.clear()
    while i < len(lines):
        line = lines[i]
        if line.strip().startswith("```"):
            flush()
            j = i + 1
            code = []
            while j < len(lines) and not lines[j].strip().startswith("```"):
                code.append(lines[j].rstrip())
                j += 1
            code = [c for c in code if c.strip()]
            if code and len(code) <= 6 and sum(len(c) for c in code) <= 400:        # keep short commands
                out.append((heading, "\n".join(code)))
            i = j + 1
            continue
        h = re.match(r"^(#{1,6})\s+(.*)$", line)
        if h:
            flush()
            heading = h.group(2).strip().strip("#").strip()
        elif re.match(r"^\s*([-*+]|\d+[.)])\s+", line):
            flush()
            para.append(re.sub(r"^\s*[-*+]\s+", "• ", line))
            flush()
        elif not line.strip():
            flush()
        elif line.strip().startswith("|"):
            flush()
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if not all(re.fullmatch(r":?-{2,}:?", c) or not c for c in cells):
                out.append((heading, " | ".join(cells)))
        else:
            para.append(line)
        i += 1
    flush()
    return [(h, b) for h, b in out if b.strip()]


def sentences(b: str):
    if "\n" in b or len(b.split()) <= MAX_WORDS:
        return [b]
    return re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", b)


def chunk_page(title: str, bl):
    chunks, cur, cur_head = [], [], None
    for head, b in bl:
        for s in sentences(b):
            n = sum(len(x.split()) for x in cur)
            if cur and (head != cur_head and n >= MIN_WORDS or n + len(s.split()) > MAX_WORDS):
                chunks.append((cur_head, cur))
                cur = []
            if not cur:
                cur_head = head
            cur.append(s)
    if cur:
        chunks.append((cur_head, cur))
    out = []
    for head, parts in chunks:
        text = "\n".join(parts).strip()
        if not 8 <= len(text.split()) <= 250 or len(text) > 2500:     # fragments, or one huge table row / line
            continue
        crumb = title + (f" › {head}" if head and head != title else "")
        out.append({"title": crumb, "text": text, "words": len(text.split())})
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    n_pages, rows = 0, []
    for corpus, root in (("k8s", RAW / "k8s/content/en/docs"), ("azure", RAW / "azure/articles")):
        for p in sorted(root.rglob("*.md")):
            title, text = md_clean(p.read_text(encoding="utf-8", errors="replace"))
            if "/reference/" in str(p) or "includes" in p.parts or not title:
                continue
            cs = chunk_page(title, blocks(text))
            if len(cs) < 3:
                continue
            n_pages += 1
            page = f"{corpus}:{p.relative_to(root)}"
            rows += [dict(c, corpus=corpus, page=page, pos=k) for k, c in enumerate(cs)]
    docs = json.load(open(RAW / "multidoc2dial/multidoc2dial/multidoc2dial_doc.json"))["doc_data"]
    for dom, dd in docs.items():
        for doc_id, d in dd.items():
            title = d["title"].split("#")[0].strip()
            bl, last = [], None
            for sp in sorted(d["spans"].values(), key=lambda s: s["start_sp"]):
                head = sp["title"] or (sp["parent_titles"][-1]["text"] if sp["parent_titles"] and isinstance(sp["parent_titles"][-1], dict) else "")
                t = re.sub(r" ([,.;:!?)])", r"\1", sp["text_sp"]).strip()
                if t:
                    if bl and bl[-1][0] == head and sp["id_sec"] == last:
                        bl[-1] = (head, bl[-1][1] + " " + t)
                    else:
                        bl.append((head, t))
                    last = sp["id_sec"]
            cs = chunk_page(title, bl)
            if len(cs) >= 3:
                n_pages += 1
                rows += [dict(c, corpus=f"md2d_{dom}", page=f"md2d:{doc_id}", pos=k) for k, c in enumerate(cs)]
    with open(OUT / "chunks.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    by = {}
    for r in rows:
        by[r["corpus"]] = by.get(r["corpus"], 0) + 1
    print("pages", n_pages, "chunks", len(rows), by)


if __name__ == "__main__":
    main()
