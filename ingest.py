"""Build the search index from the Act PDF in data/.

    python ingest.py             # parse, split by section, embed, write index/
    python ingest.py --dry-run   # only parse and print the sections it found (no embedding)

The official PDF's typography says what each line is, so the parser reads fonts, not just text:
body 9.5pt, tables 8.5-9pt, footnotes 8pt (amendment notes that quote OLD, replaced law, so they are
dropped), footnote markers under 7pt (dropped), section numbers and headings in bold.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date
from pathlib import Path
from typing import NamedTuple

import config

FOOTNOTE_MAX = 8.05  # pt
MARKER_MAX = 6.9     # pt
SECTION_RE = re.compile(r"^[\[\s]*(\d{1,3})([A-Z]{0,2})\.\s*(.*)$")
CHAPTER_RE = re.compile(r"^CHAPTER\s+([IVXLC]+(?:-[A-Z])?)$")
SCHEDULE_RE = re.compile(r"^SCHEDULE\s+[IVXLC]+$")
FOOTNOTE_START_RE = re.compile(r"^\d+\w?\.?\s.*(Finance Act|Substituted|Omitted|Inserted|Prior to)")


class Line(NamedTuple):
    page: int
    text: str
    bold_start: bool  # first word is bold (section numbers)
    all_bold: bool    # whole line is bold (headings)


# --------------------------------------------------------------------------- PDF -> lines
def read_pdf_lines(pdf: Path) -> list[Line]:
    import pymupdf

    out: list[Line] = []
    with pymupdf.open(pdf) as doc:
        for page_no, page in enumerate(doc, start=1):
            raw = []
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    spans = [s for s in line["spans"] if s["text"].strip()]
                    if spans:
                        raw.append((line["bbox"][1], line["spans"], max(s["size"] for s in spans)))
            # Everything from the first footnote down is footnotes, even tables quoted inside them.
            foot_y = min((y for y, spans, size in raw if size <= FOOTNOTE_MAX and
                          FOOTNOTE_START_RE.match("".join(s["text"] for s in spans).strip())), default=1e9)
            for y, spans, size in raw:
                if size <= FOOTNOTE_MAX or y >= foot_y:
                    continue
                spans = [s for s in spans if s["size"] > MARKER_MAX]
                text = "".join(s["text"] for s in spans)
                text = re.sub(r"`\s*", "\u20b9", text)  # the font stores the rupee sign as a backtick
                text = re.sub(r"[ \t\u00a0]+", " ", text).strip()
                inked = [s for s in spans if s["text"].strip(" \t[]")]
                if not text or not inked:
                    continue
                # A few stray editorial notes ("[S. 92B of the 1961 Act]") sit between heading and section.
                text = re.sub(r"\s*\[Ss?\. [^\]]*(1961 Act\]|$)", "", text)
                if not text:
                    continue
                bold = ["Bold" in s["font"] for s in inked]
                if out and out[-1].text.endswith("\xad"):  # word hyphenated across lines
                    prev = out.pop()
                    out.append(prev._replace(text=prev.text[:-1] + text, all_bold=prev.all_bold and all(bold)))
                else:
                    out.append(Line(page_no, text, bold[0], all(bold)))
    return [l._replace(text=l.text.replace("\xad", "")) for l in out]


# --------------------------------------------------------------------------- lines -> sections
def split_sections(lines: list[Line]) -> list[dict]:
    blocks: list[dict] = []
    chapter, last, in_schedules = "", 0, False
    current: dict | None = None

    for i, l in enumerate(lines):
        if l.all_bold and (m := CHAPTER_RE.match(l.text)):
            title = []
            for nxt in lines[i + 1:i + 5]:
                if not (nxt.all_bold and nxt.text.isupper()):
                    break
                title.append(nxt.text)
            chapter = f"Chapter {m.group(1)} - {' '.join(title).capitalize()}"

        if l.all_bold and SCHEDULE_RE.match(l.text) and last > 500:
            in_schedules = True
            current = {"section": "", "title": "", "chapter": "Schedules", "page": l.page, "lines": [l]}
            blocks.append(current)
            continue

        m = SECTION_RE.match(l.text) if l.bold_start and not in_schedules else None
        if m and (int(m[1]) == last + 1 and not m[2] or m[2] and int(m[1]) == last):
            # The heading is the run of bold lines just above the number.
            heading: list[str] = []
            while current and current["lines"] and current["lines"][-1].all_bold:
                t = current["lines"][-1].text
                if t.isupper() or re.match(r"^[A-Z]{1,2}\.\s*\u2014", t) or (heading and t.endswith(".")):
                    break
                heading.insert(0, t)
                current["lines"].pop()
            title = re.sub(r"(\w)- (\w)", r"\1\2", " ".join(heading)).strip(" .[]")
            current = {"section": m[1] + m[2], "title": title, "chapter": chapter, "page": l.page, "lines": [l]}
            blocks.append(current)
            last = int(m[1])
            continue

        if current:
            current["lines"].append(l)
        elif l.all_bold:  # headings before section 1
            current = {"section": "", "title": "", "chapter": "", "page": l.page, "lines": [l], "front": True}

    for b in blocks:
        b["text"] = "\n".join(x.text for x in b.pop("lines")).strip()
        if not b["section"]:
            b["title"] = _schedule_title(b["text"])
    return [d for b in blocks for d in (split_definitions(b) if b["title"] == "Definitions" else [b])]


def split_definitions(block: dict) -> list[dict]:
    """Section 2 is one huge list of definitions. Give each its own entry, titled with the term, so
    'is rural farmland a capital asset?' can find 'Definition of "capital asset"'."""
    starts = list(re.finditer(r"^\[?\((\d+)[A-Z]?\)\s*(?:\(a\)\s*)?\u201c([^\u201d]+)\u201d", block["text"], re.MULTILINE))
    out, last = [], 0
    for m in starts:
        if last < int(m[1]) <= last + 2:  # skip numbered terms nested inside another definition
            out.append((m.start(), m[2].replace("\n", " ")))
            last = int(m[1])
    ends = [pos for pos, _ in out[1:]] + [len(block["text"])]
    return [{**block, "title": f'Definition of "{term}"', "text": block["text"][a:b].strip()}
            for (a, term), b in zip(out, ends)] or [block]


def _schedule_title(text: str) -> str:
    """'SCHEDULE II / [See section 11] / INCOME NOT TO BE INCLUDED IN TOTAL INCOME / In computing ...'
    -> 'Schedule II - Income not to be included in total income (see section 11)'."""
    lines = [l.strip() for l in text.splitlines()[:8] if l.strip()]
    name = re.sub(r"\s+", " ", lines[0]).strip().title() if lines else "Schedule"
    name = re.sub(r"\b([IVXLC]+)\b", lambda m: m.group(1).upper(), name, flags=re.IGNORECASE)
    see, heading = "", []
    for l in lines[1:]:
        m = re.match(r"^\[See (section [^\]]+)\]", l, re.IGNORECASE)
        if m:
            see = m.group(1)
        elif re.fullmatch(r"[A-Z0-9 ,.\-\u2014\u201c\u201d\"'()&/]+", l) and not re.fullmatch(r"PART [A-Z]+", l):
            heading.append(l.rstrip(" ,"))
        elif heading or not l.isupper():
            break
    title = name
    if heading:
        title += " - " + re.sub(r"\s+", " ", re.sub(r"- (\w)", r"-\1", " ".join(heading))).capitalize()
    if see:
        title += f" ({see.lower()})"
    return title


def page_chunks(lines: list[Line]) -> list[dict]:
    """Fallback for other PDFs, where the typography rules above don't hold: one block per page."""
    pages: dict[int, list[str]] = {}
    for l in lines:
        pages.setdefault(l.page, []).append(l.text)
    return [{"section": "", "title": f"Page {p}", "chapter": "", "page": p, "text": "\n".join(t)}
            for p, t in pages.items()]


# --------------------------------------------------------------------------- sections -> chunks
def window(text: str, size: int, overlap: int) -> list[str]:
    """Split text into pieces of at most `size` chars, preferring to break before a new
    sub-section "(n)" or clause, then at a newline."""
    if len(text) <= size:
        return [text]
    pieces, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = max(text.rfind("\n(", start + size // 2, end), text.rfind("\n", start + size // 2, end))
            if cut > start:
                end = cut
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        # Overlap with the previous piece, starting at a line break so no piece begins mid-word.
        nl = text.find("\n", end - overlap, end)
        start = max(nl + 1 if nl != -1 else end, start + 1)
    return [p for p in pieces if p]


def to_chunks(sections: list[dict], source: str) -> list[dict]:
    chunks = []
    for s in sections:
        label = f"Section {s['section']}" if s["section"] else s["title"]
        parts = window(s["text"], config.MAX_CHUNK_CHARS, config.CHUNK_OVERLAP)
        for j, part in enumerate(parts, start=1):
            header = f"{s.get('act', config.ACT_NAME)} | {label}"
            if s["section"] and s["title"]:
                header += f": {s['title']}"
            if s["chapter"]:
                header += f" | {s['chapter']}"
            if len(parts) > 1:
                header += f" (part {j}/{len(parts)})"
            chunks.append({
                "id": len(chunks),
                "section": s["section"],
                "title": s["title"],
                "chapter": s["chapter"],
                "page": s["page"],
                "source": source,
                "header": header,
                "text": part,
            })
    return chunks


# --------------------------------------------------------------------------- rates outside the Act
FINANCE_ACT = "Finance_Act_2026.pdf"
FINANCE_PARTS = [  # title, how to cite it, first page, last page, text it starts at, text it ends before
    ("Surcharge rates for individuals under the new regime (section 202), tax year 2026-27", "section 3(4), Table Sl. No. 10", 13, 14,
     "10. 202. (i) Every individual", "11. 202. Association"),
    ("Surcharge rates for individuals under the old regime, tax year 2026-27", "First Schedule, Part I-B, Paragraph F", 86, 87,
     "Paragraph F Surcharge on income-tax", "2. Association of persons consisting of only"),
    ("Health and Education Cess rate, tax year 2026-27", "section 3(15)", 29, 29, "(15) The amount of income-tax", "(16) The amount of income-tax"),
    ("Income-tax slab rates for individuals under the old regime, tax year 2026-27",
     "First Schedule, Part I-B, Paragraph A", 84, 85,
     "Paragraph A (I) In the case of every individual", "Paragraph B In the case of every co-operative"),
]


def finance_act_sections(pdf: Path) -> list[dict]:
    """Surcharge, cess and old-regime slabs are not in the Income-tax Act: take just those passages from the
    Gazette copy of the Finance Act, 2026. Fails loudly if the PDF isn't the edition these markers fit."""
    import pymupdf

    out = []
    with pymupdf.open(pdf) as doc:
        for title, cite, a, b, start, end in FINANCE_PARTS:
            text = " ".join(re.sub(r"\s+", " ", doc[n - 1].get_text()) for n in range(a, b + 1))
            i, j = text.find(start), text.find(end)
            if not 0 <= i < j:
                sys.exit(f"{pdf.name}: could not find '{title}' on pages {a}-{b}. Is it the right PDF?")
            text = re.sub(r"; (?=\([ivx1-9]+\))", ";\n", text[i:j].strip())
            out.append({"act": "Finance Act, 2026", "section": "", "title": title, "chapter": f"cite as {cite}",
                        "page": a, "text": text})
    return out


def is_2025_act(pdf: Path) -> bool:
    import pymupdf

    with pymupdf.open(pdf) as doc:
        return bool(re.search(r"INCOME-TAX ACT,\s*2025", doc[0].get_text()))


def index_section() -> dict:
    from tax_calc import CII, fy

    rows = "\n".join(f"{fy(y)}: {v}" for y, v in CII.items())
    return {"act": "CBDT notifications", "section": "", "title": "Cost Inflation Index table, 2001-02 to 2026-27", "chapter": "",
            "page": "n/a", "text": "Cost Inflation Index by year, notified by CBDT under s.72(8)(a) (earlier s.48 of the "
            f"1961 Act). Indexed cost = cost x index of sale year / index of purchase year.\n{rows}"}


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=config.DATA_DIR)
    ap.add_argument("--dry-run", action="store_true", help="parse and report, do not embed")
    args = ap.parse_args()

    # Everything parsed below is labelled as the 2025 Act, so only accept PDFs that say they are.
    pdfs = []
    for p in sorted(args.data.glob("*.pdf")):
        if p.name == FINANCE_ACT:
            continue
        if is_2025_act(p):
            pdfs.append(p)
        else:
            print(f"  ! Skipping {p.name}: it is not the {config.ACT_NAME}.")
    if not pdfs:
        sys.exit(f"No PDFs found in {args.data}. Put the {config.ACT_NAME} PDF there and re-run.")

    all_chunks: list[dict] = []
    for pdf in pdfs:
        lines = read_pdf_lines(pdf)
        sections = split_sections(lines)
        numbered = [s for s in sections if s["section"]]
        print(f"{pdf.name}: {len(lines)} lines, {len(numbered)} sections, "
              f"{len(sections) - len(numbered)} schedule blocks")
        if len(numbered) < 20:
            print("  ! Few sections detected; falling back to page-sized chunks.")
            sections = page_chunks(lines)
        for chunk in to_chunks(sections, pdf.name):
            chunk["id"] = len(all_chunks)
            all_chunks.append(chunk)

    extra = [("Cost Inflation Index", [index_section()])]
    if (args.data / FINANCE_ACT).exists():
        extra.append((FINANCE_ACT, finance_act_sections(args.data / FINANCE_ACT)))
    else:
        print(f"  ! {FINANCE_ACT} not in {args.data}: answers will have no surcharge, cess or old-regime rates.")
    for source, parts in extra:
        for chunk in to_chunks(parts, source):
            chunk["id"] = len(all_chunks)
            all_chunks.append(chunk)

    if args.dry_run:
        seen = set()
        for c in all_chunks:
            key = (c["section"], c["title"])
            if key not in seen:
                seen.add(key)
                print(f"  p{c['page']:>4}  {c['header'][:110]}")
        print(f"{len(all_chunks)} chunks (dry run: nothing written)")
        return

    from sentence_transformers import SentenceTransformer
    import numpy as np

    print(f"Embedding {len(all_chunks)} chunks with {config.EMBED_MODEL} ...")
    model = SentenceTransformer(config.EMBED_MODEL)  # uses an NVIDIA GPU if PyTorch has CUDA
    vectors = model.encode(
        [f"{c['header']}\n{c['text']}" for c in all_chunks],
        batch_size=32, normalize_embeddings=True, show_progress_bar=True,
    ).astype("float32")

    config.INDEX_DIR.mkdir(exist_ok=True)
    np.save(config.INDEX_DIR / "embeddings.npy", vectors)
    titles = list(dict.fromkeys((c["source"], c["section"], c["title"]) for c in all_chunks))
    np.save(config.INDEX_DIR / "titles.npy",
            model.encode([t[2] for t in titles], normalize_embeddings=True).astype("float32"))
    (config.INDEX_DIR / "chunks.json").write_text(json.dumps(all_chunks, ensure_ascii=False), encoding="utf-8")
    (config.INDEX_DIR / "meta.json").write_text(json.dumps({
        "act": config.ACT_NAME, "embed_model": config.EMBED_MODEL, "built": date.today().isoformat(),
        "sources": [p.name for p in pdfs], "chunks": len(all_chunks),
    }, indent=2), encoding="utf-8")
    print(f"Wrote index to {config.INDEX_DIR}")


if __name__ == "__main__":
    main()
