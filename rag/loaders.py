"""Document loaders: every supported format → Markdown ("convert, then chunk").

Chunking and embedding only ever see Markdown, so one structure-aware chunker serves every format.

  .md / .txt  as is
  .pdf        pymupdf4llm (headings, tables, OCR of scanned pages and of text inside pictures)
              + repeated header/footer removal + <!-- page N --> markers
  .docx       python-docx, walked in document order (headings, lists, tables, inline images)
  .xlsx       pandas ETL -> Postgres tables + a "sheet card" per sheet (see rag/tabular.py)

Images (IMAGE_MODE): "none" drops them, "ocr" keeps the text written in them (Tesseract),
"vision" also asks a vision LLM to describe them (needed for charts and diagrams, where OCR
returns the words but not how they relate). Vision results are cached by image hash.
"""
import base64
import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

from rag import config, llm
from rag.logger import get_logger

log = get_logger("loaders")

SUPPORTED = (".md", ".txt", ".pdf", ".docx", ".xlsx")
IMAGE_MODES = ("none", "ocr", "vision")
VISION_PROMPT = """Describe this image so it can be found by text search and used to answer questions.
- Transcribe every visible label, number and message exactly.
- Chart: list every data point as "<label>: <value>" and say which is highest/lowest.
- Diagram/flowchart: list each component with its details, then each connection or decision branch.
- Screenshot: give the exact commands, errors and hints shown.
Plain text, no preamble."""


# ---------------- Images ----------------

def ocr(image: bytes) -> str:
    """Text written in an image (local Tesseract, no API cost)."""
    out = subprocess.run(["tesseract", "stdin", "stdout"], input=image, capture_output=True, check=True)
    return " ".join(out.stdout.decode("utf-8", "replace").split())


def describe(image: bytes) -> str:
    """Vision-LLM description, cached on disk by (image, model, prompt) so re-ingesting is free."""
    key = hashlib.sha256(image + config.VISION_MODEL.encode() + VISION_PROMPT.encode()).hexdigest()
    cache = config.IMAGE_CACHE_DIR / f"{key}.json"
    if cache.exists():
        return json.loads(cache.read_text())["description"]
    url = "data:image/png;base64," + base64.b64encode(image).decode()
    text, usage = llm.chat([{"role": "user", "content": [
        {"type": "text", "text": VISION_PROMPT},
        {"type": "image_url", "image_url": {"url": url}},
    ]}], config.VISION_MODEL, max_tokens=600)
    text = " ".join((text or "").split())
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"model": config.VISION_MODEL, "description": text, "usage": usage}))
    log.info("vision | %s | %s", config.VISION_MODEL, usage)
    return text


def image_block(image: bytes, mode: str, ocr_text: str | None = None) -> str:
    """Markdown stand-in for an image. `ocr_text` lets callers reuse OCR they already have."""
    if mode == "none":
        return ""
    lines = []
    if mode == "vision":
        lines.append(f"> **[Image]** {describe(image)}")
    text = ocr_text if ocr_text is not None else ocr(image)
    if text:
        lines.append(f"> **Text in image (OCR):** {text}")
    return "\n".join(lines)


# ---------------- PDF ----------------

_PICTURE_RE = re.compile(r"<!-- Start of picture text -->(.*?)<!-- End of picture text -->", re.DOTALL)


def _strip_repeated_lines(pages: list[str], min_share: float = 0.6) -> list[str]:
    """Remove header/footer boilerplate: lines that repeat on most pages (digits ignored, so
    'Page 1' and 'Page 2' count as the same line)."""
    if len(pages) < 3:
        return pages
    def norm(line: str) -> str:
        """Digits become '#', so "Page 1" and "Page 2" count as the same repeated line."""
        return re.sub(r"\d+", "#", line.strip())

    counts = Counter(n for p in pages for n in {norm(line) for line in p.splitlines() if line.strip()})
    repeated = {n for n, c in counts.items() if c / len(pages) >= min_share}
    return ["\n".join(line for line in p.splitlines() if norm(line) not in repeated) for p in pages]


def load_pdf(path: Path, image_mode: str) -> str:
    import pymupdf
    import pymupdf4llm

    doc = pymupdf.open(path)
    pages = []
    for page_md, page in zip(pymupdf4llm.to_markdown(doc, page_chunks=True, show_progress=False), doc, strict=False):
        text = page_md["text"]
        # Pictures, top to bottom, line up with pymupdf4llm's picture-text blocks (also top to bottom)
        images = sorted((i for i in page.get_image_info(xrefs=True) if i["xref"]), key=lambda i: i["bbox"][1])
        def replace(m: re.Match, blocks=iter(images)) -> str:
            """Swap one picture-text block for its OCR text, and its vision description if enabled.

            `blocks` is bound per page on purpose: pymupdf4llm emits picture blocks top to bottom,
            in the same order as `images`, so each call consumes the next picture of *this* page.
            """
            ocr_text = " ".join(m.group(1).replace("<br>", " ").split())
            info = next(blocks, None)
            if info is None or image_mode != "vision":
                return image_block(b"", "ocr", ocr_text) if image_mode != "none" else ""
            return image_block(doc.extract_image(info["xref"])["image"], "vision", ocr_text)

        pages.append(_PICTURE_RE.sub(replace, text))
    pages = _strip_repeated_lines(pages)
    return "\n\n".join(f"<!-- page {i} -->\n{p.strip()}" for i, p in enumerate(pages, 1))


# ---------------- DOCX ----------------

def load_docx(path: Path, image_mode: str) -> str:
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(path)
    out = []
    for el in doc.element.body.iterchildren():  # paragraphs and tables, in document order
        tag = el.tag.rsplit("}", 1)[-1]
        if tag == "tbl":
            rows = [[c.text.strip().replace("|", "\\|") for c in r.cells] for r in Table(el, doc).rows]
            if rows:
                out.append("\n".join(["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0]),
                                      *("| " + " | ".join(r) + " |" for r in rows[1:])]))
            continue
        if tag != "p":
            continue
        p = Paragraph(el, doc)
        style, text = p.style.name, p.text.strip()
        if text:
            if style == "Title":
                out.append(f"# {text}")
            elif style.startswith("Heading") and style[-1].isdigit():
                out.append("#" * (int(style[-1]) + 1) + f" {text}")
            elif style.startswith("List Number"):
                out.append(f"1. {text}")
            elif style.startswith("List"):
                out.append(f"- {text}")
            else:
                out.append(text)
        for blip in el.iter("{http://schemas.openxmlformats.org/drawingml/2006/main}blip"):  # inline images
            rid = blip.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed")
            if block := image_block(doc.part.related_parts[rid].blob, image_mode):
                out.append(block)
    return "\n\n".join(out)


# ---------------- Entry point ----------------

def to_markdown(path: Path, image_mode: str = config.IMAGE_MODE) -> str:
    if image_mode not in IMAGE_MODES:
        raise ValueError(f"image_mode must be one of {IMAGE_MODES}")
    if image_mode == "vision" and not config.VISION_MODEL:
        raise SystemExit("IMAGE_MODE=vision needs VISION_MODEL in .env (a model that accepts images)")
    suffix = path.suffix.lower()
    if suffix in (".md", ".txt"):
        return path.read_text(encoding="utf-8")
    if suffix == ".pdf":
        return load_pdf(path, image_mode)
    if suffix == ".docx":
        return load_docx(path, image_mode)
    if suffix == ".xlsx":
        from rag.sheets import to_markdown as xlsx_to_markdown  # imports pandas only when needed

        return xlsx_to_markdown(path)
    raise ValueError(f"Unsupported file type: {path.name} (supported: {SUPPORTED})")
