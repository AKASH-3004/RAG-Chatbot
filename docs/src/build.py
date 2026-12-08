"""Render the project documents from HTML to PDF with headless Chrome.

    .venv/bin/python docs/src/build.py            # all three
    .venv/bin/python docs/src/build.py business   # one

Chrome rather than a Python PDF library because the documents are mostly *diagrams*: inline SVG
with real text, laid out by CSS grid and flexbox. A browser is the only renderer here that
supports all of it, and `--print-to-pdf` keeps the text selectable and the vectors sharp instead
of rasterising them.

No new dependency: Chrome is already on the machine, and the documents are plain HTML that opens
in any browser for a quick look before rendering.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SRC = Path(__file__).resolve().parent
OUT = SRC.parent

DOCUMENTS = {
    "business": "01-business-overview",
    "technical": "02-technical-design",
    "deployment": "03-deployment-and-scaling",
}

# Chrome's name differs by distribution and install method; take whichever is present.
_CANDIDATES = ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser")


def chrome() -> str:
    for name in _CANDIDATES:
        if found := shutil.which(name):
            return found
    raise SystemExit(f"No Chrome/Chromium found (looked for: {', '.join(_CANDIDATES)}). "
                     "The HTML in docs/src/ opens in any browser if you would rather print "
                     "from there.")


def render(stem: str) -> Path:
    source, target = SRC / f"{stem}.html", OUT / f"{stem}.pdf"
    if not source.exists():
        raise SystemExit(f"{source} does not exist")

    # A throwaway profile: without it Chrome reuses the user's real one, which can prompt, restore
    # tabs, or refuse to start while a normal window is open.
    with tempfile.TemporaryDirectory(prefix="rag-docs-") as profile:
        subprocess.run([
            chrome(), "--headless", "--disable-gpu", "--no-sandbox",
            f"--user-data-dir={profile}",
            "--no-pdf-header-footer",          # the page design supplies its own furniture
            "--virtual-time-budget=10000",     # let webfonts and layout settle before capture
            f"--print-to-pdf={target}",
            source.as_uri(),
        ], check=True, capture_output=True, timeout=180)
    return target


def main() -> None:
    wanted = sys.argv[1:] or list(DOCUMENTS)
    unknown = [name for name in wanted if name not in DOCUMENTS]
    if unknown:
        raise SystemExit(f"Unknown document(s): {', '.join(unknown)}. "
                         f"Choose from: {', '.join(DOCUMENTS)}")

    for name in wanted:
        path = render(DOCUMENTS[name])
        size_kb = path.stat().st_size / 1024
        print(f"  {path.relative_to(OUT.parent)}  ({size_kb:.0f} KB)")


if __name__ == "__main__":
    main()
