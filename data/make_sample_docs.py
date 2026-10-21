"""Generate the PDF/DOCX/XLSX test documents for the ingestion pipeline (fictional "AcmeCart").

  .venv/bin/python data/make_sample_docs.py          # all three
  .venv/bin/python data/make_sample_docs.py xlsx     # only the spreadsheet

Each document deliberately mixes content types, so ingestion can be evaluated per type:
  PDF/DOCX
  - plain text + headings with emojis (🚀, ✅, ❌, ⚠️)
  - tables
  - facts that exist ONLY inside images: an architecture diagram, a bar chart, a terminal
    screenshot, a decision flowchart → need OCR or a vision model
  - a "scanned" page (the whole page is an image) → needs OCR
  - PDF only: two-column layout (reading order) and a header/footer repeated on every page (noise)
  XLSX — the mess real spreadsheets have:
  - a title row and a blank row above the real header (header is not row 1)
  - merged cells in a grouping column
  - numbers stored as text, mixed date formats, trailing spaces
  - a formula column (openpyxl stores both the formula and its cached value)
  - several sheets, one of them a free-text "Notes" sheet (no table at all)
The FACTS list at the bottom says where each fact lives; use it to write golden questions.
"""
import base64
import io
import random
import subprocess
import sys
import tempfile
from pathlib import Path

from docx import Document
from docx.shared import Inches
from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT = Path(__file__).resolve().parent / "raw"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"


def font(size: int, path: str = FONT) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ---------------- Images (the facts inside them are NOT repeated in the text) ----------------

def box(d: ImageDraw.ImageDraw, xy, lines, fill):
    d.rounded_rectangle(xy, radius=14, fill=fill, outline="#333", width=3)
    x0, y0, x1, y1 = xy
    for i, line in enumerate(lines):
        f = font(22, FONT_BOLD) if i == 0 else font(18)
        w = d.textlength(line, font=f)
        d.text(((x0 + x1 - w) / 2, y0 + 18 + i * 30), line, fill="#111", font=f)


def arrow(d: ImageDraw.ImageDraw, start, end):
    d.line([start, end], fill="#333", width=4)
    (x0, y0), (x1, y1) = start, end
    if x1 > x0:
        d.polygon([(x1, y1), (x1 - 16, y1 - 9), (x1 - 16, y1 + 9)], fill="#333")
    else:
        d.polygon([(x1, y1), (x1 - 9, y1 - 16), (x1 + 9, y1 - 16)], fill="#333")


def architecture_diagram() -> bytes:
    img = Image.new("RGB", (1400, 640), "white")
    d = ImageDraw.Draw(img)
    d.text((40, 20), "AcmeCart platform architecture", fill="#111", font=font(30, FONT_BOLD))
    box(d, (40, 120, 300, 230), ["Web / Mobile", "clients"], "#e3f2fd")
    box(d, (380, 120, 700, 230), ["API Gateway", "rate limit: 100 req/min"], "#fff3e0")
    box(d, (800, 80, 1140, 190), ["Auth Service", "JWT, expires in 15 min"], "#e8f5e9")
    box(d, (800, 260, 1140, 370), ["Orders Service", "Python / FastAPI"], "#e8f5e9")
    box(d, (620, 470, 900, 580), ["PostgreSQL 16", "primary database"], "#f3e5f5")
    box(d, (960, 470, 1340, 580), ["Redis cache", "TTL: 5 minutes"], "#f3e5f5")
    arrow(d, (300, 175), (378, 175))
    arrow(d, (700, 160), (798, 135))
    arrow(d, (700, 195), (798, 315))
    arrow(d, (900, 370), (780, 468))
    arrow(d, (1080, 370), (1140, 468))
    return png(img)


def latency_chart() -> bytes:
    data = [("GET /products", 120), ("GET /orders/{id}", 95), ("POST /orders", 340), ("POST /payments", 610)]
    img = Image.new("RGB", (1200, 640), "white")
    d = ImageDraw.Draw(img)
    d.text((40, 20), "P95 latency by endpoint (ms), last 30 days", fill="#111", font=font(28, FONT_BOLD))
    base, left, scale = 560, 120, 0.7
    d.line([(left, 90), (left, base), (1150, base)], fill="#333", width=3)
    for i, (name, ms) in enumerate(data):
        x = left + 60 + i * 255
        top = base - ms * scale
        d.rectangle([x, top, x + 150, base], fill="#ef5350" if ms > 500 else "#42a5f5")
        d.text((x + 40, top - 34), str(ms), fill="#111", font=font(24, FONT_BOLD))
        d.text((x - 10, base + 14), name, fill="#111", font=font(19))
    return png(img)


def terminal_screenshot() -> bytes:
    lines = [
        ("$ acme deploy --env prod --tag v2.4.1", "#a5d6a7"),
        ("Uploading build artifact... done (42 MB)", "#e0e0e0"),
        ("ERROR ACME-4011: deployment token expired", "#ef9a9a"),
        ("Hint: run `acme login --refresh` and retry the deploy.", "#fff59d"),
        ("$ _", "#a5d6a7"),
    ]
    img = Image.new("RGB", (1200, 330), "#1e1e1e")
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 1200, 40], fill="#3c3c3c")
    for i, c in enumerate(("#ff5f56", "#ffbd2e", "#27c93f")):
        d.ellipse([16 + i * 30, 12, 32 + i * 30, 28], fill=c)
    for i, (text, color) in enumerate(lines):
        d.text((24, 64 + i * 50), text, fill=color, font=font(26, MONO))
    return png(img)


def rollback_flowchart() -> bytes:
    img = Image.new("RGB", (1200, 560), "white")
    d = ImageDraw.Draw(img)
    d.text((40, 20), "Canary decision (after 30 minutes)", fill="#111", font=font(28, FONT_BOLD))
    d.polygon([(600, 90), (840, 200), (600, 310), (360, 200)], fill="#fff9c4", outline="#333")
    for i, t in enumerate(("Canary error rate", "above 2% ?")):
        w = d.textlength(t, font=font(22, FONT_BOLD))
        d.text((600 - w / 2, 170 + i * 30), t, fill="#111", font=font(22, FONT_BOLD))
    box(d, (60, 380, 460, 500), ["YES", "automatic rollback + page on-call"], "#ffcdd2")
    box(d, (740, 380, 1140, 500), ["NO", "continue to 100% rollout"], "#c8e6c9")
    arrow(d, (360, 200), (260, 378))
    arrow(d, (840, 200), (940, 378))
    return png(img)


def scanned_page() -> bytes:
    """A text page rendered as an image, slightly rotated and noisy, like a scan (no text layer)."""
    w, h = 1240, 1754  # A4 at 150 dpi
    img = Image.new("L", (w, h), 250)
    d = ImageDraw.Draw(img)
    d.text((110, 120), "Appendix C - Incident Response Policy", fill=20, font=font(40, FONT_BOLD))
    paragraphs = [
        "Severity 1 (Sev-1) incidents are full outages of checkout or payments.",
        "A Sev-1 incident must be acknowledged within 15 minutes of the first alert. "
        "If it is not resolved within 30 minutes, the on-call lead escalates to the Head of Engineering.",
        "Severity 2 incidents (degraded performance) must be acknowledged within one hour.",
        "Every Sev-1 incident needs a written postmortem within 5 business days. "
        "Postmortems are blameless and are stored in the shared #postmortems channel.",
    ]
    y, f, max_w = 260, font(28), w - 2 * 110
    for p in paragraphs:
        line = ""
        for word in p.split():  # word-wrap so no word falls off the "scanned" page
            if line and d.textlength(f"{line} {word}", font=f) > max_w:
                d.text((110, y), line, fill=35, font=f)
                y, line = y + 48, word
            else:
                line = f"{line} {word}".strip()
        d.text((110, y), line, fill=35, font=f)
        y += 80
    rnd = random.Random(7)  # deterministic "scanner" noise
    for _ in range(4000):
        x, yy = rnd.randrange(w), rnd.randrange(h)
        d.point((x, yy), fill=rnd.randrange(120, 200))
    img = img.rotate(0.8, fillcolor=250, resample=Image.BICUBIC).filter(ImageFilter.GaussianBlur(0.6))
    return png(img.convert("RGB"))


# ---------------- PDF (HTML → Chrome headless, which renders color emojis) ----------------

def data_uri(b: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(b).decode()


def page(body: str, n: int) -> str:
    # Header/footer repeated on every page: boilerplate the ingestion should ideally strip
    return f"""<section class="page">
  <div class="hdr">AcmeCart API Handbook · Sample test document · Fictional company</div>
  {body}
  <div class="ftr">AcmeCart Inc. — Internal use only — Page {n}</div>
</section>"""


def build_pdf(path: Path) -> None:
    pages = [
        f"""<h1>🛒 AcmeCart API Handbook</h1>
<p class="lead">Version 2.4 · Owner: Platform Team</p>
<h2>🚀 Getting started</h2>
<p>All requests go to the base URL <code>https://api.acmecart.example/v2</code>. Authenticate every
request with a bearer token in the <code>Authorization</code> header. Tokens are issued by the
Auth Service; see the architecture diagram for how long they stay valid.</p>
<p>Every <code>POST</code> request must send an <code>Idempotency-Key</code> header (a UUID) so
retries never create duplicate orders. Keys are remembered for 24 hours.</p>
<h2>🏗️ Architecture</h2>
<img src="{data_uri(architecture_diagram())}" style="width:100%">
<p class="cap">Figure 1: High-level architecture.</p>""",

        f"""<h2>📊 Performance</h2>
<img src="{data_uri(latency_chart())}" style="width:100%">
<p class="cap">Figure 2: P95 latency per endpoint.</p>
<h2>🔢 Status codes</h2>
<table>
<tr><th>Code</th><th>Meaning</th><th>What the client should do</th></tr>
<tr><td>200</td><td>OK</td><td>Use the response body.</td></tr>
<tr><td>201</td><td>Created</td><td>Read the new resource ID from the <code>Location</code> header.</td></tr>
<tr><td>400</td><td>Bad Request</td><td>Fix the payload; the <code>errors</code> array lists invalid fields.</td></tr>
<tr><td>401</td><td>Unauthorized</td><td>Refresh the bearer token and retry once.</td></tr>
<tr><td>409</td><td>Conflict</td><td>The Idempotency-Key was reused with a different payload; do not retry.</td></tr>
<tr><td>429</td><td>Too Many Requests</td><td>Wait for the number of seconds in the <code>Retry-After</code> header.</td></tr>
<tr><td>503</td><td>Service Unavailable</td><td>Retry with exponential backoff, at most 5 attempts.</td></tr>
</table>
<h2>✅ Do / ❌ Don't</h2>
<ul>
<li>✅ Do paginate list endpoints with <code>?cursor=</code>; the maximum page size is 200 items.</li>
<li>✅ Do send prices in the smallest currency unit (paise / cents) as integers.</li>
<li>❌ Don't poll order status more than once every 10 seconds — subscribe to the <code>order.updated</code> webhook instead.</li>
<li>⚠️ Webhooks are signed with HMAC-SHA256; reject any request whose signature does not match.</li>
</ul>""",

        """<h2>📰 Release notes</h2>
<div class="cols">
<h3>v2.3 (March)</h3>
<p>Added cursor-based pagination to all list endpoints and deprecated offset pagination.
Offset pagination will be removed in v3.0.</p>
<p>Introduced the <code>order.updated</code> webhook so clients no longer need to poll.</p>
<h3>v2.4 (June)</h3>
<p>Payments moved to a dedicated service, which explains the higher latency of
<code>POST /payments</code>. Added partial refunds through <code>POST /refunds</code>
with an <code>amount</code> field.</p>
<p>🎉 The sandbox environment now resets every Sunday at 00:00 UTC.</p>
</div>""",
    ]
    html_pages = [page(b, i) for i, b in enumerate(pages, 1)]
    # Last page: a "scanned" appendix — only an image, no text layer
    html_pages.append(f'<section class="page scan"><img src="{data_uri(scanned_page())}"></section>')
    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>
@page {{ size: A4; margin: 0; }}
body {{ font-family: 'Noto Sans', 'DejaVu Sans', 'Noto Color Emoji', sans-serif; margin: 0; color: #222; }}
.page {{ position: relative; height: 297mm; padding: 22mm 18mm; box-sizing: border-box; page-break-after: always; }}
.page:last-child {{ page-break-after: auto; }}
.hdr, .ftr {{ position: absolute; left: 18mm; right: 18mm; font-size: 9pt; color: #888; }}
.hdr {{ top: 8mm; border-bottom: 1px solid #ccc; }} .ftr {{ bottom: 8mm; border-top: 1px solid #ccc; }}
h1 {{ font-size: 24pt; }} h2 {{ font-size: 15pt; margin-top: 18px; }} .lead {{ color: #666; }}
.cap {{ font-size: 9pt; color: #666; text-align: center; }}
table {{ border-collapse: collapse; width: 100%; font-size: 10pt; }}
td, th {{ border: 1px solid #999; padding: 5px; text-align: left; }} th {{ background: #eee; }}
.cols {{ column-count: 2; column-gap: 10mm; font-size: 10.5pt; }}
.scan {{ padding: 0; }} .scan img {{ display: block; width: 210mm; height: 296mm; }}
</style></head><body>{''.join(html_pages)}</body></html>"""
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "handbook.html"
        src.write_text(html, encoding="utf-8")
        subprocess.run(["google-chrome", "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={path}", src.as_uri()], check=True, capture_output=True)


# ---------------- DOCX ----------------

def build_docx(path: Path) -> None:
    doc = Document()
    doc.add_heading("🧭 AcmeCart Deployment Playbook", 0)
    doc.add_paragraph("Sample test document · Fictional company · Owner: Release Engineering")

    doc.add_heading("🛠️ Prerequisites", 1)
    for item in ("Access to the acme CLI version 3.2 or newer.",
                 "A valid deployment token (run acme login once per day).",
                 "Green CI on the main branch — all unit and integration tests passing."):
        doc.add_paragraph(item, style="List Bullet")

    doc.add_heading("🚦 Release process", 1)
    for step in ("Create a release tag in the form vMAJOR.MINOR.PATCH, for example v2.4.1.",
                 "Deploy the tag to staging and run the smoke-test suite (about 8 minutes).",
                 "Start a canary in production with 10% of traffic.",
                 "Watch the canary for 30 minutes (see the decision chart below).",
                 "Roll out to 100% and announce the release in #releases."):
        doc.add_paragraph(step, style="List Number")
    doc.add_picture(io.BytesIO(rollback_flowchart()), width=Inches(6))
    doc.add_paragraph("Figure: canary decision.")

    doc.add_heading("🌍 Environments", 1)
    rows = [("Environment", "URL", "Approvals needed"),
            ("dev", "https://dev.acmecart.example", "0"),
            ("staging", "https://staging.acmecart.example", "1 (any engineer)"),
            ("prod", "https://acmecart.example", "2 (including one team lead)")]
    table = doc.add_table(rows=len(rows), cols=3)
    table.style = "Table Grid"
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            table.cell(r, c).text = val

    doc.add_heading("🚨 Status legend", 1)
    doc.add_paragraph("🟢 Healthy · 🟡 Degraded · 🔴 Down. "
                      "Page the on-call engineer if a service stays 🔴 for more than 5 minutes.")
    p = doc.add_paragraph()
    p.add_run("⚠️ Freeze rule: ").bold = True
    p.add_run("never deploy to production on Fridays after 3 PM or during the last week of December.")

    doc.add_heading("🧯 Rollback", 1)
    doc.add_paragraph("Roll back with acme rollback --env prod --to <previous-tag>. "
                      "A rollback takes about 4 minutes and needs no approval.")

    doc.add_heading("📟 Common errors", 1)
    doc.add_paragraph("The screenshot below shows the most common deployment failure and its fix.")
    doc.add_picture(io.BytesIO(terminal_screenshot()), width=Inches(6))
    doc.save(path)


# ---------------- XLSX ----------------

ORDERS = [
    # region, order_id, customer, product, category, units, unit_price, order_date, status
    ("North", "ORD-1001", "Zeta Retail", "Wireless Mouse", "Accessories", 120, 499.0, "2026-01-14", "delivered"),
    ("North", "ORD-1002", "Zeta Retail", "Mechanical Keyboard", "Accessories", 40, 3499.0, "2026-01-28", "delivered"),
    ("North", "ORD-1003", "Pine Stores", "27in Monitor", "Displays", 15, 18999.0, "2026-02-03", "delivered"),
    ("North", "ORD-1004", "Pine Stores", "USB-C Hub", "Accessories", 200, 1299.0, "2026-02-19", "returned"),
    ("North", "ORD-1005", "Orbit Mart", "Laptop Stand", "Accessories", 85, 899.0, "2026-03-07", "delivered"),
    ("South", "ORD-2001", "Vista Tech", "27in Monitor", "Displays", 30, 18999.0, "2026-01-09", "delivered"),
    ("South", "ORD-2002", "Vista Tech", "34in Ultrawide", "Displays", 12, 42999.0, "2026-02-11", "delivered"),
    ("South", "ORD-2003", "Nova Office", "Mechanical Keyboard", "Accessories", 60, 3499.0, "2026-02-25", "delivered"),
    ("South", "ORD-2004", "Nova Office", "Webcam 4K", "Peripherals", 45, 5499.0, "2026-03-18", "pending"),
    ("South", "ORD-2005", "Vista Tech", "Wireless Mouse", "Accessories", 300, 499.0, "2026-03-29", "delivered"),
    ("East", "ORD-3001", "Delta Supplies", "Webcam 4K", "Peripherals", 25, 5499.0, "2026-01-22", "delivered"),
    ("East", "ORD-3002", "Delta Supplies", "Laptop Stand", "Accessories", 150, 899.0, "2026-02-14", "delivered"),
    ("East", "ORD-3003", "Harbor Goods", "34in Ultrawide", "Displays", 8, 42999.0, "2026-03-02", "cancelled"),
    ("East", "ORD-3004", "Harbor Goods", "USB-C Hub", "Accessories", 110, 1299.0, "2026-03-21", "delivered"),
    ("West", "ORD-4001", "Summit Co", "Laptop Stand", "Accessories", 95, 899.0, "2026-01-30", "delivered"),
    ("West", "ORD-4002", "Summit Co", "27in Monitor", "Displays", 22, 18999.0, "2026-02-08", "delivered"),
    ("West", "ORD-4003", "Lumen Works", "Wireless Mouse", "Accessories", 180, 499.0, "2026-02-27", "returned"),
    ("West", "ORD-4004", "Lumen Works", "Mechanical Keyboard", "Accessories", 70, 3499.0, "2026-03-12", "delivered"),
    ("West", "ORD-4005", "Summit Co", "Webcam 4K", "Peripherals", 35, 5499.0, "2026-03-25", "pending"),
]

PRODUCTS = [
    ("Wireless Mouse", "Accessories", 499.0, 320.0, "SKU-WM-01", 1450),
    ("Mechanical Keyboard", "Accessories", 3499.0, 2100.0, "SKU-MK-02", 380),
    ("27in Monitor", "Displays", 18999.0, 14200.0, "SKU-MN-27", 95),
    ("34in Ultrawide", "Displays", 42999.0, 33500.0, "SKU-MN-34", 28),
    ("USB-C Hub", "Accessories", 1299.0, 740.0, "SKU-UH-03", 610),
    ("Laptop Stand", "Accessories", 899.0, 410.0, "SKU-LS-04", 820),
    ("Webcam 4K", "Peripherals", 5499.0, 3850.0, "SKU-WC-4K", 160),
]


def build_xlsx(path: Path) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Font
    from openpyxl.utils import get_column_letter

    wb = Workbook()

    # --- Sheet 1: Orders. Title rows above the header, merged region cells, messy types ---
    ws = wb.active
    ws.title = "Orders FY26"
    ws["A1"] = "AcmeCart — Order register FY2026 (sample data)"
    ws["A1"].font = Font(bold=True, size=14)
    ws["A2"] = "Amounts in INR. Generated for ingestion testing."
    # row 3 stays blank — the real header is row 4
    header = ["Region", "Order ID", "Customer", "Product", "Category",
              "Units", "Unit Price", "Order Date", "Status", "Revenue"]
    for c, name in enumerate(header, 1):
        cell = ws.cell(row=4, column=c, value=name)
        cell.font = Font(bold=True)

    row = 5
    for i, (region, oid, cust, product, cat, units, price, date, status) in enumerate(ORDERS):
        ws.cell(row=row, column=2, value=oid)
        ws.cell(row=row, column=3, value=f" {cust} ")          # trailing/leading spaces
        ws.cell(row=row, column=4, value=product)
        ws.cell(row=row, column=5, value=cat)
        # every third row stores Units as text, like a real export
        ws.cell(row=row, column=6, value=str(units) if i % 3 == 0 else units)
        ws.cell(row=row, column=7, value=price)
        # mixed date formats: some ISO strings, some real dates
        from datetime import date as _date
        y, m, dd = (int(x) for x in date.split("-"))
        ws.cell(row=row, column=8, value=date if i % 2 == 0 else _date(y, m, dd))
        ws.cell(row=row, column=9, value=status)
        # formula column: openpyxl writes the formula; the cached value is filled in below
        ws.cell(row=row, column=10, value=f"=F{row}*G{row}")
        row += 1

    # Region written once per group, then merged down (classic spreadsheet style)
    start = 5
    for region in ("North", "South", "East", "West"):
        n = sum(1 for o in ORDERS if o[0] == region)
        ws.cell(row=start, column=1, value=region)
        ws.merge_cells(start_row=start, start_column=1, end_row=start + n - 1, end_column=1)
        start += n
    for c in range(1, len(header) + 1):
        ws.column_dimensions[get_column_letter(c)].width = 18

    # --- Sheet 2: Product catalog (clean, header in row 1) ---
    ws2 = wb.create_sheet("Product Catalog")
    ws2.append(["Product", "Category", "List Price", "Cost", "SKU", "Stock"])
    for cell in ws2[1]:
        cell.font = Font(bold=True)
    for p in PRODUCTS:
        ws2.append(list(p))

    # --- Sheet 3: free-text notes, no table at all ---
    ws3 = wb.create_sheet("Notes")
    for line in [
        "Data quality notes for the FY26 order register",
        "",
        "Revenue is Units × Unit Price and excludes GST.",
        "Returned and cancelled orders are kept in the register but must be excluded from revenue reporting.",
        "The North region was onboarded in January 2026, so it has no data before that.",
        "Contact: analytics@acmecart.example for corrections.",
    ]:
        ws3.append([line])
    ws3.column_dimensions["A"].width = 100

    wb.save(path)

    # Formula cells have no cached value until a spreadsheet app computes them. LibreOffice
    # (headless) recalculates and saves, so pandas can read Revenue with data_only=True.
    if soffice := _which("soffice") or _which("libreoffice"):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([soffice, "--headless", "--convert-to", "xlsx", "--outdir", tmp, str(path)],
                           check=True, capture_output=True, timeout=180)
            converted = Path(tmp) / path.name
            if converted.exists():
                path.write_bytes(converted.read_bytes())
    else:
        print("  note: LibreOffice not found — the Revenue formula column has no cached values; "
              "the loader will compute it from Units × Unit Price instead.")


def _which(name: str) -> str | None:
    from shutil import which
    return which(name)


# Where each fact lives — the answer key for golden questions
FACTS = [
    ("pdf", "text", "Base URL is https://api.acmecart.example/v2; Idempotency-Key remembered 24 hours"),
    ("pdf", "image: architecture diagram", "Gateway rate limit 100 req/min; JWT expires in 15 min; Redis TTL 5 min"),
    ("pdf", "image: bar chart", "Slowest endpoint: POST /payments, P95 610 ms"),
    ("pdf", "table", "409 = Idempotency-Key reused with a different payload, don't retry; 503 = backoff, max 5 attempts"),
    ("pdf", "emoji list", "Max page size 200; don't poll more than once every 10 s; webhooks signed with HMAC-SHA256"),
    ("pdf", "two-column text", "Offset pagination removed in v3.0; partial refunds via POST /refunds; sandbox resets Sundays 00:00 UTC"),
    ("pdf", "scanned page (image only)", "Sev-1 ack within 15 min; escalate after 30 min; postmortem within 5 business days"),
    ("pdf", "header/footer (noise)", "'AcmeCart Inc. — Internal use only' on every page"),
    ("docx", "numbered list", "Canary starts at 10% of traffic, watched for 30 minutes; smoke tests ~8 min"),
    ("docx", "image: flowchart", "Canary error rate above 2% → automatic rollback + page on-call"),
    ("docx", "table", "prod needs 2 approvals (incl. one team lead); staging needs 1"),
    ("docx", "emoji text", "Page on-call if a service is 🔴 for more than 5 minutes; no Friday deploys after 3 PM"),
    ("docx", "image: terminal screenshot", "ERROR ACME-4011 = deployment token expired; fix: acme login --refresh"),
    ("xlsx", "sheet 'Orders FY26' (aggregation)", "19 orders; revenue = Units × Unit Price; needs SQL, not retrieval"),
    ("xlsx", "sheet 'Product Catalog' (lookup)", "SKU-MN-34 = 34in Ultrawide, list price 42999, stock 28"),
    ("xlsx", "sheet 'Notes' (free text)", "Returned/cancelled orders excluded from revenue; North onboarded Jan 2026"),
]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    want = set(sys.argv[1:]) or {"pdf", "docx", "xlsx"}
    if "pdf" in want:
        build_pdf(OUT / "acmecart_api_handbook.pdf")
    if "docx" in want:
        build_docx(OUT / "acmecart_deployment_playbook.docx")
    if "xlsx" in want:
        build_xlsx(OUT / "acmecart_sales_fy26.xlsx")
    print("Wrote:", *(p.name for p in sorted(OUT.glob("acmecart_*"))))
