# One image for every Python service — API, Celery worker, beat and the Streamlit UI.
#
# They share a codebase, a config module and a warm-up, so four images would be four copies of the
# same 2 GB of PyTorch and sentence-transformers differing only in their command. The command is
# what compose overrides.
#
# Two stages: the builder compiles wheels, the runtime gets only the installed venv. That keeps
# build toolchains (gcc, python3-dev) out of the shipped image.

# ---------------------------------------------------------------- builder
FROM python:3.12-slim AS builder

# gcc and python3-dev build the few packages without a manylinux wheel for this platform.
# Pinned to the slim base's apt; this layer is cached unless requirements.txt changes.
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc python3-dev \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# CPU-only torch, installed *first* and from its own index — the default PyPI wheel pulls the CUDA
# runtime and is ~2 GB against ~200 MB here. There is no GPU in this stack, so the CUDA build is
# pure image size. Installing it before requirements.txt means sentence-transformers finds torch
# already satisfied and does not drag the CUDA one in behind it.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt


# ---------------------------------------------------------------- runtime
FROM python:3.12-slim

# tesseract is not a Python package: rag/loaders.py shells out to the binary for OCR of images
# inside PDFs and DOCX. Without it, IMAGE_MODE=ocr fails at ingest time rather than at build time,
# which is the worst moment to discover a missing dependency.
# libgl1/libglib2.0-0 are pymupdf's runtime libraries.
RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    # sentence-transformers caches models here. A named volume is mounted over it in compose, so
    # the ~130 MB embedder is downloaded once for the whole stack rather than per service start.
    HF_HOME=/home/rag/.cache/huggingface

# A non-root user, and the writable directories created before the drop: the app writes converted
# Markdown, staged uploads and per-day logs under its own root, and a container that cannot write
# them fails at the first request rather than at start.
RUN useradd --create-home --uid 1000 rag \
    && mkdir -p /app/data/raw /app/data/processed /app/data/.uploads /app/data/.cache/images \
                /app/logs /home/rag/.cache/huggingface \
    && chown -R rag:rag /app /home/rag

WORKDIR /app
COPY --chown=rag:rag . .
USER rag

# Documents the port; compose publishes it. The default command is the API, so `docker run` on
# this image alone does the most useful thing.
EXPOSE 8000
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
