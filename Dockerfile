# One image for every Python service — API, Celery worker, beat and the Streamlit UI.
#
# They share a codebase, a config module and a warm-up, so four images would be four copies of the
# same 2 GB of PyTorch and sentence-transformers differing only in their command. The command is
# what compose overrides.
#
# Two stages: the builder compiles wheels, the runtime gets only the installed venv. That keeps
# build toolchains (gcc, python3-dev) out of the shipped image.
#
# Installs with `uv` rather than pip. Measured on this project's own requirements.txt, not taken
# on reputation: a --no-cache build went 360 s -> 265 s (-26%) and the image 3.49 GB -> 2.99 GB
# (-500 MB, because a uv venv carries no pip and no wheel cache). The resolved environment is the
# same package for package — the only difference in a side-by-side diff of 114 packages was pip
# itself — and the suite passes identically inside the uv image (816 passed, 16 skipped).

# ---------------------------------------------------------------- builder
FROM python:3.12-slim AS builder

# gcc and python3-dev build the few packages without a manylinux wheel for this platform.
# Pinned to the slim base's apt; this layer is cached unless requirements.txt changes.
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc python3-dev \
    && rm -rf /var/lib/apt/lists/*

# A single static binary copied from its official image — no installer script piped to a shell,
# and no Python of its own to keep in step with the base image's.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# VIRTUAL_ENV is how `uv pip install` knows which environment to write to; unlike pip it is not
# installed *into* the venv, so being on PATH is not enough to target it.
RUN uv venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    VIRTUAL_ENV=/opt/venv

# CPU-only torch, installed *first* and from its own index — the default PyPI wheel pulls the CUDA
# runtime and is ~2 GB against ~200 MB here. There is no GPU in this stack, so the CUDA build is
# pure image size. Installing it before requirements.txt means sentence-transformers finds torch
# already satisfied and does not drag the CUDA one in behind it.
RUN uv pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN uv pip install -r requirements.txt


# ---------------------------------------------------------------- runtime
FROM python:3.12-slim

# tesseract is not a Python package: rag/loaders.py shells out to the binary for OCR of images
# inside PDFs and DOCX. Without it, IMAGE_MODE=ocr fails at ingest time rather than at build time,
# which is the worst moment to discover a missing dependency.
# libgl1/libglib2.0-0 are pymupdf's runtime libraries.
RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

# uv in the runtime too. It is 60 MB and the image is still 500 MB smaller than the pip one, and
# without it there is no installer at all in the image: a uv venv has no pip, so a one-off
# `uv pip install -r requirements-dev.txt` is the only way to run the suite in a container.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    VIRTUAL_ENV=/opt/venv \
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
