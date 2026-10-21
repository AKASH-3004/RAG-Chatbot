"""Persist eval runs: one JSON file per run, plus a row in history.csv for comparing experiments."""
import csv
import json
from datetime import datetime
from pathlib import Path


EVAL_DIR = Path(__file__).parent
RESULTS_DIR = EVAL_DIR / "results"
HISTORY = RESULTS_DIR / "history.csv"


def save(label: str, meta: dict, summary: dict, types: dict, rows: list[dict]) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = RESULTS_DIR / f"{stamp}_{label}.json"
    out.write_text(json.dumps({**meta, "summary": summary, "by_type": types, "rows": rows},
                              indent=2, ensure_ascii=False), encoding="utf-8")

    index = meta["index"].get("meta", {})
    record = {
        "timestamp": stamp, "label": label, "mode": meta["mode"],
        "chunking": index.get("chunking"), "chunk_size": index.get("chunk_size"), "overlap": index.get("overlap"),
        "max_tokens": index.get("max_tokens"), "headers": index.get("headers"), "index_chunks": meta["index"]["chunks"],
        "retrieval": meta["settings"]["retrieval"], "lexical_backend": meta["settings"]["lexical_backend"],
        "reranker": meta["settings"]["reranker"] or "",
        "dynamic_k_margin": meta["settings"]["dynamic_k_margin"] if meta["settings"]["dynamic_k"] else "",
        "context_steps": "+".join(step for step in ("expand_parents", "dedup", "merge_adjacent", "compress")
                                  if meta["settings"][step]),
        "compress_margin": meta["settings"]["compress_margin"] if meta["settings"]["compress"] else "",
        "prompt_style": meta["settings"]["prompt_style"],
        "top_k": meta["settings"]["top_k"], "model": meta["settings"]["model"],
        **{k: round(v, 4) if isinstance(v, float) else v for k, v in summary.items()},
    }
    new_file = not HISTORY.exists()
    if not new_file:
        # Columns differ between retrieval-only and full runs; union them so the CSV stays rectangular
        with HISTORY.open(encoding="utf-8") as f:
            old_rows = list(csv.DictReader(f))
        fields = list(dict.fromkeys([*(old_rows[0].keys() if old_rows else []), *record]))
        with HISTORY.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows([*old_rows, record])
    else:
        with HISTORY.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(record))
            w.writeheader()
            w.writerow(record)
    return out
