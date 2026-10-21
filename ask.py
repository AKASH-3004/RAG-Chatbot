"""Usage: python ask.py "your question" """
import sys

from rag.logger import fmt_seconds
from rag.pipeline import answer, warm_up

if len(sys.argv) < 2:
    raise SystemExit('Usage: python ask.py "your question"')

warm = warm_up()  # load models first, so the timings below are the query itself
print("Warm-up: " + " | ".join(f"{k}={fmt_seconds(v)}" for k, v in warm.items()))
result = answer(" ".join(sys.argv[1:]))

if result.route == "sql":
    print("\n=== SQL (spreadsheet aggregation) ===")
    print(result.sql["query"])
    for row in result.sql["rows"][:10]:
        print("  ", row)
print("\n=== Retrieved chunks ===")
for c in result.chunks:
    print(f"[{c.score:.3f}] {c.chunk_id}: {c.text[:100]}...")
print("\n=== Answer ===")
print(result.answer)
print("\nTimings: " + " | ".join(f"{k.removesuffix('_s')}={fmt_seconds(v)}" for k, v in result.timings_s.items()))
print(f"Tokens: {result.usage}")
