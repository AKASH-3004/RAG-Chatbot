"""Usage: python ask.py "your question" """
import sys

from rag.logger import fmt_seconds
from rag.pipeline import answer

if len(sys.argv) < 2:
    raise SystemExit('Usage: python ask.py "your question"')

result = answer(" ".join(sys.argv[1:]))

print("\n=== Retrieved chunks ===")
for c in result.chunks:
    print(f"[{c.score:.3f}] {c.chunk_id}: {c.text[:100]}...")
print("\n=== Answer ===")
print(result.answer)
print("\nTimings: " + " | ".join(f"{k.removesuffix('_s')}={fmt_seconds(v)}" for k, v in result.timings_s.items()))
print(f"Tokens: {result.usage}")
