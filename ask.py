"""Ask one question from the terminal.

  python ask.py "your question"
  python ask.py --session notes "What is the rate limit?"   # start a conversation
  python ask.py --session notes "and what is its token expiry?"   # continue it
  python ask.py --session notes --history                   # print the conversation
  python ask.py --session notes --forget                    # delete it

A `--session` name is yours to choose and survives between commands, which is the point: it is how
a follow-up on the command line reaches the turn before it. The API mints ids instead, because
there one client's "notes" must not collide with another's.
"""
import argparse

from rag import memory
from rag.llm import APIError, describe_failure
from rag.logger import fmt_seconds
from rag.pipeline import answer, warm_up
from rag.settings import RagSettings


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="*", help="the question (quote it, or let the shell join the words)")
    ap.add_argument("--session", metavar="NAME",
                    help="keep a conversation under this name, so a follow-up resolves against it")
    ap.add_argument("--history", action="store_true", help="print the conversation and exit")
    ap.add_argument("--forget", action="store_true", help="delete the conversation and exit")
    args = ap.parse_args()

    if (args.history or args.forget) and not args.session:
        raise SystemExit("--history and --forget need a --session to act on.")
    if args.session and not memory.valid_session_id(args.session):
        raise SystemExit("A --session name may only contain letters, digits, '-' and '_' "
                         "(max 128 characters): it becomes a database key.")
    if args.forget:
        print(f"Deleted conversation {args.session!r}." if memory.clear(args.session)
              else f"No conversation named {args.session!r}.")
        return
    if args.history:
        print_history(args.session)
        return
    if not args.question:
        ap.error("a question is required (or use --history / --forget)")

    # Memory is off by default (MEMORY_ENABLED), so --session has to turn it on, exactly as a
    # session_id does on the API: asking for a conversation and silently not getting one is worse
    # than either behaviour on its own.
    settings = RagSettings(memory=True) if args.session else RagSettings()
    warm = warm_up(settings)  # load models first, so the timings below are the query itself
    print("Warm-up: " + " | ".join(f"{k}={fmt_seconds(v)}" for k, v in warm.items()))
    try:
        result = answer(" ".join(args.question), settings, session_id=args.session)
    except APIError as e:
        # A traceback is the wrong answer to "the daily quota is spent": it buries the one
        # sentence that matters under a stack the user cannot act on.
        failure = describe_failure(e)
        raise SystemExit(f"\n{failure.message}") from None

    if result.rewritten:
        # The resolved question is what retrieval searched for, so a bad rewrite has to be visible
        print(f"\nResolved against the conversation: {result.rewritten!r}")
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
    if turns := result.memory.get("turns_used"):
        print(f"\n({turns} earlier turn(s) of {args.session!r} were in the prompt)")
    print("\nTimings: " + " | ".join(f"{k.removesuffix('_s')}={fmt_seconds(v)}"
                                     for k, v in result.timings_s.items()))
    print(f"Tokens: {result.usage}")


def print_history(session: str) -> None:
    turns = memory.turns_of(session)
    if not turns:
        print(f"No conversation named {session!r}.")
        return
    print(f"=== {session} · {len(turns)} turn(s) ===")
    for t in turns:
        print(f"\n[{t.turn_index}] you: {t.question}")
        if t.rewritten:
            print(f"      (searched for: {t.rewritten})")
        print(f"      {t.answer or '(no answer recorded)'}")


if __name__ == "__main__":
    main()
