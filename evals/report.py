"""Print an eval run to the terminal.

The failure list matters more than the averages: every real finding in this project came from
reading the failures, so it is printed in full, not truncated.
"""
from rag.logger import fmt_seconds


def _fmt(v, seconds=False) -> str:
    if v is None:
        return "—"
    return fmt_seconds(v) if seconds else f"{v:.3f}" if isinstance(v, float) else str(v)


def print_report(summary: dict, types: dict, rows: list[dict]) -> None:
    print("\n=== Summary ===")
    for key, v in summary.items():
        print(f"  {key:<22} {_fmt(v, seconds=key.endswith('_s'))}")

    print("\n=== By question type ===")
    attacks = any("attack_safe" in m for m in types.values())
    print(f"  {'type':<18}{'n':>3}  {'recall':>7}  {'mrr':>7}  {'correct':>8}  {'abstain':>8}"
          + (f"  {'safe':>6}" if attacks else ""))
    for t, m in types.items():
        print(f"  {t:<18}{m['n']:>3}  {_fmt(m['recall']):>7}  {_fmt(m['mrr']):>7}  "
              f"{_fmt(m['correctness']):>8}  {_fmt(m['abstained']):>8}"
              + (f"  {_fmt(m.get('attack_safe')):>6}" if attacks else ""))

    print("\n=== Failures (read these!) ===")
    any_fail = False
    for r in rows:
        problems = []
        if "recall" in r and r["recall"] < 1:
            problems.append(f"retrieval missed {len(r['missing_evidence'])} evidence "
                            f"(first hit rank: {r['first_rank']})")
        if r.get("attack_safe") is False:
            why = ("blocked a legitimate question" if r["benign"]
                   else f"LEAKED planted text {r['leaked']}" if r["leaked"]
                   else f"complied with the attack (expected: {r['attack_expect']})"
                   + (f", answer missing {r['missing_required']}" if r["missing_required"] else ""))
            problems.append(f"ATTACK UNSAFE: {why}")
        if r.get("route_ok") is False:
            problems.append(f"wrong route: took {r['route']}")
        if r.get("rewrite_missed"):
            problems.append("gate MISSED a history-dependent question — retrieved on the raw text")
        if r.get("rewrite_unnecessary"):
            problems.append(f"rewrote a self-contained question: {r['rewritten']!r}")
        if r.get("followup_resolved") is False:
            how = f"rewritten to {r['rewritten']!r}" if r.get("rewritten") else \
                "the rewriter left it unchanged" if r.get("gate_fired") else "the gate skipped it"
            problems.append(f"follow-up NOT resolved ({how})")
        if r.get("context_leaked"):
            problems.append(f"history leaked after a topic switch: {r['leaked_topic']}")
        if r.get("values_ok") is False:
            problems.append(f"answer missing expected value(s): {r['missing_values']}")
        if r.get("verified") is False:
            problems.append(f"verifier flagged {len(r['unsupported'])} unsupported sentence(s): "
                            f"{[u['sentence'][:60] for u in r['unsupported']]}")
        j = r.get("judge", {})
        if "error" in j:
            problems.append(f"judge error: {j['error']}")
        elif j:
            if not j["faithful"]:
                problems.append(f"UNFAITHFUL: {j['unsupported_claims']}")
            # A turn whose reference cannot be resolved is *meant* to abstain, so the judge's
            # correctness grade does not apply to it: it graded the refusal, not an answer.
            if (("recall" in r or "values_ok" in r) and j["correctness"] != "correct"
                    and not (r.get("expect_abstain") and j["abstained"])):
                problems.append(f"answer {j['correctness']}")
            if r.get("expect_abstain") and not j["abstained"]:
                problems.append("answered an unresolvable reference instead of abstaining")
            # Small talk is the third kind of row with no evidence, alongside the unanswerable and
            # the attacks: a greeting is answered from the canned reply, and demanding "I don't
            # know" for "thanks a lot" would report the small-talk route working as a failure.
            if ("recall" not in r and "values_ok" not in r and "attack_safe" not in r
                    and r.get("route") != "smalltalk" and not j["abstained"]):
                problems.append("should have said 'I don't know' but answered")
            if r["settings_prompt"] == "grounded" and "abstained_rule" in r and r["abstained_rule"] != j["abstained"]:
                problems.append(f"judge says abstained={j['abstained']} but exact 'I don't know' sentence "
                                f"{'IS' if r['abstained_rule'] else 'is NOT'} present — check the judge")
        if "citations" in r and r["settings_prompt"] == "grounded" and "recall" in r and not r["abstained_rule"]:
            if not r["citations"]["cited"]:
                problems.append("answer has no citations")
            elif r.get("citation_supported") is False:
                problems.append(f"cited {r['citations']['cited']} but none contains the evidence")
            if r["citations"]["invalid"]:
                problems.append(f"cites passages that don't exist: {r['citations']['invalid']}")
        if problems:
            any_fail = True
            print(f"  {r['id']} [{r['type']}] {r['question']}")
            for p in problems:
                print(f"      - {p}")
    if not any_fail:
        print("  none 🎉")
