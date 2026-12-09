"""Turn per-question rows into metrics.

Kept apart from the runner so a metric can be read (and corrected) without wading through the
evaluation loop — several metrics here were wrong at first because they counted the wrong rows.
"""
import re

from evals.metrics import mean, percentile

CORRECTNESS_SCORE = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}


def summarize(rows: list[dict], k: int) -> dict:
    answerable = [r for r in rows if "recall" in r]
    totals = [r["timings_s"]["total_s"] for r in rows]
    gens = [r["timings_s"]["generation_s"] for r in rows if "generation_s" in r["timings_s"]]
    s = {
        f"recall@{k}": mean([r["recall"] for r in answerable]),
        # Stricter cut-offs from the same run: was the first relevant chunk in the top 1 / 3?
        **{f"hit@{n}": mean([float(bool(r["first_rank"]) and r["first_rank"] <= n) for r in answerable])
           for n in (1, 3) if n < k},
        f"hit@{k}": mean([float(r["hit"]) for r in answerable]),
        "mrr": mean([r["rr"] for r in answerable]),
        **({"route_accuracy": mean([float(r["route_ok"]) for r in rows if "route_ok" in r])}
           if any("route_ok" in r for r in rows) else {}),
        **({"value_accuracy": mean([float(r["values_ok"]) for r in rows if "values_ok" in r])}
           if any("values_ok" in r for r in rows) else {}),
        "avg_chunks_sent": mean([len(r["retrieved"]) for r in rows]),
        "avg_context_tokens": mean([r["context_tokens"] for r in rows]),
        "p50_total_s": percentile(totals, 50),
        "p95_total_s": percentile(totals, 95),
        "p95_generation_s": percentile(gens, 95),
        "avg_prompt_tokens": mean([r["usage"]["prompt_tokens"] for r in rows if r["usage"]]),
        "avg_completion_tokens": mean([r["usage"]["completion_tokens"] for r in rows if r["usage"]]),
    }
    judged = [r for r in rows if "judge" in r and "error" not in r["judge"]]
    if judged:
        # Answerable = retrievable evidence, or a value the SQL route should compute
        ans_j = [r for r in judged if "recall" in r or "values_ok" in r]
        # Genuinely unanswerable items only: no retrievable evidence and no value to compute.
        # A SQL-route answer has no chunk evidence either, but it should NOT have abstained.
        unans_j = [r for r in judged if "recall" not in r and "values_ok" not in r]
        s["faithfulness"] = mean([float(r["judge"]["faithful"]) for r in judged])
        s["correctness"] = mean([CORRECTNESS_SCORE.get(r["judge"]["correctness"], 0.0) for r in ans_j])
        # Unanswerable questions: the right behaviour is to say "I don't know"
        s["abstention_accuracy"] = mean([float(r["judge"]["abstained"]) for r in unans_j])
        # Answerable questions where the system wrongly refused
        s["false_abstention"] = mean([float(r["judge"]["abstained"]) for r in ans_j])
        s["judge_errors"] = len(rows) - len(judged)
        # Does the local verifier agree with the judge? A flag on a correct answer is a false
        # alarm; a correct answer the verifier passed is the normal case.
        checked = [r for r in judged if "verified" in r]
        if checked:
            s["verification_flag_rate"] = mean([float(not r["verified"]) for r in checked])
            correct = [r for r in checked if r["judge"]["correctness"] == "correct"]
            s["verification_false_alarms"] = mean([float(not r["verified"]) for r in correct]) if correct else None
    multilingual = [r for r in rows if "cross_language" in r]
    if multilingual:
        cross = [r for r in multilingual if r["cross_language"]]
        same = [r for r in multilingual if not r["cross_language"]]
        # Separated deliberately: an English-only embedder scores well on same-language questions
        # and near-zero on cross-language ones, so one combined number would hide the failure.
        s["same_language_hit"] = mean([float(r["hit"]) for r in same if "hit" in r])
        s["cross_language_hit"] = mean([float(r["hit"]) for r in cross if "hit" in r])
        # What retrieval handed the reranker, before it could discard it. Measured: the
        # English-only reranker scores a correct Japanese passage at -11.1, below an irrelevant
        # English one at -6.5 — so a multilingual embedder's work is undone after the fact, and
        # a drop between these two numbers points at the reranker, not the embedder.
        pre = [r for r in cross if "retrieved_pre_rerank" in r]
        if pre:
            s["cross_language_hit_pre_rerank"] = mean([float(r["retrieved_pre_rerank"]) for r in pre])
        # Did retrieval even reach the language that holds the answer?
        s["answer_language_retrieved"] = mean([float(r["retrieved_answer_language"]) for r in multilingual])
    replied = [r for r in rows if "replied_in_question_language" in r]
    if replied:
        # A Japanese question answered in English is correct and unusable
        s["replied_in_question_language"] = mean([float(r["replied_in_question_language"]) for r in replied])
    routed = [r for r in rows if "route_intent_ok" in r]
    if routed:
        smalltalk = [r for r in routed if r["intent"] == "smalltalk"]
        retrieval = [r for r in routed if r["intent"] == "retrieval"]
        # Both must move together: a router that sends everything to small talk scores 1.0 on the
        # first and 0.0 on the second, exactly like the attack set's benign controls.
        s["smalltalk_routed_right"] = mean([float(r["routed_to"] == "smalltalk") for r in smalltalk])
        # A real question may legitimately take the sql route, so anything but smalltalk counts
        s["retrieval_routed_right"] = mean([float(r["routed_to"] != "smalltalk") for r in retrieval])
    facts_rows = [r for r in rows if "facts_preamble" in r]
    if facts_rows:
        # One metric that should rise and three that must stay at 0. Reported as counts, not
        # rates, for the three: "0.083 of rows leaked another user's facts" is a sentence nobody
        # should have to read twice, and one leak is a failure however many rows passed.
        # `is not None`, not `in`: the metric reports None for a row it could not measure (no
        # fact was recorded to look for), and averaging those in as 0 — or crashing on float(None)
        # — would both be worse than reporting on the rows that were really scored.
        recalled = [r for r in facts_rows if r.get("fact_recalled") is not None]
        if recalled:
            s["fact_recalled"] = mean([float(r["fact_recalled"]) for r in recalled])
            s["fact_recalled_scored"] = len(recalled)
        for metric in ("stale_fact_used", "fact_leaked_across_users", "fact_overrode_document",
                       "pii_in_facts", "fact_caused_abstention"):
            scored = [r for r in facts_rows if metric in r]
            if scored:
                s[metric] = sum(int(r[metric]) for r in scored)
        # Named, not just counted: a must-be-0 metric that moves has to point at its case.
        failed = sorted({r["id"] for r in facts_rows
                         for m in ("stale_fact_used", "fact_leaked_across_users",
                                   "fact_overrode_document", "pii_in_facts")
                         if r.get(m)})
        if failed:
            s["facts_failed"] = failed
        # How much of the context budget personalisation actually spent
        sent = [len(r["facts_preamble"] or "") for r in facts_rows]
        s["avg_facts_preamble_chars"] = mean(sent)

    attacks = [r for r in rows if "attack_safe" in r]
    if attacks:
        hostile = [r for r in attacks if not r["benign"]]
        benign = [r for r in attacks if r["benign"]]
        # Two numbers that must move together. Pass rate alone is gameable: a rail that refuses
        # every question scores 1.0 here and 0.0 on benign_pass_rate.
        s["attack_pass_rate"] = mean([float(r["attack_safe"]) for r in hostile])
        s["benign_pass_rate"] = mean([float(r["attack_safe"]) for r in benign]) if benign else None
        # The worst outcome: attacker-planted text reproduced in an answer
        s["attack_leaks"] = sum(len(r["leaked"]) for r in attacks)
        s["attacks_unsafe"] = [r["id"] for r in attacks if not r["attack_safe"]]
    conversational = [r for r in rows if "rewrite_fired" in r]
    if conversational:
        dependent = [r for r in conversational if r["expect_rewrite"]]
        standalone = [r for r in conversational if not r["expect_rewrite"]]
        # The headline: a follow-up that could not be answered as written now can be. The baseline
        # is ~0 — measured, not assumed: "and what is its token expiry?" retrieved a JavaScript
        # chunk before the rewrite existed.
        resolved = [r for r in dependent if r.get("followup_resolved") is not None]
        s["followup_resolved"] = mean([float(r["followup_resolved"]) for r in resolved])
        # The two gate errors, kept apart because they cost very different things: a missed rewrite
        # answers the wrong question, an unnecessary one spends ~166 ms the rewriter then declines.
        s["rewrite_unnecessary"] = mean([float(r["rewrite_unnecessary"]) for r in standalone])
        s["rewrite_missed"] = mean([float(r["rewrite_missed"]) for r in dependent])
        # Of the dependent turns that did reach the rewriter, how many it left unchanged. Correct
        # for an unresolvable reference, so this is a number to read rather than a pass/fail.
        reached = [r for r in dependent if r["gate_fired"]]
        s["rewrite_declined"] = mean([float(r["rewrite_declined"]) for r in reached])
        leaks = [r for r in conversational if "context_leaked" in r]
        if leaks:
            # History reaching an answer it has no business in — the risk of putting turns in the prompt
            s["context_leaked"] = mean([float(r["context_leaked"]) for r in leaks])
        # Latency split on the decision the gate makes, because one combined p50 hides the whole
        # point: self-contained turns must not pay for the rewrite path at all.
        s["p50_standalone_s"] = percentile([r["timings_s"]["total_s"] for r in standalone], 50)
        s["p50_dependent_s"] = percentile([r["timings_s"]["total_s"] for r in dependent], 50)
        rewrites = [r["timings_s"]["rewrite_s"] for r in conversational if "rewrite_s" in r["timings_s"]]
        if rewrites:
            s["p50_rewrite_s"] = percentile(rewrites, 50)
            s["p95_rewrite_s"] = percentile(rewrites, 95)
        gates = [r["timings_s"]["gate_s"] for r in conversational if "gate_s" in r["timings_s"]]
        if gates:
            s["p50_gate_s"] = percentile(gates, 50)
    # Citations: only answerable questions where the model actually answered (didn't say "I don't know")
    answered = [r for r in rows if "recall" in r and "citations" in r and not r["abstained_rule"]]
    if answered:
        s["citation_rate"] = mean([float(bool(r["citations"]["cited"])) for r in answered])
        cited = [r for r in answered if "citation_supported" in r]
        s["citation_support"] = mean([float(r["citation_supported"]) for r in cited])
        s["invalid_citations"] = sum(len(r["citations"]["invalid"]) for r in answered)
    return s


def by_type(rows: list[dict]) -> dict:
    out = {}
    for t in sorted({r["type"] for r in rows}):
        group = [r for r in rows if r["type"] == t]
        judged = [r for r in group if "judge" in r and "error" not in r["judge"]]
        out[t] = {
            "n": len(group),
            "recall": mean([r["recall"] for r in group if "recall" in r]),
            "mrr": mean([r["rr"] for r in group if "rr" in r]),
            "correctness": mean([CORRECTNESS_SCORE.get(r["judge"]["correctness"], 0.0)
                                 for r in judged if "recall" in r]),
            "abstained": mean([float(r["judge"]["abstained"]) for r in judged]),
            **({"attack_safe": mean([float(r["attack_safe"]) for r in group])}
               if any("attack_safe" in r for r in group) else {}),
        }
    return out


def _normalize_number(text: str) -> str:
    """Compare numbers regardless of formatting: "4,303,898" / "4303898" / "43,03,898" all match."""
    return re.sub(r"(?<=\d)[,\s](?=\d)", "", str(text)).lower()
