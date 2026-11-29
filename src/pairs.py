"""training_pair(): MedCaseReasoning row -> {prompt, response} or None.

Design (targets the baseline's failure modes):
- The differential is the authors' own numbered reasoning (the diagnoses
  they considered), with the confirmed final diagnosis ranked #1.
- Every differential entry carries a high-confidence ICD-10-CM code.
  Entries whose diagnosis has no confident code are dropped; a case is
  dropped entirely if its final diagnosis has no confident code, so the
  model never learns a wrong code.
- Evidence is cited by fact ID only. The citation finder links each
  reasoning item's quoted evidence back to the fact (sentence) it came
  from; items with no locatable quote get the fact with the best token
  overlap, or no citation at all.
- The working diagnosis is the first reasoning item (the first diagnosis
  the authors considered); the check says whether it matches the final
  diagnosis. This teaches "check, don't copy".
- Red flags, questions and tests come from src/clinical.py.

Returns (pair, stats_dict). pair is None when the case is unusable.
"""

import json
import re

from .eval import validate
from . import clinical
from .facts import (extract_quotes, fact_id, find_citing_fact,
                    parse_reasoning_items, split_facts)
from .icd import normalize_name
from .prompts import build_user_prompt


def _dedup_diagnoses(items):
    seen = set()
    out = []
    for it in items:
        n = normalize_name(it["diagnosis"])
        if n and n not in seen:
            seen.add(n)
            out.append(it)
    return out


def _citations_for_item(item, facts):
    """Fact IDs supporting a reasoning item, from its quoted evidence.

    Quotes before a however/but/although count as FOR; quotes after
    count as AGAINST. Returns (for_ids, against_ids).
    """
    text = item["text"]
    parts = re.split(r"\b(however|but|although|nevertheless|yet)\b",
                     text, maxsplit=1, flags=re.I)
    for_text = parts[0]
    against_text = parts[2] if len(parts) > 2 else ""

    def _find(quotes):
        ids = []
        for q in quotes:
            idx = find_citing_fact(q, facts)
            if idx is not None and idx not in ids:
                ids.append(idx)
        return ids

    for_ids = _find(extract_quotes(for_text))
    against_ids = _find(extract_quotes(against_text))
    if not for_ids and not against_ids:
        # fallback: best token overlap between item text and each fact
        item_toks = set(re.findall(r"[a-z0-9]+", text.lower()))
        best, best_score = None, 0.0
        for i, f in enumerate(facts):
            ft = set(re.findall(r"[a-z0-9]+", f.lower()))
            score = len(item_toks & ft) / max(1, len(item_toks))
            if score > best_score:
                best, best_score = i, score
        if best is not None and best_score >= 0.08:
            for_ids.append(best)
    return [fact_id(i) for i in for_ids[:3]], [fact_id(i) for i in against_ids[:3]]


def training_pair(row, resolver, max_differential=5):
    """Build one {prompt, response} pair from a MedCaseReasoning row."""
    stats = {"dropped": None}
    case_prompt = (row.get("case_prompt") or "").strip()
    final_dx = (row.get("final_diagnosis") or "").strip()
    reasoning = row.get("diagnostic_reasoning") or ""
    if len(case_prompt) < 100 or not final_dx:
        stats["dropped"] = "short_case_or_no_diagnosis"
        return None, stats

    facts = split_facts(case_prompt)
    if len(facts) < 2:
        stats["dropped"] = "too_few_facts"
        return None, stats

    # final diagnosis must have a confident ICD-10 code
    final_code, final_method, final_conf = resolver.resolve(final_dx)
    if final_code is None:
        stats["dropped"] = "final_diagnosis_no_icd10"
        return None, stats

    items = _dedup_diagnoses(parse_reasoning_items(reasoning))
    # working diagnosis = first diagnosis the authors considered
    working_dx = items[0]["diagnosis"] if items else final_dx

    # differential: final diagnosis first, then the authors' considered
    # diagnoses (excluding anything that normalizes to the final diagnosis)
    final_norm = normalize_name(final_dx)
    # rank-1 "for": citations from reasoning items that name the final
    # diagnosis; fall back to the first fact.
    rank1_for = []
    for it in items:
        if final_norm in normalize_name(it["text"]) or \
                normalize_name(it["diagnosis"]) == final_norm:
            f_ids, _ = _citations_for_item(it, facts)
            rank1_for.extend(x for x in f_ids if x not in rank1_for)
    differential = []
    differential.append({
        "rank": 1,
        "diagnosis": final_dx,
        "icd10": resolver.format_code(final_code),
        "for": rank1_for[:3] or [fact_id(0)],
        "against": [],
    })
    for it in items:
        if normalize_name(it["diagnosis"]) == final_norm:
            continue
        code, method, conf = resolver.resolve(it["diagnosis"])
        if code is None:
            stats.setdefault("dropped_diff_entries", 0)
            stats["dropped_diff_entries"] += 1
            continue
        f_ids, a_ids = _citations_for_item(it, facts)
        differential.append({
            "rank": len(differential) + 1,
            "diagnosis": it["diagnosis"][:120],
            "icd10": resolver.format_code(code),
            "for": f_ids,
            "against": a_ids,
        })
        if len(differential) >= max_differential:
            break
    if len(differential) < 2:
        stats["dropped"] = "differential_too_short"
        return None, stats

    red_flags = clinical.extract_red_flags(facts)
    questions = clinical.extract_questions(
        items, facts, working_diagnosis=working_dx,
        final_diagnosis=final_dx)
    tests = clinical.extract_tests(case_prompt + " " + reasoning)

    agree = normalize_name(working_dx) == final_norm
    response = {
        "differential": differential,
        "red_flags": red_flags,
        "working_diagnosis_check": {
            "working_diagnosis": working_dx[:120],
            "agree": agree,
            "reason": (
                "The working diagnosis matches the confirmed diagnosis."
                if agree else
                "The working diagnosis does not match the confirmed diagnosis; "
                "see the ranked differential."
            ),
        },
        "questions": questions,
        "tests": tests,
    }
    prompt = build_user_prompt(facts, working_dx)
    # self-validation gate: never emit a target the eval harness rejects.
    problems = validate(response, len(facts), working_dx)
    if problems:
        stats["dropped"] = "failed_validation"
        stats["validation_problems"] = problems[:3]
        return None, stats
    stats["dropped"] = None
    stats["n_facts"] = len(facts)
    stats["n_diff"] = len(differential)
    stats["n_red_flags"] = len(red_flags)
    stats["final_icd_method"] = final_method
    return {"prompt": prompt, "response": json.dumps(response, ensure_ascii=False)}, stats
