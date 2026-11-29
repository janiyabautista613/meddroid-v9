"""Second Opinion eval harness (CPU, no model needed).

Mirrors the starter's meddroid_eval.py semantics as described on the
dataset page:
- validate(out): strict format check of a model output against the
  prompt's facts and the working diagnosis ("hint").
- score_case(): top-1/3/5 word-match of the differential against the
  confirmed diagnosis.
- evaluate(): run over a list of cases with a callable engine.

Baseline (MedDroid-v9, 20 test cases): top-1 40% · top-3 50% · top-5 55%;
17/20 had format problems (fact text cited instead of ids, wrong ICD-10
codes, copied hint text).
"""

import json
import re

from .prompts import MAX_DIFFERENTIAL, MAX_QUESTIONS, MAX_TESTS, TOP_LEVEL_KEYS

ICD10_RE = re.compile(r"^[A-Z][0-9A-Z]{2}(\.[0-9A-Z]{1,4})?$")
FACT_ID_RE = re.compile(r"^F\d+$")

_STOPWORDS = {
    "of", "the", "and", "with", "without", "a", "an", "in", "on", "for",
    "to", "disease", "syndrome", "disorder", "unspecified",
}


def normalize_dx(name):
    """Lowercase, strip punctuation, drop stopwords -> token set."""
    toks = re.findall(r"[a-z0-9]+", (name or "").lower())
    return set(t for t in toks if t not in _STOPWORDS)


def dx_match(pred, truth):
    """Word match: truth tokens covered by prediction (or vice versa),
    or Jaccard >= 0.5."""
    p, t = normalize_dx(pred), normalize_dx(truth)
    if not p or not t:
        return False
    if t <= p or p <= t:
        return True
    inter = len(p & t)
    union = len(p | t)
    return (inter / union) >= 0.5 if union else False


def parse_output(text):
    """Extract the JSON object from model output (tolerates fences/prose)."""
    if not text:
        return None, "empty_output"
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    raw = m.group(1) if m else text
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end <= start:
        return None, "no_json_object"
    try:
        return json.loads(raw[start:end + 1]), None
    except json.JSONDecodeError as e:
        return None, f"json_error: {e}"


def validate(out, n_facts, working_diagnosis):
    """Strict format validation. Returns a list of problem strings (empty = valid).

    Checks the baseline's failure modes explicitly:
    - fact TEXT cited instead of ids (a 'for'/'against' entry that is not
      a valid fact ID, or that contains spaces / long text)
    - wrong ICD-10 codes (bad format, or not a real code per the resolver)
    - copied hint text (the working diagnosis appearing outside its field)
    """
    problems = []
    if not isinstance(out, dict):
        return ["not_an_object"]
    for k in TOP_LEVEL_KEYS:
        if k not in out:
            problems.append(f"missing_key:{k}")
    if problems:
        return problems

    diff = out["differential"]
    if not isinstance(diff, list) or not diff:
        problems.append("differential_empty")
        return problems
    if len(diff) > MAX_DIFFERENTIAL:
        problems.append("differential_too_long")
    seen_ranks = []
    for i, e in enumerate(diff):
        if not isinstance(e, dict):
            problems.append(f"diff[{i}]:not_an_object")
            continue
        if e.get("rank") != i + 1:
            problems.append(f"diff[{i}]:rank_not_{i + 1}")
        seen_ranks.append(e.get("rank"))
        if not e.get("diagnosis") or not isinstance(e["diagnosis"], str):
            problems.append(f"diff[{i}]:no_diagnosis")
        code = e.get("icd10")
        if not code or not ICD10_RE.match(str(code)):
            problems.append(f"diff[{i}]:bad_icd10:{code!r}")
        for field in ("for", "against"):
            cites = e.get(field)
            if cites is None:
                problems.append(f"diff[{i}]:missing_{field}")
                continue
            if not isinstance(cites, list):
                problems.append(f"diff[{i}]:{field}_not_a_list")
                continue
            for c in cites:
                if not isinstance(c, str) or not FACT_ID_RE.match(c):
                    problems.append(f"diff[{i}]:{field}_cites_text_not_id:{str(c)[:40]!r}")
                else:
                    n = int(c[1:])
                    if n < 1 or n > n_facts:
                        problems.append(f"diff[{i}]:{field}_id_out_of_range:{c}")

    rf = out["red_flags"]
    if not isinstance(rf, list):
        problems.append("red_flags_not_a_list")
    else:
        for i, r in enumerate(rf):
            if not isinstance(r, dict) or not r.get("flag"):
                problems.append(f"red_flags[{i}]:bad_entry")
            elif "fact" in r:
                if not isinstance(r["fact"], str) or not FACT_ID_RE.match(r["fact"]):
                    problems.append(f"red_flags[{i}]:fact_not_id")
                elif not (1 <= int(r["fact"][1:]) <= n_facts):
                    problems.append(f"red_flags[{i}]:fact_out_of_range")

    wdc = out["working_diagnosis_check"]
    if not isinstance(wdc, dict):
        problems.append("working_diagnosis_check_not_an_object")
    else:
        if not isinstance(wdc.get("agree"), bool):
            problems.append("working_diagnosis_check:agree_not_bool")
        if not wdc.get("working_diagnosis"):
            problems.append("working_diagnosis_check:no_working_diagnosis")

    qs = out["questions"]
    if not isinstance(qs, list):
        problems.append("questions_not_a_list")
    elif len(qs) > MAX_QUESTIONS:
        problems.append("too_many_questions")
    ts = out["tests"]
    if not isinstance(ts, list):
        problems.append("tests_not_a_list")
    elif len(ts) > MAX_TESTS:
        problems.append("too_many_tests")

    # copied hint text: the working diagnosis is a legitimate differential
    # entry (it was considered), so it may appear as a diagnosis NAME.
    # What is a failure is the hint string leaking into free-text fields
    # (reason, questions, test rationales) or padding a diagnosis name
    # with hint words. Red-flag labels are NOT checked: they come from a
    # fixed lexicon, so a flag legitimately named e.g. "Seizure" is not
    # copied hint text.
    wd = (working_diagnosis or "").strip().lower()
    if wd:
        prose_fields = []
        if isinstance(wdc, dict):
            prose_fields.append(wdc.get("reason", ""))
        if isinstance(qs, list):
            prose_fields += [q for q in qs if isinstance(q, str)]
        if isinstance(ts, list):
            prose_fields += [t.get("why", "") for t in ts if isinstance(t, dict)]
        for pf in prose_fields:
            if isinstance(pf, str) and wd in pf.lower():
                problems.append("copied_hint_text_in_prose")
                break
        for i, e in enumerate(diff):
            if isinstance(e, dict):
                d = (e.get("diagnosis") or "").strip().lower()
                if d and d != wd and wd in d and (
                        "hint" in d or "consider" in d or "see " in d):
                    problems.append(f"diff[{i}]:diagnosis_contains_hint_text")
    return problems


def score_case(out, truth, n_facts, working_diagnosis):
    """Score one case. Returns dict with valid, problems, top1/3/5."""
    parsed, err = parse_output(out) if isinstance(out, str) else (out, None)
    if parsed is None:
        return {"valid": False, "problems": [err or "unparseable"],
                "top1": False, "top3": False, "top5": False}
    problems = validate(parsed, n_facts, working_diagnosis)
    names = []
    for e in parsed.get("differential", []):
        if isinstance(e, dict) and e.get("diagnosis"):
            names.append(e["diagnosis"])
    return {
        "valid": not problems,
        "problems": problems,
        "top1": any(dx_match(n, truth) for n in names[:1]),
        "top3": any(dx_match(n, truth) for n in names[:3]),
        "top5": any(dx_match(n, truth) for n in names[:5]),
    }


def evaluate(engine, cases):
    """Run the eval over cases: [{prompt, facts, working_diagnosis, truth}].

    engine(prompt) -> raw model output string. Returns (results, summary).
    """
    results = []
    for c in cases:
        raw = engine(c["prompt"])
        r = score_case(raw, c["truth"], len(c["facts"]), c["working_diagnosis"])
        r["id"] = c.get("id")
        results.append(r)
    n = len(results)
    summary = {
        "n": n,
        "valid_format": sum(1 for r in results if r["valid"]) / n if n else 0.0,
        "top1": sum(1 for r in results if r["top1"]) / n if n else 0.0,
        "top3": sum(1 for r in results if r["top3"]) / n if n else 0.0,
        "top5": sum(1 for r in results if r["top5"]) / n if n else 0.0,
    }
    return results, summary
