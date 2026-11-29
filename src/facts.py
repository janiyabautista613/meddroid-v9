"""Case facts: split a case presentation into numbered facts F1..Fn and
find which fact supports a piece of quoted reasoning.

The eval fails models that cite fact TEXT instead of fact IDs, so training
targets cite IDs only. The citation finder links a reasoning item's quoted
evidence back to the fact (sentence) it came from: quotes in
MedCaseReasoning are usually verbatim excerpts of the case text, so an
exact substring match works most of the time; token overlap is the
fallback.
"""

import re

# protect common abbreviations from sentence splitting
_ABBREV = ["Dr.", "Mr.", "Mrs.", "Ms.", "St.", "e.g.", "i.e.", "vs.", "No.",
           "Fig.", "Eq.", "approx.", "Jan.", "Feb.", "Mar.", "Apr.", "Jun.",
           "Jul.", "Aug.", "Sep.", "Sept.", "Oct.", "Nov.", "Dec."]


def split_facts(case_prompt):
    """Split a case presentation into sentence-level facts."""
    text = " ".join(case_prompt.split())
    for ab in _ABBREV:
        text = text.replace(ab, ab[:-1] + "\x00")
    # split on sentence-ending punctuation followed by a capital / digit
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", text)
    facts = []
    for p in parts:
        p = p.replace("\x00", ".").strip()
        if len(p) >= 8:
            facts.append(p)
    # merge tiny fragments back onto the previous fact
    merged = []
    for p in facts:
        if merged and len(p) < 40 and not p[0].isupper():
            merged[-1] = merged[-1] + " " + p
        else:
            merged.append(p)
    return merged


def fact_id(i):
    return f"F{i + 1}"


def _norm_tokens(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def find_citing_fact(quoted, facts):
    """Return the 0-based index of the fact a quoted span came from, or None.

    1. Exact substring (quote is verbatim case text) — most common.
    2. Best token overlap, requiring >= 50% of the quote's tokens.
    """
    q = " ".join(quoted.split())
    if len(q) < 12:
        return None
    for i, f in enumerate(facts):
        if q in f:
            return i
    qt = _norm_tokens(q)
    if not qt:
        return None
    best, best_score = None, 0.0
    for i, f in enumerate(facts):
        ft = _norm_tokens(f)
        inter = len(qt & ft)
        score = inter / len(qt) if qt else 0.0
        if score > best_score:
            best, best_score = i, score
    if best is not None and best_score >= 0.5:
        return best
    return None


def extract_quotes(reasoning_item):
    """Pull out the \"...\" / \"...\" quoted spans from a reasoning item."""
    return re.findall(r"[\"“”]([^\"“”]{8,})[\"“”]", reasoning_item)


def parse_reasoning_items(diagnostic_reasoning):
    """Split the numbered reasoning list into items.

    Returns a list of dicts: {"diagnosis": str, "text": str}.
    The diagnosis is the lead phrase before the first '—'/'-'/'because'/
    'due to'/'as' clause; the rest is the justification.
    """
    items = []
    pattern = re.compile(r"^\s*(\d+)[\.\)]\s+(.*?)(?=^\s*\d+[\.\)]\s+|\Z)",
                         re.S | re.M)
    for m in pattern.finditer(diagnostic_reasoning or ""):
        raw = m.group(2).strip()
        if not raw:
            continue
        # lead diagnosis: text before an em/en dash, or before because/due to
        head = re.split(r"\s+[—–-]\s+|\s+because\s+|\s+due to\s+|\s+given\s+",
                        raw, maxsplit=1)[0].strip()
        # strip trailing "was considered / is considered / was thought ..." etc.
        head = re.sub(
            r"\s+(was|is|were|are)\s+(considered|thought|suspected|raised|"
            r"entertained|felt|included|proposed|postulated)\b.*$",
            "", head, flags=re.I).strip()
        head = re.sub(r"\s+(was|is)\s+(also\s+)?(considered|a possibility)\b.*$",
                      "", head, flags=re.I).strip()
        # strip trailing quotes / punctuation from the head
        head = re.sub(r"[\"“”.,;:]+$", "", head).strip()
        # if the head is a full sentence, take the first clause
        if len(head) > 90:
            head = re.split(r"[,;]", head)[0].strip()
        items.append({"diagnosis": head, "text": raw})
    return items
