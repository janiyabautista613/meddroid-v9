"""Second Opinion prompt + output schema for MedDroid-v9 fine-tuning.

The contract the model must learn (and the eval harness enforces):

- The case is presented as numbered facts F1..Fn. The model MUST cite
  fact IDs (e.g. "F3"), never quote fact text, in its reasoning.
- The output is strict JSON with exactly these top-level keys.
- Every differential entry carries a valid ICD-10-CM code.
- The working diagnosis given in the prompt must be CHECKED, not copied:
  it may only appear inside `working_diagnosis_check`.
"""

SYSTEM_PROMPT = (
    "You are MedDroid Second Opinion, an AI assistant that helps a qualified "
    "doctor with a second opinion on a complex case. You are NOT the treating "
    "clinician and you do not make a diagnosis. You return a ranked "
    "differential diagnosis with ICD-10-CM codes, red flags, a check of the "
    "doctor's working diagnosis, the questions that would change the ranking, "
    "and the cheapest tests that would settle the case.\n\n"
    "Rules:\n"
    "1. Reply with JSON only, exactly matching the schema below. No prose "
    "outside the JSON.\n"
    "2. Cite evidence by fact ID (e.g. \"F3\"), never by quoting fact text.\n"
    "3. Every differential entry needs a real ICD-10-CM code. If you are not "
    "sure of the code, use the closest valid category code.\n"
    "4. Rank the most likely diagnosis first. Include the confirmed-style "
    "alternatives the case raises, up to 5 entries.\n"
    "5. Do not copy the working diagnosis into the differential. Check it in "
    "`working_diagnosis_check` only.\n"
    "6. List red flags as findings from the case, each tied to a fact ID.\n"
    "7. Ask at most 3 questions, each one able to change the ranking.\n"
    "8. Name at most 3 tests, cheapest first, each able to settle the case."
)

# The exact JSON the model must emit (field order is the canonical order).
OUTPUT_SCHEMA = {
    "differential": [
        {
            "rank": 1,
            "diagnosis": "string, the diagnosis name",
            "icd10": "string, ICD-10-CM code, e.g. C83.37",
            "for": ["F3", "F7"],
            "against": ["F2"],
        }
    ],
    "red_flags": [{"fact": "F2", "flag": "short string naming the finding"}],
    "working_diagnosis_check": {
        "working_diagnosis": "string, the working diagnosis from the prompt",
        "agree": True,
        "reason": "one sentence, citing fact IDs",
    },
    "questions": ["string, at most 3"],
    "tests": [{"test": "string", "why": "one short phrase"}],
}

TOP_LEVEL_KEYS = ["differential", "red_flags", "working_diagnosis_check", "questions", "tests"]
MAX_DIFFERENTIAL = 5
MAX_QUESTIONS = 3
MAX_TESTS = 3


def build_user_prompt(facts, working_diagnosis):
    """Render the user turn: numbered facts + working diagnosis + schema ask."""
    lines = ["Case facts:"]
    for i, fact in enumerate(facts, start=1):
        lines.append(f"F{i}: {fact}")
    lines.append("")
    lines.append(f"Doctor's working diagnosis: {working_diagnosis}")
    lines.append("")
    lines.append(
        "Give a second opinion as JSON with these keys: differential "
        "(ranked, each with diagnosis, icd10, for, against), red_flags "
        "(each with fact and flag), working_diagnosis_check (working_diagnosis, "
        "agree, reason), questions (at most 3), tests (at most 3, cheapest first)."
    )
    return "\n".join(lines)


def build_prompt(facts, working_diagnosis):
    """Full training text: system + user + assistant header (no response)."""
    return (
        SYSTEM_PROMPT
        + "\n\n"
        + build_user_prompt(facts, working_diagnosis)
    )
