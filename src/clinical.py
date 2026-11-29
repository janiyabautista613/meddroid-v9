"""Clinical extractors: red flags and settling tests.

Both are rule-based and deterministic, so the training targets are
reproducible and measurable. Red flags are matched against the case
facts; tests are ranked cheapest-first by a simple cost table.
"""

import re

from .icd import normalize_name

# (regex, flag label) — each match against a case fact yields a red flag.
RED_FLAG_PATTERNS = [
    (r"chest pain|pressure in the chest|retrosternal pain", "Chest pain"),
    (r"shortness of breath|dyspnoea|dyspnea|breathless", "Shortness of breath"),
    (r"haemoptysis|hemoptysis|coughing (up )?blood", "Hemoptysis"),
    (r"haematemesis|hematemesis|vomit(ed|ing)? blood|coffee.?ground vomit", "Hematemesis"),
    (r"melaena|melena|black (tarry )?stool|blood in (the )?stool|rectal bleeding", "GI bleeding"),
    (r"fever (of |above )?3[89]|temperature (of |above )?3[89]|febrile.*3[89]|39 ?°?c|40 ?°?c", "High fever"),
    (r"hypotens|systolic.*(below|under|<) ?90|bp ?\d{2}/", "Hypotension"),
    (r"heart rate.*(1[3-9]\d|2\d\d)|tachycard", "Tachycardia"),
    (r"oxygen saturation.*(below|under|<) ?9[0-3]|spo2.*8\d|hypox", "Hypoxia"),
    (r"confus|disorient|altered (mental|conscious)|drowsy|unrespons|gcs ?<? ?1[0-4]", "Altered consciousness"),
    (r"seizure|convuls", "Seizure"),
    (r"severe headache|worst headache|thunderclap", "Severe headache"),
    (r"neck stiffness|nuchal rigidity|meningism", "Neck stiffness"),
    (r"focal (neurological |neuro)?deficit|weakness (of|in) (the )?(left|right) (arm|leg|side)|hemiparesis|facial droop", "Focal neurological deficit"),
    (r"slurred speech|dysphasia|aphasia", "Speech disturbance"),
    (r"anuria|no urine|unable to pass urine", "Anuria"),
    (r"jaundice.*fever|fever.*jaundice", "Fever with jaundice"),
    (r"weight loss.*(kg|lb)|unintentional weight loss|lost .*kg", "Unintentional weight loss"),
    (r"night sweats", "Night sweats"),
    (r"unexplained.*bleed|easy bruising|petechiae|purpura", "Unexplained bleeding / bruising"),
    (r"swollen.*(leg|calf).*pain|calf (pain|swelling|tenderness)", "Possible deep vein thrombosis"),
    (r"sudden.*(vision loss|blindness)|loss of vision", "Sudden vision loss"),
    (r"abdominal pain.*rigid|rigid abdomen|rebound tenderness|guarding", "Acute abdomen"),
    (r"vomit.*(bile|blood)|persistent vomiting|intractable vomiting", "Persistent vomiting"),
    (r"diarrh(o)?ea.*(blood|bloody)|bloody diarrh", "Bloody diarrhoea"),
    (r"dehydrat", "Dehydration"),
    (r"pallor|pale.*conjunctiva|haemoglobin.*(below|under|<) ?[678]\b", "Severe anaemia"),
    (r"stridor|wheez.*severe|respiratory distress", "Respiratory distress"),
    (r"suicidal|self.?harm", "Suicidal ideation"),
    (r"pregnan.*(bleed|pain|seizure)|vaginal bleeding.*pregnan", "Bleeding in pregnancy"),
]

# (regex, test name, cost rank 1=cheapest) — cheapest settling test first.
TEST_PATTERNS = [
    (r"bedside (glucose|blood sugar)|capillary glucose|finger ?prick", "Bedside glucose", 1),
    (r"urinalysis|urine dipstick|dipstick", "Urinalysis / dipstick", 1),
    (r"pregnancy test|beta.?hcg|urine hcg", "Pregnancy test (beta-hCG)", 1),
    (r"ecg|electrocardiogram|ekg", "12-lead ECG", 1),
    (r"pulse oximetry|spo2", "Pulse oximetry", 1),
    (r"complete blood count|\bcbc\b|full blood count", "Complete blood count", 2),
    (r"blood cultures?|culture", "Blood cultures x2", 2),
    (r"blood film|peripheral smear", "Peripheral blood film", 2),
    (r"crp|c-reactive protein", "CRP", 2),
    (r"esr|erythrocyte sedimentation", "ESR", 2),
    (r"liver function| lfts?\b", "Liver function tests", 2),
    (r"renal function|urea|creatinine|electrolytes", "Urea, electrolytes and creatinine", 2),
    (r"arterial blood gas|\babg\b", "Arterial blood gas", 2),
    (r"troponin", "Troponin", 2),
    (r"d.?dimer", "D-dimer", 2),
    (r"coagulation|inr|pt ?/|aptt", "Coagulation screen", 2),
    (r"blood gas|lactate", "Venous lactate", 2),
    (r"sputum|afb|acid.?fast", "Sputum AFB smear and culture", 2),
    (r"hiv test|hiv serology", "HIV test", 2),
    (r"chest x.?ray|cxr", "Chest X-ray", 3),
    (r"abdominal x.?ray|axr", "Abdominal X-ray", 3),
    (r"ultrasound|\bus\b|sonograph", "Ultrasound", 3),
    (r"echocardiogram|\becho\b", "Echocardiogram", 3),
    (r"doppler", "Doppler ultrasound", 3),
    (r"\bct\b|computed tomography", "CT scan", 4),
    (r"\bmri\b|magnetic resonance", "MRI", 4),
    (r"endoscop|colonoscop|gastroscop|ogd", "Endoscopy", 5),
    (r"biopsy", "Biopsy (histology)", 5),
    (r"bone marrow|aspirate", "Bone marrow aspirate / biopsy", 5),
    (r"lumbar puncture|\blp\b|csf", "Lumbar puncture (CSF)", 5),
    (r"bronchoscop", "Bronchoscopy", 5),
    (r"pet ?(-| )?ct|pet scan", "PET-CT", 5),
    (r"angiograph", "Angiography", 5),
    (r"genetic test|karyotype|pcr\b|sequencing", "Targeted genetic / PCR testing", 4),
    (r"immunohistochem|ihc", "Immunohistochemistry", 4),
    (r"serology|antibod", "Serology", 3),
]


def extract_red_flags(facts):
    """Return [{'fact': 'F2', 'flag': '...'}] for facts matching red flags."""
    out = []
    seen = set()
    for i, fact in enumerate(facts):
        for pat, label in RED_FLAG_PATTERNS:
            if re.search(pat, fact, re.I):
                key = (i, label)
                if key not in seen:
                    seen.add(key)
                    out.append({"fact": f"F{i + 1}", "flag": label})
    return out


def extract_tests(text, max_tests=3):
    """Return [{'test': ..., 'why': ...}] cheapest first, deduped."""
    found = {}
    for pat, name, cost in TEST_PATTERNS:
        if re.search(pat, text, re.I):
            if name not in found or cost < found[name][0]:
                found[name] = (cost, "mentioned in the case work-up")
    ranked = sorted(found.items(), key=lambda kv: (kv[1][0], kv[0]))
    return [{"test": name, "why": why} for name, (cost, why) in ranked[:max_tests]]


def extract_questions(differential_items, facts, working_diagnosis="",
                      final_diagnosis="", max_q=3):
    """Discriminating questions from the reasoning items.

    A question is built only from a clean feature clause (3-10 words,
    starts with a noun/article, no quotes, no diagnosis names, no
    leading pronouns/prepositions). Anything else falls back to generic
    discriminating questions that are always grammatical.
    """
    questions = []
    banned = set()
    for name in (working_diagnosis, final_diagnosis):
        banned |= set(re.findall(r"[a-z]+", name.lower()))
    banned_substrings = [normalize_name(n) for n in
                         (working_diagnosis, final_diagnosis) if n]
    for item in differential_items[:3]:
        text = item.get("text", "")
        m = re.search(
            r"(?:because|due to|given|as)\s+(.{12,90}?)(?:[.;\"“]|$)",
            text, re.I | re.S)
        if not m:
            continue
        feat = " ".join(m.group(1).split())
        feat = re.sub(r"^(the|a|an)\s+", "", feat)
        words = feat.split()
        if not (3 <= len(words) <= 10):
            continue
        if words[0].lower() in {
                "its", "of", "being", "considered", "is", "was", "are",
                "were", "has", "have", "had", "with", "without", "in", "on",
                "identified", "suspected", "noted", "observed", "seen",
                "found", "reported", "described", "thought", "known",
                "shown", "demonstrated", "revealed", "suggested",
                "associated", "related", "based", "due", "following",
                "during", "after", "before", "when", "while", "which",
                "that", "who", "whose", "and", "or", "but", "as", "at",
                "by", "for", "from", "to", "into", "over", "under",
                "between", "among", "through", "per", "via"}:
            continue
        if "—" in feat or feat.endswith("?"):
            continue
        if any(ch in feat for ch in "\"“”()[]"):
            continue
        if any(w in banned for w in re.findall(r"[a-z]+", feat.lower())):
            continue
        if any(s and s in feat.lower() for s in banned_substrings):
            continue
        if not re.search(r"[a-z]{3,}", feat):
            continue
        q = f"Does the patient have {feat}?"
        if q not in questions:
            questions.append(q)
        if len(questions) >= max_q:
            return questions[:max_q]
    # generic fallbacks — always grammatical, genuinely discriminating
    fallbacks = [
        "What is the exact duration and progression of the presenting complaint?",
        "Are there any systemic features such as fever, weight loss or night sweats?",
        "What do the initial blood tests and imaging show?",
    ]
    for q in fallbacks:
        if len(questions) >= max_q:
            break
        if q not in questions:
            questions.append(q)
    return questions[:max_q]
