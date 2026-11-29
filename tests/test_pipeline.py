"""Tests for the ICD-10 resolver, pair builder and eval harness.

CPU-only, no torch, no model. Run:  python -m pytest tests/ -q
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.eval import dx_match, parse_output, score_case, validate
from src.facts import parse_reasoning_items, split_facts
from src.icd import CURATED, load_resolver
from src.pairs import training_pair

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
RESOLVER = load_resolver(os.path.join(DATA, "icd10cm_full.json"))

ROW = {
    "case_prompt": (
        "A 30-year-old man presented with several months of pain, tenderness, "
        "and swelling on the left side of his palate. T2-weighted MRI "
        "demonstrated a high-signal-intensity lesion in that area. Empiric "
        "treatment with oral antibiotics for 7 days produced no improvement. "
        "Based on the findings, a soft-tissue tumor was suspected, and an "
        "incisional biopsy was performed."
    ),
    "diagnostic_reasoning": (
        "1. Infection or inflammation was considered given the pain and "
        "swelling — \"we administered antibiotics orally for 7 days, however, "
        "his symptoms did not improve.\"\n"
        "2. Mucosal neuroma was considered because of the potential for many "
        "nerve bundles — \"mucosal neuromas resemble traumatic neuromas.\"\n"
        "3. Neurofibroma was considered due to a fibrous connective tissue "
        "background — \"neurofibromas have mast cells and wavy nuclei.\""
    ),
    "final_diagnosis": "Traumatic neuroma",
}


def test_icd_curated_and_exact():
    # curated overrides resolve to real, well-formed codes
    for name, code in list(CURATED.items())[:50]:
        got, method, conf = RESOLVER.resolve(name)
        assert got == code, f"{name}: {got} != {code}"
        assert RESOLVER.is_valid_code(got), f"{name}: {got} not a valid code"
    code, method, conf = RESOLVER.resolve("Sarcoidosis")
    assert code == "D86.9" and method == "curated"
    code, method, conf = RESOLVER.resolve("IgG4-related disease")
    assert code == "D89.84" and method == "exact"
    # case-insensitive + camelCase splitting
    assert RESOLVER.resolve("EwingSarcoma")[0] == "C41.9"
    assert RESOLVER.resolve("SARCOIDOSIS")[0] == "D86.9"


def test_icd_rejects_unknown():
    # a made-up diagnosis must NOT get a code (wrong code > no code)
    code, method, conf = RESOLVER.resolve("Zorbian blorpt syndrome")
    assert code is None


def test_facts_and_reasoning_parse():
    facts = split_facts(ROW["case_prompt"])
    assert len(facts) >= 4, facts
    items = parse_reasoning_items(ROW["diagnostic_reasoning"])
    assert [i["diagnosis"] for i in items] == [
        "Infection or inflammation", "Mucosal neuroma", "Neurofibroma"]


def test_training_pair_drops_unmatched_final():
    # "Traumatic neuroma" has no confident code -> case is dropped, not
    # trained with a wrong code.
    pair, stats = training_pair(ROW, RESOLVER)
    assert pair is None
    assert stats["dropped"] == "final_diagnosis_no_icd10"


def test_training_pair_good_case():
    row = dict(ROW)
    row["final_diagnosis"] = "Sarcoidosis"
    row["diagnostic_reasoning"] = (
        "1. Tuberculosis was considered given the cough and fever — "
        "\"the patient had a cough for 3 weeks and fever.\"\n"
        "2. Lymphoma was considered because of the lymphadenopathy — "
        "\"enlarged lymph nodes were noted on examination.\""
    )
    pair, stats = training_pair(row, RESOLVER)
    assert pair is not None, stats
    resp = json.loads(pair["response"])
    assert resp["differential"][0]["diagnosis"] == "Sarcoidosis"
    assert resp["differential"][0]["icd10"] == "D86.9"
    assert resp["differential"][0]["rank"] == 1
    # citations are fact IDs, never fact text
    for e in resp["differential"]:
        for c in e["for"] + e["against"]:
            assert c.startswith("F") and c[1:].isdigit(), c
    # working diagnosis is checked, and legitimately appears as a
    # lower-ranked differential entry (it was considered, then ruled out)
    assert resp["working_diagnosis_check"]["working_diagnosis"] == "Tuberculosis"
    assert resp["working_diagnosis_check"]["agree"] is False
    assert resp["differential"][1]["diagnosis"] == "Tuberculosis"
    # the target itself must pass the validator
    n_facts = pair["prompt"].count("\nF")
    problems = validate(resp, max(1, n_facts),
                        resp["working_diagnosis_check"]["working_diagnosis"])
    assert problems == [], problems


def test_eval_word_match():
    assert dx_match("Diffuse large B-cell lymphoma", "diffuse large B-cell lymphoma")
    assert dx_match("Pulmonary tuberculosis", "tuberculosis")
    assert dx_match("Tuberculosis", "pulmonary tuberculosis")
    assert not dx_match("Sarcoidosis", "Tuberculosis")
    assert dx_match("Langerhans cell histiocytosis", "Langerhans-cell histiocytosis")


def test_eval_catches_baseline_failures():
    # 1. fact text cited instead of an id
    bad1 = {
        "differential": [{"rank": 1, "diagnosis": "Sarcoidosis", "icd10": "D86.9",
                          "for": ["the patient had a cough for 3 weeks"], "against": []}],
        "red_flags": [], "working_diagnosis_check": {"working_diagnosis": "Tuberculosis", "agree": False, "reason": "x"},
        "questions": [], "tests": [],
    }
    probs = validate(bad1, 5, "Tuberculosis")
    assert any("cites_text_not_id" in p for p in probs), probs
    # 2. bad ICD-10 code
    bad2 = json.loads(json.dumps(bad1))
    bad2["differential"][0]["for"] = ["F1"]
    bad2["differential"][0]["icd10"] = "ZZ99"
    probs = validate(bad2, 5, "Tuberculosis")
    assert any("bad_icd10" in p for p in probs), probs
    # 3. working diagnosis hint text copied into prose / padded diagnosis
    bad3 = json.loads(json.dumps(bad2))
    bad3["differential"][0]["icd10"] = "D86.9"
    bad3["differential"][0]["diagnosis"] = "Tuberculosis (hint: consider sarcoidosis)"
    bad3["working_diagnosis_check"]["reason"] = "Tuberculosis is the hint"
    probs = validate(bad3, 5, "Tuberculosis")
    assert any("diagnosis_contains_hint_text" in p for p in probs), probs
    assert any("copied_hint_text_in_prose" in p for p in probs), probs


def test_eval_scores_topk():
    out = json.dumps({
        "differential": [
            {"rank": 1, "diagnosis": "Lymphoma", "icd10": "C85.90", "for": ["F1"], "against": []},
            {"rank": 2, "diagnosis": "Tuberculosis", "icd10": "A15.9", "for": ["F2"], "against": []},
            {"rank": 3, "diagnosis": "Sarcoidosis", "icd10": "D86.9", "for": ["F3"], "against": []},
        ],
        "red_flags": [], "working_diagnosis_check": {"working_diagnosis": "Lymphoma", "agree": True, "reason": "x"},
        "questions": [], "tests": [],
    })
    r = score_case(out, "Sarcoidosis", 5, "Lymphoma")
    assert r["valid"] is True
    assert r["top1"] is False and r["top3"] is True and r["top5"] is True
    # fenced JSON parses too
    r2 = score_case("```json\n" + out + "\n```", "Sarcoidosis", 5, "Lymphoma")
    assert r2["top3"] is True


def test_parse_output_rejects_garbage():
    parsed, err = parse_output("no json here at all")
    assert parsed is None and err
