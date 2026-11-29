# MedDroid-v9 Hackathon — fine-tune pipeline
#
# Improves MedDroid-v9 (LoRA of google/medgemma-4b-it) at complex-case
# second opinions: ranked differential with ICD-10 codes, red flags, a
# check of the doctor's working diagnosis, discriminating questions and
# the cheapest settling tests.
#
# What this repo contains
#   data_prep.py        build train/val {prompt, response} pairs (CPU)
#   finetune.py         Unsloth QLoRA continue-train, export Q4_K_M GGUF (Kaggle T4 x2)
#   src/eval.py         Second Opinion eval harness: format validation +
#                       top-1/3/5 word-match scoring (CPU, no model needed)
#   src/pairs.py        training_pair(): MedCaseReasoning row -> pair
#   src/icd.py          ICD-10-CM code resolution (curated + exact + fuzzy)
#   src/facts.py        case -> numbered facts, citation finder
#   src/clinical.py     red-flag / test lexicons + cost ranking
#   src/prompts.py      system prompt + Second Opinion JSON schema
#   notebooks/          Kaggle-ready starter_finetune / starter_evaluate
#
# Data: MedCaseReasoning (zou-lab, Stanford), MIT licence.
#   train.parquet 13,092 / val.parquet 500 / test.parquet 897
#   (downloaded from Hugging Face; the Kaggle dataset also ships the
#   same files plus meddroid_eval.py / starter notebooks.)
#
# Baseline to beat (MedDroid-v9, 20 test cases, word match):
#   top-1 40% · top-3 50% · top-5 55%; 17/20 had format problems
#   (fact text cited instead of ids, wrong ICD-10 codes, copied hint text).
#
# Strategy: the baseline fails mostly on FORMAT, not knowledge. Every
# training target is strict JSON with fact-ID citations and
# high-confidence ICD-10 codes only (cases whose final diagnosis has no
# confident code are dropped, so the model never learns a wrong code).
# The differential is the authors' own reasoning (numbered items) with
# the confirmed final diagnosis ranked #1.
#
# Measured results (2026-11-29, local CPU build, final rebuild)
#
#   train 13,092 rows -> 2,565 pairs (19.6% kept); val 500 -> 110 (22.0%)
#   drop reasons: final_diagnosis_no_icd10 8,625 (66%), differential_too_short 1,901
#   final-dx ICD-10 method mix: curated 1,271 / exact 380 / fuzzy 870 / synonym 44
#   differential sizes: 2: 1,282, 3: 704, 4: 357, 5: 222
#   red flags: 0 in 1,361 cases (53%), >=1 in 47%
#   token stats (500-pair sample): prompt median 408 / p90 584 / p99 762 / max 879;
#   response median 278 / p90 353 / p99 420 / max 512; total p99 1,096 / max 1,204
#   -> seq len 2048 is plenty; no truncation expected.
#   validation sweep on final pairs: 0/2,565 train + 0/110 val fail format
#   validation (was 318/2,565 = 12.4% before fixes: ICD regex widened for
#   letter codes C49.A0/C7A.00/D47.Z2, question generator rewritten with strict
#   filters, copied-hint checks narrowed to real leaks). The pair builder has
#   a self-validation gate: it never emits a target the eval harness rejects.
#   unit tests: 9/9 passing. Chat-template render verified with the real
#   MedDroid-v9 tokenizer (Gemma format, example = 1,082 tokens).
#   Real-model baseline (GGUF + llama.cpp on this VM) NOT measured: the 2.6 GB
#   Q4_K_M download crawls at ~5 MB/min on this shared VM (another agent is
#   downloading a 2 GB model concurrently) and llama-cpp-python cannot build
#   here (pip build uses /tmp, a 512 MB tmpfs). The first real-model measurement
#   happens on Kaggle: starter_evaluate.ipynb scores the fine-tuned model on
#   the 20-case set against the 40/50/55% baseline. GGUF partial (14 MB) is
#   kept at data/gguf/medgemma-4b-it.Q4_K_M.gguf, resumable with curl -C -.
#
# Educational use only. Not a medical device. Decision support for a
# qualified doctor, not a diagnosis.

## Quick start (CPU, no GPU needed for data prep + eval harness)

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
# data is already in data/hf/ (train/val/test parquet) + data/icd10cm_full.json
python data_prep.py --out data/train_pairs.jsonl --val-out data/val_pairs.jsonl
python -m pytest tests/ -q
```

## Training (Kaggle, free T4 x2)

See `SUBMISSION.md`. In short: open the Kaggle competition, run
`notebooks/starter_finetune.ipynb` (it runs `finetune.py`), which
continues MedDroid-v9's LoRA on `data/train_pairs.jsonl`, exports a
Q4_K_M GGUF, and uploads it as the submission. Then run
`notebooks/starter_evaluate.ipynb` to score it on the 20-case set.

## Files

- `data_prep.py` — pair builder CLI (runs locally, CPU)
- `finetune.py` — Unsloth QLoRA training (runs on Kaggle T4 x2)
- `src/eval.py` — `validate()`, `score_case()`, `evaluate()` (CPU)
- `SUBMISSION.md` — exact submission steps + account checklist
