# MedDroid V10 fix plan

Date: 2026-12-01. Status: analysis + plan only — no retrain, no downloads, no submission.
Deadline: Jan 4, 2027 07:59 Manila. Competition: https://www.kaggle.com/competitions/meddroid-v9-hackathon ($500).

## 0. V9 result being fixed

- V9 (Kaggle notebook scriptVersionId=376142658): 322 steps, 2 epochs, 5h56m, T4 x2.
- Post-training eval on 20 val cases (seed 42): **top-1/top-3/top-5 ALL 15%** (3/20),
  vs baseline 40/50/55%. Format much better: 90% valid, 2/20 format problems (baseline 17/20).
- Loss fell 2.002 → ~0.64.
- After the eval printed, the run crashed with `FileNotFoundError` saving
  `models/meddroid-v9-ft/eval_after_train.json` (output folder did not exist),
  so **no adapter was saved, no GGUF was exported, nothing was submitted**.
  The save-path bug is fixed in this task (see §5).

## 1. Diagnosis — why accuracy stayed at 15% while format and loss improved

### Cause 1 (primary): the SFT loss is ~96% format, ~4% diagnosis

- A training response is median 278 tokens (`data_prep_full4.log` token stats),
  but the diagnosis names are only ~10 of those tokens (~4%). The other ~96%
  is JSON scaffolding, ICD-10 codes, fact IDs, and boilerplate.
- The `working_diagnosis_check.reason` is a single fixed string in 98.2% of
  pairs (see Cause 3), so the model can drive loss down by memorizing the
  template alone.
- Result: loss 2.002 → 0.64 and format 90% valid — exactly what the loss
  incentivizes — while diagnostic discrimination barely moved. Falling loss
  is **not** evidence the model learned to diagnose; it is evidence it
  learned the template.
- Evidence files: `data_prep.py` token stats (response median 278 / p90 353),
  `src/pairs.py` (fixed `reason` strings), `finetune.py` (plain SFT loss on
  the whole response, no token weighting).

### Cause 2: short differentials cap top-3/top-5 at top-1

- Training targets: 50% have exactly 2 differential entries
  (2: 1,282 / 3: 704 / 4: 357 / 5: 222 of 2,565 — `data_prep_full4.log`).
- The model learned the modal length (~2 entries). V9's top-1 = top-3 = top-5
  = 15% proves that in the 17 misses the truth is **nowhere** in the
  differential — not ranked 2nd–5th, absent entirely. A 2-entry list gives
  top-3/top-5 nothing to work with.
- The baseline gains +15 pts from top-1 → top-5 (40 → 55), i.e. it emits
  longer differentials that catch the truth at ranks 2–5. V10 must teach
  the model to always emit 5 entries.

### Cause 3: the "working diagnosis" hint is wrong 98% of the time — by construction

- Measured on the actual data: working diagnosis == final diagnosis in only
  **47/2,565 train pairs (1.8%)** and **2/110 val pairs (1.8%)**.
  (`src/pairs.py`: working diagnosis = first reasoning item, `items[0]`.)
- So the baseline's 40% top-1 cannot come from copying the hint — it is
  genuine diagnosis. V9's 15% is not explained by "it stopped copying".
- The model must diagnose from the facts alone, on hard cases (1,150 distinct
  final diagnoses in train; 728 appear exactly once as rank-1). With LoRA r=8,
  LR 2e-5, 2 epochs = **322 optimizer steps** (2,565 pairs / effective batch
  16 ≈ 160 steps/epoch), there is almost no per-diagnosis signal — most
  diseases are seen once as a rank-1 target. The SFT cannot teach 1,150 rare
  diseases in 322 steps; it can only teach the template.
- Related contradiction in the training signal: `SYSTEM_PROMPT` rule 5
  (`src/prompts.py`) says "Do not copy the working diagnosis into the
  differential", yet 1,138/2,565 (44%) of training targets DO contain the
  working diagnosis in the differential (as a lower-ranked entry), and 56%
  don't. Mixed signal on whether the hint belongs in the list.

### Cause 4 (measurement, not modelling): the "regression" is unproven

- The 40/50/55 baseline was measured on the competition's **20 test cases**;
  V9's 15/15/15 was measured on **20 val cases (seed 42)**. Different sets.
- The baseline adapter (`CryptoGod97/meddroid-v9-lora`) was **never scored with
  this harness on these val cases**. README states it plainly: "Real-model
  baseline (GGUF + llama.cpp on this VM) NOT measured".
- n=20 is noisy: 3/20 vs 8/20 have overlapping 95% CIs (≈3–38% vs ≈19–64%).
  V9 may not have regressed the adapter at all — the val-20 sample may just
  be harder, and the SFT merely failed to add diagnostic skill. **Measure
  the baseline on the same 20 val cases before concluding anything.**
- Also note: final scoring is by MedDroid on a **hidden set of recent case
  reports with doctor-checked judging** (SUBMISSION.md), not by this
  word-match harness — the harness is a proxy, not the grade.

### Cause 5: the ICD-10 filter throws away 66% of the diagnostic signal

- Train: 13,092 rows → 2,565 pairs (19.6% kept). Drop reasons:
  `final_diagnosis_no_icd10` 8,625 (66% of all rows), `differential_too_short`
  1,901 (`data_prep_full4.log`).
- The eval harness (`src/eval.py::validate`) checks ICD-10 codes for **format
  only** (regex + category exists) — it never checks that the code is the
  *right* code for the diagnosis. The filter is therefore over-strict
  relative to the metric: it discards two-thirds of the diagnostic training
  signal to protect a detail the grader does not check for correctness.
- And the eval cases are drawn from **unfiltered** val rows, so V9 was
  evaluated on diagnoses it was never trained to rank #1 (train/eval
  distribution mismatch). Coverage check: only 71.8% of val_pairs' final
  diagnoses appear as train rank-1 at all — and val_pairs are themselves
  the filtered 22%.

### Ruled out

- **Truncation**: response p99 420 tokens < eval `max_new_tokens=700`
  (`evaluate_model.py`, `finetune.py`); total p99 1,096 < `MAX_SEQ_LEN` 2048.
- **Diagnosis-frequency bias**: top rank-1 diagnosis is only 25/2,565 pairs;
  top 10 cover 8.4%. The distribution is long-tailed, not concentrated.
- **Casing noise** ("Sarcoidosis" 24 vs "sarcoidosis" 23 as separate rank-1
  entries): harmless to the metric (`dx_match` lowercases), but fix the
  dedup anyway — it is sloppy target data.

## 2. V10 changes

### 2a. Measure first (before any retrain) — ~1 h GPU

1. Score the **baseline adapter** `CryptoGod97/meddroid-v9-lora` on the same
   20 val cases (seed 42) with `evaluate_model.py` / `notebooks/starter_evaluate.ipynb`,
   and on **100 val cases** (seed 42, `--cases 100`) to cut noise.
   Save as `eval_baseline_20.json` / `eval_baseline_100.json`.
   This decides: regression (baseline >> 15% on the same cases) vs hard sample
   (baseline ≈ 15% too).
2. Log per-case: differential length, whether truth is present at any rank,
   and the top-1 miss list. If the baseline also emits short differentials,
   the length fix matters even more.

### 2b. Data (`data_prep.py` / `src/pairs.py`) — rebuild pairs, target ~6–8k kept

1. **Relax the final-diagnosis ICD filter.** Keep a case when the final
   diagnosis resolves to at least a 3-character ICD-10 *category* (fuzzy
   score ≥ 0.40, or the closest category by token overlap); use the category
   code (e.g. `C83.3`) instead of dropping the row. Rationale: the grader
   checks code format, not code correctness (§1 Cause 5). Expected: kept
   rises from 19.6% toward ~50–60% (~6,500–7,500 pairs). Keep the strict
   filter for differential entries below rank 1 (their codes are less
   load-bearing) — or apply the same category fallback there too.
2. **Always emit 5 differential entries.** For pairs with <5 entries, fill
   with the remaining considered diagnoses from the reasoning items
   (including ones dropped for no ICD code, with a category-code fallback).
   If still short, leave at whatever is available — but upsample the
   5-entry pairs so the modal target length becomes 5, not 2.
3. **Normalize diagnosis casing** in `training_pair` (normalize then
   re-titlecase consistently) so "Sarcoidosis"/"sarcoidosis" merge.
4. **Add a diagnosis-only auxiliary example per case.** For each pair, emit a
   second short example: same prompt, target = only the ranked differential
   (diagnosis + ICD-10, no red flags/questions/tests). Mix 1:1 with the
   full-JSON examples. This puts gradient signal directly on the diagnosis
   names instead of letting ~270 format tokens drown out ~10 name tokens
   (Cause 1). Implement as a `--diag-only-ratio` flag in `data_prep.py`.
5. **Do NOT train on val or test.** `val.parquet` stays tuning-only, `test.parquet`
   stays untouched (competition rules).
6. Rebuild and report: kept count, differential-length distribution (want
   mode = 5), agree rate (expect ~2%, unchanged — it is a dataset property),
   token stats. Run `python -m pytest tests/ -q` (9/9) and the pair
   self-validation gate (0 failures).

### 2c. Training (`finetune.py` + `notebooks/starter_finetune.ipynb`)

1. **LoRA r=16, alpha=32** (from r=8/alpha=16), same 7 target modules,
   dropout 0.05. A 4-bit 4B base on T4 x2 has room for this.
2. **3 epochs** (from 2) — ~480 steps on ~7k pairs at effective batch 16
   (~440 steps/epoch → ~1,300 steps total; see quota note in §4).
   Update the notebook cell 4 command (it hardcodes `--epochs 2`) and the
   `EPOCHS` default in `finetune.py`.
3. **LR 2e-5, cosine, warmup 0.05 — keep.** Do not raise LR: the run continues
   the baseline adapter, and a higher LR risks forgetting whatever diagnostic
   skill it has. If the §2a baseline measurement shows the adapter is already
   strong on these cases, drop LR to 1e-5 instead.
4. **Keep completion-only loss** (prompt masked) and `save_strategy="no"`.
5. Consider, only if time remains after the first V10 run: a second run
   starting from the **bare base model** instead of the baseline adapter, to
   test whether continuing the adapter is what caps accuracy. Do not do this
   first — it doubles GPU cost for an unproven hypothesis.

### 2d. Eval (`finetune.py` eval block / `evaluate_model.py`)

1. Score on **100 val cases** (seed 42) as the primary number; keep the
   20-case subset for comparability with V9/baseline. Add `--eval-cases 100`
   to the notebook command.
2. Print differential-length distribution and "truth absent from differential"
   count alongside top-1/3/5 — these are the diagnostic signals for Causes 1–2.
3. Save `eval_before_train.json` (baseline adapter, same cases) in the run so
   the comparison is apples-to-apples.
4. Save-path bug: fixed (see §5). Also add a `--skip-gguf` smoke run first
   (see §3).

## 3. Verify before retraining (checklist)

- [ ] §2a baseline eval done on the same 20 val cases (+ 100-case run);
      numbers recorded in the run notes.
- [ ] Pairs rebuilt with §2b; kept ≥ ~6,000; differential-length mode = 5;
      `python data_prep.py` report pasted into run notes.
- [ ] `python -m pytest tests/ -q` → 9/9, pair self-validation 0 failures.
- [ ] Smoke run on Kaggle: `finetune.py --limit 20 --epochs 1 --skip-gguf
      --skip-eval` — verifies install, data load, and the save path end to
      end in minutes. Then a full run with eval on.
- [ ] Confirm Kaggle GPU quota: V9 used ~6h of the 30h/week; V10 budget §4
      leaves headroom for one more iteration.
- [ ] Repo pushed to `janiyabautista613/meddroid-v9` so the notebook clones
      the fixed code (the save-path fix must be in the cloned code).

## 4. Retrain + submit steps

1. Kaggle notebook from `notebooks/starter_finetune.ipynb` (GPU T4 x2,
   internet ON, competition dataset attached, `HF_TOKEN` secret set).
   Command (update cell 4): `!python finetune.py --pairs data/train_pairs.jsonl
   --out models/meddroid-v10-ft --epochs 3 --eval-cases 100`
   Expected runtime: pair build ~10 min (more pairs), training ~7–8 h
   (3 epochs on ~7k pairs), eval ~15 min, GGUF export ~5 min.
   **Quota: ~9 h total; V9 used ~6 h this week, so ~15 h of 30 h used —
   one further iteration still fits.**
2. Read the printed eval. Ship if top-1 (100-case) beats the §2a baseline on
   the same 100 cases **and** format validity ≥ 90% **and** mean differential
   length ≥ 4. If top-1 is flat but top-3/top-5 jumped, the length fix worked
   and a second iteration (more epochs / r=32) is justified.
3. Download the GGUF from the notebook Output panel
   (`models/meddroid-v10-ft/gguf/*.gguf`, Q4_K_M, ~2.6 GB).
4. Submit on the competition page as the model submission before
   **Jan 4, 2027 07:59 Manila** (model-upload flow; add the short writeup
   from SUBMISSION.md step 7). Do not train on test.parquet.
5. If the run crashes or the eval is worse than V9, do **not** submit V10 —
   the V9 GGUF was never produced, so there is no V9 artifact to fall back
   to; a failed V10 means one more iteration (fix from the run log) or
   submitting the baseline adapter itself as a last resort before the deadline.

## 5. Save-path bug — fixed in this task

- Root cause: in `finetune.py`, the post-training eval writes
  `os.path.join(args.out, "eval_after_train.json")` (line 251) **before**
  `os.makedirs(args.out, exist_ok=True)` (line 255, in the save section
  below). On a fresh Kaggle run `models/meddroid-v9-ft/` does not exist,
  so `open()` raises `FileNotFoundError` — after training and eval had
  already succeeded, and before the adapter/GGUF were saved. That is why
  V9 produced no artifact at all.
- Fix applied (only code change in this task):
  - `finetune.py`: `os.makedirs(args.out, exist_ok=True)` added immediately
    before the `eval_after_train.json` write, with a comment noting the V9
    crash. The later `makedirs` before `save_pretrained` is kept (harmless).
  - `evaluate_model.py`: same one-line guard added before the
    `eval_results.json` write (it had the identical latent bug when `--out`
    points at a nonexistent directory).
- Verification: both files compile (`python3 -m py_compile`); the exact V9
  scenario (write into a nonexistent nested output dir) was simulated and
  succeeds. `git diff --stat`: 2 files, 6 insertions, 0 deletions.
- Note: pytest is not installed on this VM, so the 9 unit tests could not be
  re-run here; the change is a 3-line insertion in each file and does not
  touch any tested function. Re-run `python -m pytest tests/ -q` on Kaggle
  or a machine with pytest before the V10 run (§3 checklist).

## 6. Open questions / risks

- The hidden test set is "recent case reports" scored with doctor-checked
  judging — the word-match harness is a proxy. A model that wins the proxy
  by emitting long differentials of plausible-but-wrong rare diseases may
  not win the judged grade. Keep the differential honest (authors' considered
  diagnoses only), not padded with invented names.
- The baseline adapter's own training recipe is unknown (CryptoGod97) — if
  §2a shows it is already strong on val, the best V10 may be a *light*
  touch (LR 1e-5, 1–2 epochs, format only) rather than the heavier recipe
  in §2c. Let the measurement decide.
- Kaggle weekly GPU quota (30 h) is the binding constraint: one V10 run
  (~9 h) + at most one more iteration. Do not burn quota on LR sweeps.
