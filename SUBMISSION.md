# MedDroid-v9 Hackathon — submission guide

Competition: https://www.kaggle.com/competitions/meddroid-v9-hackathon
Prize: **$500 total** (split NOT stated on any page I could read — the
competition Overview page would not load for extraction; confirm the split
there. Likely winner-takes-all or top-3.)
Deadline: **Jan 3, 2027, 23:59 UTC = Jan 4, 07:59 Manila**
Entry deadline: register for the competition before submitting.

## What the submission is

A fine-tuned **Q4_K_M GGUF** of MedDroid-v9 (LoRA of MedGemma-4B-it),
uploaded as your model on the competition page. Final scoring is done by
MedDroid on a **hidden set of recent case reports** (not in the dataset),
with doctor-checked judging. There is no public leaderboard CSV — the
model itself is the submission.

## Accounts needed (parent handles with jan — do NOT create them here)

1. **Kaggle account** (janiyabautista613@gmail.com) + **one-time SMS
   verification** (required the first time you submit in any prize
   competition; jan already approved phone use). One Kaggle account per
   person, ever.
2. **Hugging Face account** with the **MedGemma licence accepted**
   (google/medgemma-4b-it is gated) + an HF token saved in Kaggle
   Secrets as `HF_TOKEN`. The starter notebook signs in to HF to load
   the base model. A free HF account is enough.
3. No ID is needed to enter. Winners sign prize acceptance documents
   (incl. IRS Form W-8BEN); ID/bank at payout is OK per jan.

## Eligibility (verified from the official rules page)

- 18+ (jan is 20), registered Kaggle account, worldwide except
  Crimea/DNR/LNR, Cuba, Iran, North Korea, US-sanctioned persons.
  Philippines is eligible. Solo entry is fine (teams allowed, not needed).
- No purchase necessary. Automated ML tools are allowed (Kaggle
  standard); nothing in the rules bans AI-assisted building.
- Do NOT train on `test.parquet` (897 rows) or the hidden set.
  `val.parquet` is for tuning/early stopping only.
- MedGemma terms apply (Google Health AI Developer Foundations terms).
  Educational use only — not a medical device.

## Steps

1. **Create the Kaggle account + SMS verification** (parent + jan).
   Accept the competition rules on the competition page (Join Competition).
2. **Create a Hugging Face account**, accept the MedGemma licence at
   https://huggingface.co/google/medgemma-4b-it, create a read token,
   save it as Kaggle Secret `HF_TOKEN`.
3. **Push this repo to GitHub** (public, janiyabautista613/meddroid-v9)
   so the Kaggle notebooks can clone it.
4. **Kaggle notebook 1 — fine-tune** (GPU T4 x2, internet ON):
   - New notebook from `notebooks/starter_finetune.ipynb`
     (or copy its cells into a fresh notebook).
   - Attach the competition dataset
     (`meddroid-v9-hackathon-data`) as input.
   - Run all cells. It builds pairs (`data_prep.py`), trains
     (`finetune.py`, 2 epochs), scores 20 val cases, and exports
     `models/meddroid-v9-ft/gguf/*.gguf` (Q4_K_M, ~2.6 GB).
   - Expected runtime: pair build ~5 min, training ~1–2 h on T4 x2,
     eval ~5 min, GGUF export ~5 min. Kaggle weekly GPU quota is 30 h
     (free) — this run uses ~2 h.
5. **Check the eval** printed by the notebook. Compare with the baseline:
   top-1 40% / top-3 50% / top-5 55%, 17/20 format problems.
   If the fine-tune is worse, re-run with `--epochs 1` or `--lr 1e-5`.
   (Optional) Run `notebooks/starter_evaluate.ipynb` to score the
   published baseline adapter side by side.
6. **Download the GGUF** from the notebook Output panel.
7. **Submit on the competition page**: upload the GGUF as your model
   submission before Jan 4, 07:59 Manila. Follow the competition's own
   upload flow on the page (it is a model-submission competition, not a
   CSV one — if the page offers both a model upload and a writeup, add a
   short writeup describing the method: continued LoRA on 2.4k
   format-strict pairs from MedCaseReasoning, ICD-10-grounded targets).
8. **If you win**: Kaggle/MedDroid emails you. Return the prize
   acceptance documents within 2 weeks; prize paid within ~30 days of
   receipt. ID/bank at payout is OK per jan.

## What was already done (no Kaggle account needed)

- `data/train_pairs.jsonl` — training pairs built locally from the
  public MedCaseReasoning data (see data_prep.py log in README).
- `src/` — pair builder, ICD-10 resolver, eval harness (tests 9/9).
- `finetune.py`, `evaluate_model.py`, `notebooks/` — ready to run.

## Risks / open items

- Prize split unverified (Overview page would not load for extraction).
- The exact model-upload flow on the competition page was not clickable
  without an account — verify step 7 in the Kaggle UI once logged in.
- Training has NOT been run yet (no GPU here, no Kaggle account).
  The pipeline is built and unit-tested; the training run itself is the
  remaining step, and its measured eval is the number that matters.
