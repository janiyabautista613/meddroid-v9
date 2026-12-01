"""Fine-tune MedDroid-v9's LoRA on MedCaseReasoning pairs (Kaggle T4 x2).

Runs on Kaggle with the competition dataset attached:
    python finetune.py --pairs data/train_pairs.jsonl --out models/medroid-v9-ft

Steps:
  1. Load the Unsloth 4-bit MedGemma-4B-it base + the MedDroid-v9 LoRA
     adapter (CryptoGod97/meddroid-v9-lora) and continue training it.
  2. SFT on the {prompt, response} pairs from data_prep.py, masking the
     prompt so loss is only on the response (the strict Second Opinion JSON).
  3. Quick eval: score the trained model on a 20-case val sample with
     src/eval.py (top-1/3/5 word match + format validity).
  4. Save the LoRA adapter and export a Q4_K_M GGUF for submission.

Baseline to beat (MedDroid-v9, 20 cases): top-1 40% / top-3 50% / top-5 55%,
17/20 format problems. The pairs target format first: strict JSON, fact-ID
citations, valid ICD-10 codes.

Requires a Kaggle account + GPU (T4 x2) + a Hugging Face token with the
MedGemma licence accepted (set HF_TOKEN in Kaggle Secrets). See SUBMISSION.md.
"""

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------------------
# Defaults (match MedDroid-v9's own training where sensible)
# ---------------------------------------------------------------------------
BASE_MODEL = "unsloth/medgemma-4b-it-unsloth-bnb-4bit"
ADAPTER = "CryptoGod97/meddroid-v9-lora"
MAX_SEQ_LEN = 2048
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LR = 2e-5
EPOCHS = 3
BATCH = 4
GRAD_ACCUM = 4


def load_pairs(path, limit=None):
    pairs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                pairs.append(json.loads(line))
    if limit:
        pairs = pairs[:limit]
    return pairs


def format_example(tok, prompt, response):
    """Render one pair with the Gemma chat template (system + user + model)."""
    from src.prompts import SYSTEM_PROMPT
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": response},
    ]
    text = tok.apply_chat_template(messages, tokenize=False)
    return text


KAGGLE_DATA_MOUNTS = (
    # Competition datasets mount under /kaggle/input/competitions/<slug>/.
    # The older /kaggle/input/<slug>-data/ mount is kept as a fallback.
    "competitions/meddroid-v9-hackathon",
    "meddroid-v9-hackathon-data",
)


def resolve_path(local, kaggle_filename):
    """Prefer the Kaggle input copy when running on Kaggle, else local.

    kaggle_filename is the file name relative to the dataset mount root.
    Tries the competitions mount first, then the legacy mount.
    """
    for mount in KAGGLE_DATA_MOUNTS:
        kaggle = os.path.join("/kaggle/input", mount, kaggle_filename)
        if os.path.exists(kaggle):
            return kaggle
    return local


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=None,
                    help="default: data/train_pairs.jsonl (local) or the "
                         "Kaggle input copy")
    ap.add_argument("--val-pairs", default="data/val_pairs.jsonl")
    ap.add_argument("--val-parquet", default=None)
    ap.add_argument("--out", default="models/meddroid-v9-ft")
    ap.add_argument("--epochs", type=float, default=EPOCHS)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--grad-accum", type=int, default=GRAD_ACCUM)
    ap.add_argument("--max-seq-len", type=int, default=MAX_SEQ_LEN)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--eval-cases", type=int, default=20)
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--skip-gguf", action="store_true")
    args = ap.parse_args()

    pairs_path = args.pairs or resolve_path(
        "data/train_pairs.jsonl",
        "train_pairs.jsonl")
    pairs = load_pairs(pairs_path, args.limit)
    print(f"training pairs: {len(pairs)}")
    if not pairs:
        raise SystemExit("no training pairs — run data_prep.py first")

    import torch
    from unsloth import FastModel

    model, tokenizer = FastModel.from_pretrained(
        ADAPTER,  # loads base + the v9 LoRA adapter, continues training it
        max_seq_length=args.max_seq_len,
        load_in_4bit=True,
    )
    # The v9 adapter is ALREADY loaded by from_pretrained (Unsloth loads it
    # via PeftModel.from_pretrained(..., is_trainable=True), so its weights
    # are trainable). Calling get_peft_model again would stack a second LoRA
    # on top of it, and Unsloth refuses ("You already added LoRA adapters
    # to your model!"). So train the loaded adapter directly; only create a
    # fresh LoRA when the loaded model has no adapter (e.g. bare base model).
    # (peft_config is the duck-type check Unsloth itself uses: Unsloth patches
    # the PeftModel class in place, so an isinstance check is unreliable.)
    if hasattr(model, "peft_config"):
        cfg = model.peft_config["default"]
        print(f"continuing loaded LoRA adapter: r={cfg.r} "
              f"alpha={cfg.lora_alpha} target_modules={cfg.target_modules}")
    else:
        model = FastModel.get_peft_model(
            model,
            r=LORA_R,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
            lora_alpha=LORA_ALPHA,
            lora_dropout=LORA_DROPOUT,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=3407,
        )

    # ---- dataset: full text, with prompt masked at train time ------------
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    def to_text(ex):
        return {"text": format_example(tokenizer, ex["prompt"], ex["response"])}

    ds = Dataset.from_list(pairs).map(to_text, remove_columns=["prompt", "response"])

    # completion-only loss: mask everything up to the assistant header.
    # Gemma assistant turn starts with <start_of_turn>model
    response_template = "<start_of_turn>model\n"
    try:
        from trl import DataCollatorForCompletionOnlyLM
        collator = DataCollatorForCompletionOnlyLM(
            response_template, tokenizer=tokenizer)
        print("using completion-only loss (prompt masked)")
    except Exception as e:
        print(f"completion-only collator unavailable ({e}); training on full text")
        collator = None

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=ds,
        data_collator=collator,
        args=SFTConfig(
            per_device_train_batch_size=args.batch,
            gradient_accumulation_steps=args.grad_accum,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_ratio=0.05,
            logging_steps=10,
            save_strategy="no",
            optim="adamw_8bit",
            weight_decay=0.0,
            max_seq_length=args.max_seq_len,
            packing=False,
            report_to="none",
            seed=3407,
        ),
    )
    trainer.train()

    # ---- quick eval on a val sample (model still in GPU memory) ----------
    if not args.skip_eval:
        from src.eval import evaluate
        from src.facts import split_facts
        from src.prompts import build_user_prompt
        import pyarrow.parquet as pq

        val_path = args.val_parquet or resolve_path(
            "data/hf/data/val-00000-of-00001.parquet",
            "val.parquet")
        val = pq.read_table(
            val_path,
            columns=["case_prompt", "diagnostic_reasoning", "final_diagnosis"],
        ).to_pylist()
        rng = random.Random(42)
        sample = rng.sample(val, min(args.eval_cases, len(val)))
        cases = []
        for i, row in enumerate(sample):
            facts = split_facts(row["case_prompt"])
            # working diagnosis = first reasoning item (same rule as pairs.py)
            from src.facts import parse_reasoning_items
            items = parse_reasoning_items(row["diagnostic_reasoning"])
            wd = items[0]["diagnosis"] if items else row["final_diagnosis"]
            cases.append({
                "id": i,
                "prompt": build_user_prompt(facts, wd),
                "facts": facts,
                "working_diagnosis": wd,
                "truth": row["final_diagnosis"],
            })

        FastModel.for_inference(model)
        from src.prompts import SYSTEM_PROMPT

        def engine(user_prompt):
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ]
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer([text], return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=700,
                                     temperature=0.0, do_sample=False)
            return tokenizer.decode(
                out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        results, summary = evaluate(engine, cases)
        print("\n== post-training eval (20 val cases, seed 42) ==")
        print(json.dumps(summary, indent=2))
        bad = [r for r in results if not r["valid"]]
        print(f"format-invalid: {len(bad)}/{len(results)}")
        for r in bad[:5]:
            print("  case", r["id"], "problems:", r["problems"][:3])
        # V9 crashed here: args.out does not exist yet on a fresh run
        # (it is only created below, before saving the adapter).
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "eval_after_train.json"), "w") as f:
            json.dump({"summary": summary, "results": results}, f, indent=2)

    # ---- save adapter + export Q4_K_M GGUF -------------------------------
    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(os.path.join(args.out, "adapter"))
    tokenizer.save_pretrained(os.path.join(args.out, "adapter"))
    print(f"adapter saved to {args.out}/adapter")
    if not args.skip_gguf:
        model.save_pretrained_gguf(
            os.path.join(args.out, "gguf"),
            tokenizer=tokenizer,
            quantization_method="q4_k_m",
        )
        print(f"GGUF exported to {args.out}/gguf")
    print("done.")


if __name__ == "__main__":
    main()
