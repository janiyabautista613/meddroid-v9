"""Score a MedDroid-v9 adapter (baseline or fine-tuned) on val cases.

Runs on Kaggle T4 (Unsloth + transformers, GPU) or anywhere with a GPU:
    python evaluate_model.py --adapter CryptoGod97/meddroid-v9-lora
    python evaluate_model.py --adapter models/meddroid-v9-ft/adapter --cases 20

Prints top-1/3/5 word match + format validity + per-case problems, and
writes eval_results.json next to the adapter. The 20 cases are a fixed
seed-42 sample of val.parquet (mirrors the starter's 20 test cases).
"""

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

BASE_MODEL = "unsloth/medgemma-4b-it-unsloth-bnb-4bit"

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
    ap.add_argument("--adapter", default="CryptoGod97/meddroid-v9-lora")
    ap.add_argument("--val-parquet", default=None)
    ap.add_argument("--cases", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-new-tokens", type=int, default=700)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import torch
    from unsloth import FastModel

    from src.eval import evaluate
    from src.facts import parse_reasoning_items, split_facts
    from src.prompts import SYSTEM_PROMPT, build_user_prompt
    import pyarrow.parquet as pq

    val_path = args.val_parquet or resolve_path(
        "data/hf/data/val-00000-of-00001.parquet",
        "val.parquet")
    val = pq.read_table(
        val_path,
        columns=["case_prompt", "diagnostic_reasoning", "final_diagnosis"],
    ).to_pylist()
    sample = random.Random(args.seed).sample(val, min(args.cases, len(val)))
    cases = []
    for i, row in enumerate(sample):
        facts = split_facts(row["case_prompt"])
        items = parse_reasoning_items(row["diagnostic_reasoning"])
        wd = items[0]["diagnosis"] if items else row["final_diagnosis"]
        cases.append({
            "id": i,
            "prompt": build_user_prompt(facts, wd),
            "facts": facts,
            "working_diagnosis": wd,
            "truth": row["final_diagnosis"],
        })
    print(f"scoring {len(cases)} cases (seed {args.seed})")

    model, tokenizer = FastModel.from_pretrained(
        args.adapter, max_seq_length=2048, load_in_4bit=True)
    FastModel.for_inference(model)

    def engine(user_prompt):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer([text], return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                                 temperature=0.0, do_sample=False)
        return tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    results, summary = evaluate(engine, cases)
    print(json.dumps(summary, indent=2))
    bad = [r for r in results if not r["valid"]]
    print(f"format-invalid: {len(bad)}/{len(results)}")
    from collections import Counter
    probs = Counter(p for r in bad for p in r["problems"])
    print("top format problems:", probs.most_common(8))
    for r in results:
        if not r["top1"]:
            print(f"  case {r['id']}: top1 MISS (top3={r['top3']}) "
                  f"problems={r['problems'][:2]}")
    out_path = args.out or os.path.join(
        os.path.dirname(args.adapter.rstrip("/")) or ".", "eval_results.json")
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
