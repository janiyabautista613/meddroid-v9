"""Smoke-test the published MedDroid-v9 GGUF on CPU (llama.cpp).

Scores the BASELINE model on 20 val cases (seed 42) with src/eval.py —
the number the fine-tune must beat. Slow on 4 CPU cores (~2-4 tok/s),
so it defaults to 3 cases; use --cases 20 for the full baseline.

    python smoke_baseline.py --cases 3
    python smoke_baseline.py --cases 20 --out data/baseline_eval.json
"""

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

GGUF = "data/gguf/medgemma-4b-it.Q4_K_M.gguf"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=GGUF)
    ap.add_argument("--val-parquet", default="data/hf/data/val-00000-of-00001.parquet")
    ap.add_argument("--cases", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tokens", type=int, default=700)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from llama_cpp import Llama
    import pyarrow.parquet as pq

    from src.eval import evaluate
    from src.facts import parse_reasoning_items, split_facts
    from src.prompts import SYSTEM_PROMPT, build_user_prompt

    val = pq.read_table(
        args.val_parquet,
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
    print(f"scoring {len(cases)} cases with {args.gguf}")

    llm = Llama(model_path=args.gguf, n_ctx=2048, n_threads=4, verbose=False)

    def engine(user_prompt):
        text = (
            "<bos><start_of_turn>user\n"
            f"{SYSTEM_PROMPT}\n\n{user_prompt}"
            "<end_of_turn>\n<start_of_turn>model\n"
        )
        out = llm(text, max_tokens=args.max_tokens, temperature=0.0,
                  stop=["<end_of_turn>"])
        return out["choices"][0]["text"]

    results, summary = evaluate(engine, cases)
    print(json.dumps(summary, indent=2))
    for r in results:
        print(f"  case {r['id']}: valid={r['valid']} top1={r['top1']} "
              f"top3={r['top3']} top5={r['top5']} problems={r['problems'][:2]}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"summary": summary, "results": results}, f, indent=2)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
