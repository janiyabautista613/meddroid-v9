"""Build {prompt, response} training pairs from MedCaseReasoning (CPU).

Usage:
    python data_prep.py --out data/train_pairs.jsonl --val-out data/val_pairs.jsonl

Reads data/hf/data/train-00000-of-00001.parquet (+ val), resolves ICD-10
codes via src/icd.py, and writes JSONL pairs. Prints a build report:
pairs kept, drop reasons, ICD-10 method mix, and (if the tokenizer is
available) prompt/response token-length stats for choosing seq len.
"""

import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pyarrow.parquet as pq

from src.icd import load_resolver
from src.pairs import training_pair


def build(parquet_path, resolver, limit=None):
    pf = pq.ParquetFile(parquet_path)
    cols = ["case_prompt", "diagnostic_reasoning", "final_diagnosis"]
    pairs, drop_reasons, method_mix = [], Counter(), Counter()
    n_facts, n_diff, n_flags = Counter(), Counter(), Counter()
    seen = 0
    for batch in pf.iter_batches(batch_size=512, columns=cols):
        for row in batch.to_pylist():
            seen += 1
            if limit and seen > limit:
                break
            pair, stats = training_pair(row, resolver)
            if pair is None:
                drop_reasons[stats["dropped"]] += 1
                continue
            pairs.append(pair)
            method_mix[stats["final_icd_method"]] += 1
            n_facts[stats["n_facts"]] += 1
            n_diff[stats["n_diff"]] += 1
            n_flags[stats["n_red_flags"]] += 1
        if limit and seen >= limit:
            break
    return pairs, {
        "rows": seen,
        "kept": len(pairs),
        "drop_reasons": dict(drop_reasons),
        "final_icd_method": dict(method_mix),
        "n_facts_dist": dict(sorted(n_facts.items())),
        "n_diff_dist": dict(sorted(n_diff.items())),
        "n_red_flags_dist": dict(sorted(n_flags.items())),
    }


def token_stats(pairs, tokenizer_dir, sample=500):
    """Token-length stats on a sample (keeps memory low)."""
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(tokenizer_dir)
    except Exception as e:
        return {"error": f"tokenizer unavailable: {e}"}
    import random
    import statistics
    sample_pairs = random.Random(42).sample(pairs, min(sample, len(pairs)))
    plens, rlens = [], []
    for p in sample_pairs:
        plens.append(len(tok(p["prompt"])["input_ids"]))
        rlens.append(len(tok(p["response"])["input_ids"]))
    def q(xs, f):
        return sorted(xs)[min(len(xs) - 1, int(len(xs) * f))]
    return {
        "prompt_tokens": {"median": int(statistics.median(plens)),
                          "p90": q(plens, 0.9), "p99": q(plens, 0.99),
                          "max": max(plens)},
        "response_tokens": {"median": int(statistics.median(rlens)),
                            "p90": q(rlens, 0.9), "p99": q(rlens, 0.99),
                            "max": max(rlens)},
        "total_p99": q([a + b for a, b in zip(plens, rlens)], 0.99),
        "total_max": max(a + b for a, b in zip(plens, rlens)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/hf/data/train-00000-of-00001.parquet")
    ap.add_argument("--val", default="data/hf/data/val-00000-of-00001.parquet")
    ap.add_argument("--out", default="data/train_pairs.jsonl")
    ap.add_argument("--val-out", default="data/val_pairs.jsonl")
    ap.add_argument("--cm-json", default="data/icd10cm_full.json")
    ap.add_argument("--tokenizer", default="data/lora")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    resolver = load_resolver(args.cm_json)
    print(f"ICD-10-CM index: {len(resolver.codes)} codes")

    for split, src, dst in (("train", args.train, args.out),
                            ("val", args.val, args.val_out)):
        pairs, report = build(src, resolver, args.limit)
        with open(dst, "w", encoding="utf-8") as f:
            for p in pairs:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        print(f"\n== {split}: {report['rows']} rows -> {report['kept']} pairs "
              f"({report['kept'] / max(1, report['rows']):.1%} kept)")
        print("   drop reasons:", report["drop_reasons"])
        print("   final-diagnosis ICD-10 method:", report["final_icd_method"])
        print("   differential size dist:", report["n_diff_dist"])
        print("   red-flags-per-case dist:", report["n_red_flags_dist"])
        if split == "train":
            print("   token stats:", json.dumps(token_stats(pairs, args.tokenizer)))
    print("\nresolver stats:", resolver.stats)


if __name__ == "__main__":
    main()
