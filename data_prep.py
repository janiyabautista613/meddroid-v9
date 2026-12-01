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
from src.pairs import diag_only_example, training_pair


def upsample_five(pairs, diff_lens, max_copies=3):
    """Duplicate 5-entry pairs until 5 is the modal differential length.

    pairs: list of pair dicts; diff_lens: parallel list of differential
    lengths. Returns (new_pairs, new_diff_lens, n_added). Each 5-entry
    pair is duplicated at most (max_copies - 1) extra times. No-op when
    5 is already the mode or when there are no 5-entry pairs.
    """
    counts = Counter(diff_lens)
    if not counts:
        return pairs, diff_lens, 0
    mode_len, mode_count = counts.most_common(1)[0]
    if mode_len == 5:
        return pairs, diff_lens, 0
    five_idx = [i for i, L in enumerate(diff_lens) if L == 5]
    if not five_idx:
        return pairs, diff_lens, 0
    # need 5-entry count to exceed the current mode count
    need = mode_count - counts.get(5, 0) + 1
    added_pairs, added_lens = [], []
    copies = {i: 1 for i in five_idx}
    made = 0
    while made < need:
        progressed = False
        for i in five_idx:
            if made >= need:
                break
            if copies[i] < max_copies:
                added_pairs.append(pairs[i])
                added_lens.append(5)
                copies[i] += 1
                made += 1
                progressed = True
        if not progressed:
            break
    return pairs + added_pairs, diff_lens + added_lens, made


def build(parquet_path, resolver, limit=None, upsample=False,
          diag_only_ratio=0.0):
    """Build training examples from a parquet split.

    Returns (examples, full_pairs, report). examples is what gets
    written: full pairs (upsampled if requested) plus diagnosis-only
    auxiliary companions (train only, controlled by diag_only_ratio).
    full_pairs is the full-JSON pairs only, for token stats. The val
    split is built plain (upsample=False, diag_only_ratio=0.0).
    """
    pf = pq.ParquetFile(parquet_path)
    cols = ["case_prompt", "diagnostic_reasoning", "final_diagnosis"]
    full_pairs, diff_lens = [], []
    drop_reasons, method_mix = Counter(), Counter()
    n_facts, n_flags = Counter(), Counter()
    agree_count = 0
    loose_count = 0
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
            full_pairs.append(pair)
            diff_lens.append(stats["n_diff"])
            method_mix[stats["final_icd_method"]] += 1
            n_facts[stats["n_facts"]] += 1
            n_flags[stats["n_red_flags"]] += 1
            if stats.get("agree"):
                agree_count += 1
            loose_count += stats.get("loose_category_entries", 0)
        if limit and seen >= limit:
            break
    kept_unique = len(full_pairs)
    n_diff_pre = dict(sorted(Counter(diff_lens).items()))
    n_upsampled = 0
    if upsample and full_pairs:
        full_pairs, diff_lens, n_upsampled = upsample_five(full_pairs, diff_lens)
    n_full = len(full_pairs)
    examples = list(full_pairs)
    n_diag = 0
    if diag_only_ratio > 0:
        import random
        rng = random.Random(42)
        for p in full_pairs:
            if rng.random() < diag_only_ratio:
                examples.append(diag_only_example(p))
                n_diag += 1
        rng.shuffle(examples)  # deterministic mix, not all-full-then-all-diag
    report = {
        "rows": seen,
        "kept": kept_unique,
        "train_full": n_full,
        "diag_only": n_diag,
        "total_examples": len(examples),
        "upsampled_extra": n_upsampled,
        "agree": agree_count,
        "agree_rate": agree_count / max(1, kept_unique),
        "loose_category_entries": loose_count,
        "drop_reasons": dict(drop_reasons),
        "final_icd_method": dict(method_mix),
        "n_facts_dist": dict(sorted(n_facts.items())),
        "n_diff_dist": dict(sorted(Counter(diff_lens).items())),
        "n_diff_dist_pre_upsample": n_diff_pre,
        "n_red_flags_dist": dict(sorted(n_flags.items())),
    }
    return examples, full_pairs, report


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
    ap.add_argument("--diag-only-ratio", type=float, default=1.0,
                    help="fraction of train pairs that also get a "
                         "diagnosis-only auxiliary example (1.0 = 1:1 mix)")
    args = ap.parse_args()

    resolver = load_resolver(args.cm_json)
    print(f"ICD-10-CM index: {len(resolver.codes)} codes")

    for split, src, dst in (("train", args.train, args.out),
                            ("val", args.val, args.val_out)):
        # train only: upsample 5-entry pairs + diag-only companions.
        # val stays a plain, natural-distribution tuning set.
        is_train = (split == "train")
        examples, full_pairs, report = build(
            src, resolver, args.limit,
            upsample=is_train, diag_only_ratio=args.diag_only_ratio if is_train else 0.0)
        with open(dst, "w", encoding="utf-8") as f:
            for p in examples:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        print(f"\n== {split}: {report['rows']} rows -> {report['kept']} pairs "
              f"({report['kept'] / max(1, report['rows']):.1%} kept)")
        print(f"   full examples (after upsampling): {report['train_full']} "
              f"(+{report['upsampled_extra']} upsampled 5-entry duplicates)")
        print(f"   diagnosis-only companions: {report['diag_only']} "
              f"(total examples written: {report['total_examples']})")
        print(f"   working-diagnosis agrees with final: {report['agree']} "
              f"({report['agree_rate']:.1%})")
        print(f"   loose-category fill entries (ranks 2-5, weak codes): "
              f"{report['loose_category_entries']}")
        print("   drop reasons:", report["drop_reasons"])
        print("   final-diagnosis ICD-10 method:", report["final_icd_method"])
        print("   differential size dist:", report["n_diff_dist"])
        print("   differential size dist (pre-upsample):",
              report["n_diff_dist_pre_upsample"])
        print("   red-flags-per-case dist:", report["n_red_flags_dist"])
        if split == "train":
            print("   token stats (full pairs only):",
                  json.dumps(token_stats(full_pairs, args.tokenizer)))
    print("\nresolver stats:", resolver.stats)


if __name__ == "__main__":
    main()
