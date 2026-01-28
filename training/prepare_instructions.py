# ==============================
# File: training/prepare_instructions.py
# DTJ V3 — Contrastive + Latent Probe Dataset Builder (Final)
# ==============================

import json
import random
import argparse
import hashlib
from pathlib import Path
from typing import Dict, Any

SCHEMA_VERSION = "3.0"
HASH_BUCKETS = 32

PROMPT_MAIN = """<|DTJ|>
ARGUMENT:
{statement}

INTERNAL:
ARG_HASH:

RETURN_JSON:
"""

PROMPT_CONTRAST = """<|DTJ|>
ARGUMENT:
{statement}

RETURN_LABEL_ONLY:
"""

VALID_FALLACIES = [
    "Ad Hominem",
    "Strawman",
    "Slippery Slope",
    "False Dilemma",
    "Red Herring",
    "Appeal to Emotion",
    "Circular Reasoning",
    "Hasty Generalization",
    "None"
]


def llama_prompt_main(statement: str) -> str:
    return PROMPT_MAIN.format(statement=statement.strip())


def llama_prompt_contrast(statement: str) -> str:
    return PROMPT_CONTRAST.format(statement=statement.strip())


def bucket_hash(text: str) -> str:
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()
    bucket = int(h, 16) % HASH_BUCKETS
    return f"A{bucket}"


def make_json_target(sample: Dict[str, Any], arg_hash: str) -> str:
    primary = sample.get("primary_fallacy", "None")
    if primary not in VALID_FALLACIES:
        primary = "None"

    obj = {
        "primary": primary,
        "confidence": 0.95 if sample.get("logical_fallacy_detected", False) else 0.90,
        "schema_version": SCHEMA_VERSION
    }

    return f"ARG_HASH: {arg_hash}\n" + json.dumps(obj, ensure_ascii=False) + "<|eos|>"


def make_label_only(sample: Dict[str, Any]) -> str:
    primary = sample.get("primary_fallacy", "None")
    if primary not in VALID_FALLACIES:
        primary = "None"
    return primary + "<|eos|>"


def load_jsonl_safe(path: Path):
    records = []
    skipped = 0

    with open(path, "r", encoding="utf-8-sig") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"⚠️ Skipping bad JSON on line {i}: {e}")
                skipped += 1

    print(f"📄 Loaded {len(records)} records, skipped {skipped}")
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--val_ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    train_path = outdir / "train.jsonl"
    val_path = outdir / "val.jsonl"

    lines = load_jsonl_safe(Path(args.input))

    if len(lines) == 0:
        raise RuntimeError("No valid records found. Input file is not valid JSONL.")

    random.shuffle(lines)
    split = int(len(lines) * (1 - args.val_ratio))
    train, val = lines[:split], lines[split:]

    def write_split(data, path):
        with open(path, "w", encoding="utf-8") as f:
            for s in data:
                arg = s.get("original_statement", "").strip()
                contrast = s.get("contrast_statement", "").strip()

                if not arg or not contrast:
                    continue

                arg_hash = bucket_hash(arg)

                record = {
                    "prompt_main": llama_prompt_main(arg),
                    "completion_main": make_json_target(s, arg_hash),
                    "prompt_contrast": llama_prompt_contrast(contrast),
                    "completion_contrast": make_label_only({
                        "primary_fallacy": s.get("contrast_primary_fallacy", "None")
                    }),
                }

                # IMPORTANT: newline for JSONL
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    write_split(train, train_path)
    write_split(val, val_path)

    print("✅ DTJ V3 Dataset Created")
    print(f"Train: {len(train)}")
    print(f"Val:   {len(val)}")
    print(f"Schema Version: {SCHEMA_VERSION}")
    print(f"Hash Buckets: {HASH_BUCKETS}")
    print(f"Output: {outdir}")


if __name__ == "__main__":
    main()
