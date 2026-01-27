import json
import random
import argparse
from pathlib import Path
from typing import Dict, Any

SCHEMA_VERSION = "2.0"

PROMPT_TEMPLATE = """<|DTJ|>
ARGUMENT:
{statement}

RETURN_JSON:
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

def llama_prompt(statement: str) -> str:
    return PROMPT_TEMPLATE.format(statement=statement.strip())


def make_target(sample: Dict[str, Any]) -> str:
    primary = sample["primary_fallacy"]
    if primary not in VALID_FALLACIES:
        primary = "None"

    obj = {
        "primary": primary,
        "secondary": sample.get("secondary_fallacies", []),
        "confidence": 0.95 if sample["logical_fallacy_detected"] else 0.90,
        "schema_version": SCHEMA_VERSION
    }

    return json.dumps(obj, ensure_ascii=False) + "<|eos|>"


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

    with open(args.input, "r", encoding="utf-8") as f:
        lines = [json.loads(l) for l in f]

    random.shuffle(lines)
    split = int(len(lines) * (1 - args.val_ratio))
    train, val = lines[:split], lines[split:]

    def write_split(data, path):
        with open(path, "w", encoding="utf-8") as f:
            for s in data:
                record = {
                    "prompt": llama_prompt(s["original_statement"]),
                    "completion": make_target(s),
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    write_split(train, train_path)
    write_split(val, val_path)

    print("✅ DTJ V2 Dataset Created")
    print(f"Train: {len(train)}")
    print(f"Val:   {len(val)}")
    print(f"Schema Version: {SCHEMA_VERSION}")
    print(f"Output: {outdir}")


if __name__ == "__main__":
    main()
