import json
import random
import argparse
from pathlib import Path
from typing import Dict, Any

SYSTEM_PROMPT = """You are Distill-the-Judge, an AI system that verifies logical reasoning in academic and policy arguments.
Your task is to detect logical fallacies and return a structured JSON verdict.

Rules:
- Output MUST be valid JSON
- Use the specified schema
- Be concise and academic
"""

USER_TEMPLATE = """Analyze the following statement:

{statement}

Return your verdict as JSON using this schema:
{schema}
"""

SCHEMA = """{
  "fallacy": true|false,
  "primary": "Ad Hominem|Strawman|Slippery Slope|False Dilemma|Red Herring|Appeal to Emotion|Circular Reasoning|Hasty Generalization|",
  "secondary": [],
  "confidence": 0.0,
  "explanation": "string"
}"""


def llama_prompt(statement: str) -> str:
    return (
        "<|begin_of_text|>\n"
        "<|start_header_id|>system<|end_header_id|>\n"
        f"{SYSTEM_PROMPT}\n"
        "<|eot_id|>\n"
        "<|start_header_id|>user<|end_header_id|>\n"
        f"{USER_TEMPLATE.format(statement=statement, schema=SCHEMA)}\n"
        "<|eot_id|>\n"
        "<|start_header_id|>assistant<|end_header_id|>\n"
    )


def make_target(sample: Dict[str, Any]) -> str:
    return json.dumps(
        {
            "fallacy": sample["logical_fallacy_detected"],
            "primary": sample["primary_fallacy"],
            "secondary": sample["secondary_fallacies"],
            "confidence": 0.95 if sample["logical_fallacy_detected"] else 0.90,
            "explanation": sample["explanation"].strip(),
        },
        ensure_ascii=False,
    ) + "\n<|eot_id|>"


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

    print("✅ Instruction dataset created")
    print(f"Train: {len(train)} samples")
    print(f"Val:   {len(val)} samples")
    print(f"Output: {outdir}")


if __name__ == "__main__":
    main()
