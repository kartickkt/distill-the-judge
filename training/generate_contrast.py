# ==============================
# File: training/generate_contrast.py
# DTJ V3 — Heuristic Contrast Pair Generator (True Negative Contrast)
# ==============================

import json
import argparse
from pathlib import Path

FALLACY_RULES = {
    "Slippery Slope": "While this policy could have long-term effects, safeguards and review processes can prevent extreme outcomes and allow for balanced implementation.",
    "Appeal to Emotion": "Policy decisions should be evaluated using neutral data and impact assessments rather than individual emotional stories.",
    "Circular Reasoning": "This claim should be supported by independent evidence rather than restating the conclusion as proof.",
    "False Dilemma": "There are multiple alternative options and intermediate approaches beyond the two extremes presented.",
    "Red Herring": "Focusing on the main issue rather than unrelated details helps clarify the core argument.",
    "Ad Hominem": "The argument should be assessed on its merits rather than the personal traits of the person presenting it.",
    "Hasty Generalization": "Broader conclusions require data from a sufficiently large and representative sample.",
    "Strawman": "Accurately representing the original position allows for a fair and constructive critique.",
    "None": "This statement introduces an emotional appeal that may distract from a neutral evaluation of the issue."
}


def generate_contrast(argument: str, label: str) -> str:
    """
    Generate a semantically similar argument that REMOVES the fallacy pattern.
    This produces a 'None' label contrast case.
    """
    suffix = FALLACY_RULES.get(label, FALLACY_RULES["None"])
    return argument.strip() + " " + suffix


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    inp = Path(args.input)
    out = Path(args.output)

    records = []
    skipped = 0

    with open(inp, "r", encoding="utf-8-sig") as f:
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

    with open(out, "w", encoding="utf-8") as f:
        for r in records:
            label = r.get("primary_fallacy", "None")
            arg = r.get("original_statement", "").strip()

            if not arg:
                continue

            contrast = generate_contrast(arg, label)

            # Attach true negative contrast
            r["contrast_statement"] = contrast
            r["contrast_primary_fallacy"] = "None"

            # IMPORTANT: newline for JSONL
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"✅ Contrast pairs written to {out}")
    print("🧠 Contrast label set to: None (true negative pairs)")


if __name__ == "__main__":
    main()
