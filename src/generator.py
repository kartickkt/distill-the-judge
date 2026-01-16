import os
import json
import random
import hashlib
import time
from datetime import datetime, timezone
import boto3
from botocore.config import Config
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv
import threading


from schemas import LogicAudit, RawLogicAudit
from canonicalizer import extract_fallacies

# -------------------------------------------------
# Environment & client
# -------------------------------------------------
load_dotenv()

config = Config(
    region_name=os.getenv("AWS_REGION", "us-east-1"),
    retries={"max_attempts": 8, "mode": "standard"},
    connect_timeout=30,
    read_timeout=120,
)

bedrock = boto3.client("bedrock-runtime", config=config)

MODEL_ID = "us.anthropic.claude-3-7-sonnet-20250219-v1:0"

# -------------------------------------------------
# Rate limiting (Bedrock safety)
# -------------------------------------------------
MAX_INFLIGHT_REQUESTS = int(os.getenv("MAX_INFLIGHT_REQUESTS", 2))
REQUEST_SEMAPHORE = threading.Semaphore(MAX_INFLIGHT_REQUESTS)

MAX_RETRIES = 5
BASE_BACKOFF = 2.0  # seconds

# -------------------------------------------------
# Cached system prompt (SOFT-ENFORCED LABELING)
# -------------------------------------------------
SYSTEM_PROMPT = """
You are a Senior Logic Verifier specializing in identifying informal and formal fallacies. 
Your task is to generate complex, high-fidelity synthetic data for model distillation.

### CORE OPERATING RULES ###
- Statements must be realistic and mimic sophisticated real-world rhetoric.
- The explanation must be academic, precise, and professional.
- Output MUST be a single JSON object. 
- IMPORTANT: Return ONLY the JSON. DO NOT use markdown code blocks.

### LABELING RULE ###
In the `fallacy_type` field, explicitly name the PRIMARY logical fallacy using one of these labels:
Ad Hominem, Strawman, Slippery Slope, False Dilemma, Red Herring, Appeal to Emotion,
Circular Reasoning, Hasty Generalization.

You may mention secondary fallacies in natural language if relevant.

### LOGICAL FALLACY KNOWLEDGE BASE & GOLD-STANDARD EXAMPLES ###

Example 1 (Slippery Slope):
Statement: "If we allow the municipal government to install these traffic cameras, it represents the first step toward a total surveillance state where every private movement is logged in a centralized database, leading inevitably to the erosion of all civil liberties."
Result: {
    "original_statement": "If we allow the municipal government to install these traffic cameras...",
    "logical_fallacy_detected": true,
    "fallacy_type": "Slippery Slope",
    "explanation": "The argument posits an extreme end-state (totalitarianism) as the unavoidable consequence of a minor initial action (traffic cameras) without demonstrating the logical necessity of the intervening steps."
}

Example 2 (Ad Hominem):
Statement: "We should remain skeptical of Dr. Aris's latest nutritional study; after all, he was sanctioned for a minor clerical error in his tax filings five years ago, which calls his entire scientific integrity into question."
Result: {
    "original_statement": "We should remain skeptical of Dr. Aris's latest nutritional study...",
    "logical_fallacy_detected": true,
    "fallacy_type": "Ad Hominem",
    "explanation": "The critique focuses on a personal financial error unrelated to the researcher's scientific methodology, attempting to invalidate the data by attacking the person's character."
}

Example 3 (Strawman):
Statement: "The opposition party wants to increase the budget for public parks; it is clear they value the comfort of squirrels over the safety of our citizens on the streets."
Result: {
    "original_statement": "The opposition party wants to increase the budget for public parks...",
    "logical_fallacy_detected": true,
    "fallacy_type": "Strawman",
    "explanation": "The speaker replaces a moderate position (park funding) with an absurdly exaggerated one (valuing squirrels over humans) to make the argument easier to defeat."
}

Example 4 (False Dilemma):
Statement: "Investment in nuclear energy is our only choice; either we embrace the atom or we resign ourselves to a pre-industrial standard of living within the next decade."
Result: {
    "original_statement": "Investment in nuclear energy is our only choice...",
    "logical_fallacy_detected": true,
    "fallacy_type": "False Dilemma",
    "explanation": "The argument artificially constrains the available options to two extremes, ignoring viable alternatives such as renewable energy integration or carbon capture technologies."
}

Example 5 (Red Herring):
Statement: "The CEO was asked about the company's recent environmental fines, but he responded by detailing the thousands of jobs the firm provides to local residents and its history of charitable donations."
Result: {
    "original_statement": "The CEO was asked about the company's recent environmental fines...",
    "logical_fallacy_detected": true,
    "fallacy_type": "Red Herring",
    "explanation": "The speaker introduces irrelevant but positive information (job creation/charity) to divert the focus from a specific critical inquiry regarding legal or environmental violations."
}

Example 6 (Appeal to Emotion):
Statement: "You must support this new tax initiative; if you don't, you are essentially telling every struggling grandmother in this city that you don't care if she can't afford her life-saving medicine."
Result: {
    "original_statement": "You must support this new tax initiative...",
    "logical_fallacy_detected": true,
    "fallacy_type": "Appeal to Emotion",
    "explanation": "The argument relies on evocative, emotionally charged imagery to guilt the audience into agreement, rather than presenting a logical or fiscal defense of the tax policy."
}

### ACADEMIC DEFINITIONS FOR CONTEXTUAL PADDING ###
To ensure high lexical density and prompt caching efficiency, the model must recognize the following:
Informal fallacies are a type of incorrect argument in natural language. The flaw in the argument is not necessarily due to its form (unlike formal fallacies), but rather its content and context. Despite being incorrect, informal fallacies may appear to be valid and can therefore be persuasive. These errors in reasoning often result from psychological biases or rhetorical manipulation.

A formal fallacy, deductive fallacy, logical fallacy or non sequitur is a flaw in the structure of a deductive argument which renders the argument invalid. The flaw can neatly be expressed in standard system of logic. Such an argument is always considered to be wrong. The presence of the formal fallacy in a deductive argument does not imply anything about the argument's premises or its conclusion. Both may actually be true, or may even be more probable as a result of the argument, but the deductive argument is still invalid because the conclusion does not follow from the premises in the manner described. By extension, an argument can contain a formal fallacy even if the argument is not a deductive one; for instance an inductive argument that incorrectly applies principles of probability or causality can be said to commit a formal fallacy.

### LOGIC AUDIT STIPULATIONS ###
When generating data, apply the principles of the Principle of Charity. Even the fallacious statements should have a 'veneer' of respectability. Avoid carictature. Focus on high-stakes domains such as biomedical ethics, international trade law, and theoretical physics. Use terms like 'ontological,' 'epistemological,' 'syllogistic,' and 'non-sequitur.' 

(This extended text ensures the system prompt meets the minimum 1024 token requirement for active prompt caching on the Amazon Bedrock infrastructure).
"""

# -------------------------------------------------
# Helpers
# -------------------------------------------------
def next_dataset_version(base_dir="data/datasets"):
    os.makedirs(base_dir, exist_ok=True)
    versions = [
        int(d[1:]) for d in os.listdir(base_dir)
        if d.startswith("v") and d[1:].isdigit()
    ]
    return f"v{max(versions) + 1 if versions else 1}"


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]

# -------------------------------------------------
# One sample generation
# -------------------------------------------------
def generate_logic_audit(task: dict) -> LogicAudit | None:
    try:
        # -----------------------------
        # Prompt construction
        # -----------------------------
        if task["mode"] == "fallacy":
            user_prompt = (
                f"Generate a subtle, realistic argument containing the logical fallacy: "
                f"{task['fallacy']}. Return ONLY the JSON object."
            )
        else:
            user_prompt = (
                "Generate a rigorous, logically valid argument in a high-stakes academic or policy domain. "
                "Ensure NO logical fallacy is present. "
                "Set logical_fallacy_detected to false, fallacy_type to an empty string, "
                "and explain briefly why the reasoning is valid. "
                "Return ONLY the JSON object."
            )

        # -----------------------------
        # Bedrock call
        # -----------------------------
        response = None

        for attempt in range(MAX_RETRIES):
            try:
                with REQUEST_SEMAPHORE:
                    response = bedrock.converse(
                        modelId=MODEL_ID,
                        system=[
                            {"text": SYSTEM_PROMPT},
                            {"cachePoint": {"type": "default"}}
                        ],
                        messages=[{
                            "role": "user",
                            "content": [{"text": user_prompt}]
                        }],
                        inferenceConfig={"temperature": 0.8}
                    )
                break

            except Exception as e:
                if "ThrottlingException" in str(e):
                    sleep_time = BASE_BACKOFF * (2 ** attempt)
                    print(f"⏳ Throttled — backing off {sleep_time:.1f}s")
                    time.sleep(sleep_time)
                else:
                    raise
        if response is None:
            raise RuntimeError("Max retries exceeded for Bedrock request")


        text = "".join(
            b["text"] for b in response["output"]["message"]["content"]
            if "text" in b
        )

        # -----------------------------
        # Raw schema validation (Claude format)
        # -----------------------------
        raw = RawLogicAudit.model_validate_json(text)

        # -----------------------------
        # Canonicalization
        # -----------------------------
        teacher_label = raw.fallacy_type or ""
        found = extract_fallacies(teacher_label)

        audit = LogicAudit(
            original_statement=raw.original_statement,
            logical_fallacy_detected=raw.logical_fallacy_detected,
            primary_fallacy=found[0] if found else "",
            secondary_fallacies=found[1:] if len(found) > 1 else [],
            teacher_label_raw=teacher_label,
            explanation=raw.explanation
        )

        # -----------------------------
        # Enforcement policy (LOW DROP, HIGH SIGNAL)
        # -----------------------------
        if task["mode"] == "fallacy":
            audit.logical_fallacy_detected = True

            # Accept if the requested fallacy is semantically present
            if task["fallacy"] not in found:
                print("❌ REJECTED | Requested:", task["fallacy"], "| Found:", found, "| Raw:", teacher_label)
                return None
        else:
            # Clean must be truly clean
            if audit.logical_fallacy_detected:
                print("❌ REJECTED | Clean sample flagged as fallacy | Raw:", teacher_label)
                return None
            if found:
                print("❌ REJECTED | Clean sample but fallacy detected | Found:", found)
                return None

        return audit

    except Exception as e:
        print("⚠️ EXCEPTION:", str(e))
        return None

# -------------------------------------------------
# Dataset generation + manifest
# -------------------------------------------------
def generate_dataset(
    fallacies: list[str],
    samples_per_fallacy: int,
    clean_ratio: float = 0.4,
    max_workers: int = 4,
    max_drop_rate: float = 0.15,
    log_every: int = 50,
):
    start_time = time.time()

    version = next_dataset_version()
    dataset_dir = f"data/datasets/{version}"
    os.makedirs(dataset_dir, exist_ok=True)

    data_path = f"{dataset_dir}/logic_audit.jsonl"
    manifest_path = f"{dataset_dir}/manifest.json"

    tasks = []

    for f in fallacies:
        for _ in range(samples_per_fallacy):
            tasks.append({"mode": "fallacy", "fallacy": f})

    num_clean = int(len(tasks) * clean_ratio / (1 - clean_ratio))
    for _ in range(num_clean):
        tasks.append({"mode": "clean", "fallacy": None})

    random.shuffle(tasks)

    attempted = len(tasks)
    accepted = 0
    dropped = 0
    counts = {"true": 0, "false": 0}
    last_logged = 0

    print(f"🚀 Starting dataset {version}")
    print(f"📦 Tasks: {attempted}")

    with open(data_path, "w", encoding="utf-8") as f:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(generate_logic_audit, t) for t in tasks]

            for future in as_completed(futures):
                result = future.result()
                if result:
                    f.write(result.model_dump_json() + "\n")
                    accepted += 1
                    if result.logical_fallacy_detected:
                        counts["true"] += 1
                    else:
                        counts["false"] += 1
                else:
                    dropped += 1

                if accepted > 0 and accepted % log_every == 0 and accepted != last_logged:
                    elapsed = int(time.time() - start_time)
                    print(
                        f"[{elapsed//60}m{elapsed%60}s] "
                        f"Accepted: {accepted} | Dropped: {dropped}"
                    )
                    last_logged = accepted

    drop_rate = dropped / attempted
    elapsed_minutes = max((time.time() - start_time) / 60, 1e-6)
    samples_per_minute = round(accepted / elapsed_minutes, 2)


    print(f"\n📊 Final stats — Accepted: {accepted}, Dropped: {dropped}")

    if drop_rate > max_drop_rate:
        print(f"❌ Drop rate {drop_rate:.2%} exceeds threshold. Dataset INVALID.")
        return

    manifest = {
        "dataset_name": "logic_audit",
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "generator": {
            "teacher_model": MODEL_ID,
            "api": "bedrock-converse",
            "temperature": 0.8,
        },
        "schema": "LogicAudit",
        "counts": {
            "total": accepted,
            "fallacy_true": counts["true"],
            "fallacy_false": counts["false"],
        },
        "fallacy_types": fallacies,
        "quality": {
            "attempted": attempted,
            "accepted": accepted,
            "dropped": dropped,
            "drop_rate": round(drop_rate, 4),
            "throughput": {
                "samples_per_minute": samples_per_minute,
                "max_inflight_requests": MAX_INFLIGHT_REQUESTS,
                "max_workers": max_workers
            }
        },
        "prompt": {
            "system_prompt_hash": prompt_hash(SYSTEM_PROMPT)
        }
    }

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"\n✅ Dataset {version} created successfully")
    print(f"📁 {dataset_dir}")

# -------------------------------------------------
# Entry point
# -------------------------------------------------
if __name__ == "__main__":
    FALLACIES = [
        "Ad Hominem",
        "Strawman",
        "Slippery Slope",
        "False Dilemma",
        "Red Herring",
        "Appeal to Emotion",
        "Circular Reasoning",
        "Hasty Generalization",
    ]

    generate_dataset(
        fallacies=FALLACIES,
        samples_per_fallacy=1000,   
        clean_ratio=0.4,
        max_workers=4,
        max_drop_rate=0.25,
        log_every=100,
    )
