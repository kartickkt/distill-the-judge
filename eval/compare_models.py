import os
import json
import time
import torch
import subprocess
from tqdm import tqdm

from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel


# ============================
# CONFIG
# ============================

BASE_MODEL = "meta-llama/Llama-3.2-3B-Instruct"

# Path where you extracted model.tar.gz from S3
LORA_PATH = "/home/ubuntu/models/dtj_lora"

# Eval set (versioned in Git)
DATASET_PATH = "eval_set.jsonl"

# Output S3 bucket (system of record)
S3_EVAL_PREFIX = "s3://distill-the-judge-kartick-us-east-1/eval-reports/"

MAX_NEW_TOKENS = 256
TEMPERATURE = 0.2


# ============================
# QUANTIZATION (4-bit NF4)
# ============================

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True
)


# ============================
# UTILS
# ============================

def assert_cuda():
    print("Torch CUDA available:", torch.cuda.is_available())
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA NOT AVAILABLE — this will run on CPU. Aborting.")

    gpu_name = torch.cuda.get_device_name(0)
    print("GPU:", gpu_name)
    return gpu_name


def load_eval_data(path):
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            samples.append(json.loads(line))
    print(f"Loaded {len(samples)} eval samples")
    return samples


# ============================
# METRICS
# ============================

def score_prediction(pred, target):
    """
    Task-specific metric:
    - JSON validity
    - Primary fallacy match
    """
    try:
        pred_json = json.loads(pred)
    except Exception:
        return {"valid_json": 0, "primary_match": 0}

    valid_json = 1
    primary_match = int(
        pred_json.get("primary", "").strip().lower()
        == target.get("primary", "").strip().lower()
    )

    return {
        "valid_json": valid_json,
        "primary_match": primary_match,
    }


# ============================
# INFERENCE
# ============================

def run_with_latency(model, tokenizer, samples, label):
    print(f"\n=== Running {label} ===")

    results = []
    latencies = []
    token_counts = []

    # -----------------
    # Warmup
    # -----------------
    print("Warming up model...")
    warmup_prompt = samples[0]["prompt"]
    warm_inputs = tokenizer(warmup_prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        _ = model.generate(
            **warm_inputs,
            max_new_tokens=32
        )

    # -----------------
    # Eval Loop
    # -----------------
    for s in tqdm(samples):
        prompt = s["prompt"]
        target = json.loads(s["completion"].replace("<|eot_id|>", "").strip())

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        start = time.time()
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                temperature=TEMPERATURE
            )
        end = time.time()

        latency = end - start
        latencies.append(latency)

        gen_tokens = output.shape[-1] - inputs["input_ids"].shape[-1]
        token_counts.append(gen_tokens)

        gen_ids = output[0][inputs["input_ids"].shape[-1]:]
        pred = tokenizer.decode(gen_ids, skip_special_tokens=True)

        score = score_prediction(pred, target)

        results.append(score)

    return results, latencies, token_counts


# ============================
# SUMMARY
# ============================

def summarize(results, latencies, tokens):
    total = len(results)

    return {
        "samples": total,
        "json_valid_rate": round(sum(r["valid_json"] for r in results) / total, 4),
        "primary_accuracy": round(sum(r["primary_match"] for r in results) / total, 4),
        "mean_latency_sec": round(sum(latencies) / total, 4),
        "p95_latency_sec": round(sorted(latencies)[int(0.95 * total) - 1], 4),
        "tokens_per_second": round(sum(tokens) / sum(latencies), 2),
    }


# ============================
# MAIN
# ============================

def main():
    print("\n=== Distill-the-Judge | GPU Promotion Eval ===\n")

    gpu_name = assert_cuda()
    samples = load_eval_data(DATASET_PATH)

    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token

    # -----------------
    # BASE MODEL
    # -----------------
    print("\nLoading BASE model...")
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        device_map="auto",
        quantization_config=bnb_config
    )
    base_model.eval()

    # -----------------
    # FINE-TUNED MODEL
    # -----------------
    print("\nLoading FINE-TUNED model (Base + LoRA)...")
    ft_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        device_map="auto",
        quantization_config=bnb_config
    )

    if not os.path.exists(LORA_PATH):
        raise RuntimeError(f"LoRA path not found: {LORA_PATH}")

    ft_model = PeftModel.from_pretrained(ft_model, LORA_PATH)
    ft_model.eval()

    # -----------------
    # RUN EVAL
    # -----------------
    base_results, base_lat, base_tokens = run_with_latency(
        base_model, tokenizer, samples, "BASE MODEL"
    )

    ft_results, ft_lat, ft_tokens = run_with_latency(
        ft_model, tokenizer, samples, "FINE-TUNED MODEL"
    )

    # -----------------
    # REPORT
    # -----------------
    base_summary = summarize(base_results, base_lat, base_tokens)
    ft_summary = summarize(ft_results, ft_lat, ft_tokens)

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "gpu": gpu_name,
        "base_model": BASE_MODEL,
        "lora_path": LORA_PATH,
        "base": base_summary,
        "fine_tuned": ft_summary
    }

    print("\n===== FINAL REPORT =====")
    print(json.dumps(report, indent=2))

    out_path = f"eval_report_{int(time.time())}.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nSaved locally to {out_path}")

    # -----------------
    # UPLOAD TO S3
    # -----------------
    print("\nUploading report to S3...")
    subprocess.run(
        ["aws", "s3", "cp", out_path, S3_EVAL_PREFIX],
        check=True
    )

    print(f"Uploaded to {S3_EVAL_PREFIX}{out_path}")
    print("\n=== Evaluation Complete ===\n")


if __name__ == "__main__":
    main()
