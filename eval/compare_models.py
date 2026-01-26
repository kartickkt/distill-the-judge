import os
import json
import time
import torch
from tqdm import tqdm
from dotenv import load_dotenv
from huggingface_hub import login
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# ----------------------------
# CONFIG
# ----------------------------
BASE_MODEL = "meta-llama/Llama-3.2-3B-Instruct"
LORA_PATH = "../dtj_coldstart"

DATASET_PATH = "./eval_set.jsonl"
MAX_NEW_TOKENS = 256

# ----------------------------
# AUTH
# ----------------------------
load_dotenv()
hf_token = os.getenv("HF_TOKEN")

if not hf_token:
    raise RuntimeError("HF_TOKEN not found in .env")

login(token=hf_token)

# ----------------------------
# LOAD EVAL DATA
# ----------------------------
def load_eval_data(path):
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            samples.append(json.loads(line))
    return samples

# ----------------------------
# METRICS
# ----------------------------
def score_prediction(pred, target):
    """
    Task-specific metric:
    - JSON valid
    - Primary fallacy matches
    """
    try:
        pred_json = json.loads(pred)
    except:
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

# ----------------------------
# INFERENCE
# ----------------------------
def run_model(model, tokenizer, samples, label):
    results = []
    print(f"\n=== Running {label} ===")

    for s in tqdm(samples):
        prompt = s["prompt"]
        target = json.loads(s["completion"].replace("<|eot_id|>", "").strip())

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                temperature=0.2
            )

        pred = tokenizer.decode(output[0], skip_special_tokens=True)
        score = score_prediction(pred, target)

        results.append(score)

    return results

# ----------------------------
# AGGREGATE
# ----------------------------
def summarize(results):
    total = len(results)
    return {
        "json_valid_rate": sum(r["valid_json"] for r in results) / total,
        "primary_accuracy": sum(r["primary_match"] for r in results) / total,
        "samples": total
    }

# ----------------------------
# MAIN
# ----------------------------
def main():
    print("Loading eval set...")
    samples = load_eval_data(DATASET_PATH)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token

    print("\nLoading BASE model...")
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        load_in_4bit=True,
        device_map="auto",
        torch_dtype=torch.bfloat16
    )

    print("\nLoading FINETUNED model...")
    ft_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        load_in_4bit=True,
        device_map="auto",
        torch_dtype=torch.bfloat16
    )
    ft_model = PeftModel.from_pretrained(ft_model, LORA_PATH)

    base_results = run_model(base_model, tokenizer, samples, "BASE MODEL")
    ft_results = run_model(ft_model, tokenizer, samples, "FINE-TUNED MODEL")

    base_summary = summarize(base_results)
    ft_summary = summarize(ft_results)

    print("\n===== RESULTS =====")
    print("BASE:", base_summary)
    print("FINE-TUNED:", ft_summary)

    with open("eval_results.json", "w") as f:
        json.dump({
            "base": base_summary,
            "fine_tuned": ft_summary
        }, f, indent=2)

    print("\nSaved to eval_results.json")

if __name__ == "__main__":
    main()
