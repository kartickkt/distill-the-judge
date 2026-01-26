print("DTJ BUILD: FAST-ITERATION-PROOF (PRODUCTION SAFE)", flush=True)

import os
import json
import torch
import boto3
import sys
import shutil

from huggingface_hub import login
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# -----------------------------
# Logging helper
# -----------------------------
def log(msg):
    print(f"[TRAIN] {msg}", flush=True)

# -----------------------------
# AWS Secrets Helper
# -----------------------------
def get_hf_token():
    secret_name = os.environ.get("HF_SECRET_NAME")
    region_name = os.environ.get("AWS_REGION", "us-east-1")

    if not secret_name:
        log("No HF_SECRET_NAME provided, skipping HF auth")
        return None

    log(f"Fetching HF token from Secrets Manager: {secret_name}")
    client = boto3.client("secretsmanager", region_name=region_name)

    try:
        response = client.get_secret_value(SecretId=secret_name)
        secret_string = response["SecretString"]

        try:
            secret_dict = json.loads(secret_string)
            return secret_dict.get("HF_TOKEN") or secret_dict.get("token")
        except json.JSONDecodeError:
            return secret_string.strip()

    except Exception as e:
        log(f"Failed to fetch HF token: {e}")
        return None

# -----------------------------
# Tokenization (Label Masking)
# -----------------------------
def tokenize(example, tokenizer):
    prompt = example["prompt"]
    completion = example["completion"]
    full_text = prompt + completion

    tokens = tokenizer(
        full_text,
        truncation=True,
        max_length=768,
        padding="max_length",
    )

    labels = list(tokens["input_ids"])

    prompt_ids = tokenizer(
        prompt,
        truncation=True,
        max_length=768,
        add_special_tokens=False
    )["input_ids"]

    # Mask prompt tokens
    for i in range(min(len(prompt_ids), len(labels))):
        labels[i] = -100

    # Mask padding
    pad_id = tokenizer.pad_token_id
    for i in range(len(labels)):
        if tokens["input_ids"][i] == pad_id:
            labels[i] = -100

    tokens["labels"] = labels
    return tokens

# -----------------------------
# Safety: Verify model output dir
# -----------------------------
def verify_model_dir(path):
    log(f"Verifying model directory: {path}")

    if not os.path.exists(path):
        log("ERROR: Model directory does not exist")
        sys.exit(1)

    files = os.listdir(path)
    log(f"Model directory contents: {files}")

    if len(files) == 0:
        log("ERROR: Model directory is EMPTY — refusing to exit cleanly")
        sys.exit(1)

    required = ["adapter_model", "tokenizer"]
    found = " ".join(files)

    for key in required:
        if key not in found:
            log(f"ERROR: Required artifact missing: {key}")
            sys.exit(1)

    log("Model artifact verification PASSED")

# -----------------------------
# Main Training Logic
# -----------------------------
def main():
    log("=== Starting DTJ Distillation Training ===")

    # -----------------------------
    # SageMaker Paths
    # -----------------------------
    sm_model_dir = os.environ["SM_MODEL_DIR"]  # MUST be this for upload
    checkpoint_dir = "/opt/ml/checkpoints"

    os.makedirs(sm_model_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    log(f"Final model dir: {sm_model_dir}")
    log(f"Checkpoint dir: {checkpoint_dir}")

    # -----------------------------
    # HuggingFace Auth + Cache Control
    # -----------------------------
    hf_token = get_hf_token()
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
        os.environ["HUGGINGFACE_HUB_TOKEN"] = hf_token
        login(token=hf_token)

    # Prevent HF from filling root disk
    hf_cache = "/opt/ml/cache/hf"
    os.environ["HF_HOME"] = hf_cache
    os.environ["TRANSFORMERS_CACHE"] = hf_cache
    os.makedirs(hf_cache, exist_ok=True)

    # -----------------------------
    # Load Dataset (SageMaker Channels)
    # -----------------------------
    train_path = "/opt/ml/input/data/training/train.jsonl"
    val_path = "/opt/ml/input/data/validation/val.jsonl"

    log(f"Loading train dataset from: {train_path}")
    log(f"Loading val dataset from: {val_path}")

    dataset = load_dataset("json", data_files={
        "train": train_path,
        "validation": val_path
    })

    # -----------------------------
    # Model + Tokenizer
    # -----------------------------
    model_id = "meta-llama/Llama-3.2-3B-Instruct"

    log("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token

    # -----------------------------
    # Tokenization (MULTI-PROCESS)
    # -----------------------------
    log("Tokenizing dataset with masked loss (parallel)...")
    num_proc = min(8, os.cpu_count() or 1)

    dataset = dataset.map(
        lambda x: tokenize(x, tokenizer),
        remove_columns=["prompt", "completion"],
        num_proc=num_proc,
        desc="Tokenizing"
    )

    # -----------------------------
    # QLoRA Config
    # -----------------------------
    log("Configuring 4-bit QLoRA...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    # -----------------------------
    # Model Load
    # -----------------------------
    log("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=False
    )

    model = prepare_model_for_kbit_training(model)

    # -----------------------------
    # LoRA Config
    # -----------------------------
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # -----------------------------
    # Training Arguments
    # -----------------------------
    args = TrainingArguments(
        output_dir=checkpoint_dir,  # CRITICAL FIX
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=1,
        learning_rate=1e-4,
        bf16=True,

        logging_steps=10,
        evaluation_strategy="steps",
        eval_steps=200,

        save_strategy="epoch",
        save_total_limit=2,

        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=2,
    )

    # -----------------------------
    # Trainer
    # -----------------------------
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
    )

    log("Training starting...")
    trainer.train()

    # -----------------------------
    # Clean model dir (safety)
    # -----------------------------
    log("Cleaning model output directory...")
    for item in os.listdir(sm_model_dir):
        path = os.path.join(sm_model_dir, item)
        if os.path.isdir(path):
            shutil.rmtree(path)
        else:
            os.remove(path)

    # -----------------------------
    # Save Final Artifacts
    # -----------------------------
    log("Saving final model + tokenizer...")
    model.save_pretrained(sm_model_dir, safe_serialization=True)
    tokenizer.save_pretrained(sm_model_dir)

    # -----------------------------
    # Verify before exit
    # -----------------------------
    verify_model_dir(sm_model_dir)

    log("=== Training Complete: MODEL VERIFIED & READY FOR UPLOAD ===")

if __name__ == "__main__":
    main()
