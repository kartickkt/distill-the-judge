# ==============================
# File: training/train.py
# DTJ V3 — Contrastive + Latent Probe Trainer (Production-Safe)
# ==============================

import os
import json
import torch
import boto3
from datetime import datetime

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
# Config
# -----------------------------
MAX_LENGTH = 384
NUM_EPOCHS = 3
LR = 1e-4

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05

LOSS_WEIGHTS = {
    "json": 1.5,
    "label": 3.0,
    "contrast": 2.0,
    "hash": 1.0
}

PRIMARY_LABELS = [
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

# -----------------------------
# Logging
# -----------------------------

def log(msg):
    print(f"[TRAIN] {msg}", flush=True)

# -----------------------------
# Secrets
# -----------------------------

def get_hf_token():
    secret_name = os.environ.get("HF_SECRET_NAME")
    region_name = os.environ.get("AWS_REGION", "us-east-1")

    if not secret_name:
        return None

    client = boto3.client("secretsmanager", region_name=region_name)
    try:
        response = client.get_secret_value(SecretId=secret_name)
        secret_string = response["SecretString"]
        try:
            return json.loads(secret_string).get("HF_TOKEN")
        except json.JSONDecodeError:
            return secret_string.strip()
    except Exception as e:
        log(f"Failed to fetch HF token: {e}")
        return None

# -----------------------------
# Tokenization Helpers
# -----------------------------

def build_label_token_set(tokenizer):
    token_set = set()
    for l in PRIMARY_LABELS:
        for t in tokenizer.encode(l, add_special_tokens=False):
            token_set.add(t)
    return token_set


def build_hash_token_set(tokenizer):
    buckets = " ".join([f"A{i}" for i in range(32)])
    return set(tokenizer.encode(buckets, add_special_tokens=False))


# -----------------------------
# Tokenization
# -----------------------------

def tokenize(example, tokenizer, label_tokens, hash_tokens):
    # MAIN PATH
    full_main = example["prompt_main"] + example["completion_main"]
    tok_main = tokenizer(
        full_main,
        truncation=True,
        max_length=MAX_LENGTH,
        padding=False
    )

    labels_main = tok_main["input_ids"].copy()
    weights_main = [1.0] * len(labels_main)

    prompt_ids = tokenizer(
        example["prompt_main"],
        truncation=True,
        max_length=MAX_LENGTH,
        add_special_tokens=False
    )["input_ids"]

    # Mask prompt
    for i in range(min(len(prompt_ids), len(labels_main))):
        labels_main[i] = -100
        weights_main[i] = 0.0

    # Upweight label + hash tokens
    for i, tok in enumerate(labels_main):
        if tok in label_tokens:
            weights_main[i] = LOSS_WEIGHTS["label"]
        if tok in hash_tokens:
            weights_main[i] = LOSS_WEIGHTS["hash"]

    # CONTRAST PATH
    full_contrast = example["prompt_contrast"] + example["completion_contrast"]
    tok_contrast = tokenizer(
        full_contrast,
        truncation=True,
        max_length=MAX_LENGTH,
        padding=False
    )

    labels_contrast = tok_contrast["input_ids"].copy()
    weights_contrast = [LOSS_WEIGHTS["contrast"]] * len(labels_contrast)

    prompt_ids_c = tokenizer(
        example["prompt_contrast"],
        truncation=True,
        max_length=MAX_LENGTH,
        add_special_tokens=False
    )["input_ids"]

    for i in range(min(len(prompt_ids_c), len(labels_contrast))):
        labels_contrast[i] = -100
        weights_contrast[i] = 0.0

    return {
        "input_ids_main": torch.tensor(tok_main["input_ids"], dtype=torch.long),
        "attention_mask_main": torch.tensor(tok_main["attention_mask"], dtype=torch.long),
        "labels_main": torch.tensor(labels_main, dtype=torch.long),
        "weights_main": torch.tensor(weights_main, dtype=torch.float),

        "input_ids_contrast": torch.tensor(tok_contrast["input_ids"], dtype=torch.long),
        "attention_mask_contrast": torch.tensor(tok_contrast["attention_mask"], dtype=torch.long),
        "labels_contrast": torch.tensor(labels_contrast, dtype=torch.long),
        "weights_contrast": torch.tensor(weights_contrast, dtype=torch.float),
    }

# -----------------------------
# Trainer
# -----------------------------

class DualPassTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False):
        # Stack main + contrast into a single batch
        input_ids = torch.cat(
            [inputs["input_ids_main"], inputs["input_ids_contrast"]],
            dim=0
        )
        attention_mask = torch.cat(
            [inputs["attention_mask_main"], inputs["attention_mask_contrast"]],
            dim=0
        )
        labels = torch.cat(
            [inputs["labels_main"], inputs["labels_contrast"]],
            dim=0
        )
        weights = torch.cat(
            [inputs["weights_main"], inputs["weights_contrast"]],
            dim=0
        )

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        logits = outputs.logits

        loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
        loss = loss_fct(
            logits.view(-1, logits.size(-1)),
            labels.view(-1)
        )

        weights = weights.view(-1)
        loss = loss * weights
        loss = loss.sum() / (weights.sum() + 1e-6)

        return (loss, outputs) if return_outputs else loss

# -----------------------------
# Training Report
# -----------------------------

def write_training_report(output_dir, metrics):
    report = {
        "timestamp_utc": datetime.utcnow().isoformat(),
        "dataset_version": os.environ.get("DTJ_DATASET_VERSION", "unknown"),
        "model": "meta-llama/Llama-3.2-3B-Instruct",
        "training": {
            "epochs": NUM_EPOCHS,
            "learning_rate": LR,
            "max_length": MAX_LENGTH
        },
        "lora": {
            "r": LORA_R,
            "alpha": LORA_ALPHA,
            "dropout": LORA_DROPOUT,
            "target_modules": ["q_proj", "v_proj", "o_proj"]
        },
        "final_eval_metrics": metrics
    }

    path = os.path.join(output_dir, "training_report.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    log(f"Training report written to {path}")

# -----------------------------
# Main
# -----------------------------

def main():
    log("=== DTJ V3 Training ===")

    sm_model_dir = os.environ["SM_MODEL_DIR"]
    checkpoint_dir = "/opt/ml/checkpoints"

    os.makedirs(sm_model_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    # HF Auth
    hf_token = get_hf_token()
    if hf_token:
        login(token=hf_token)

    # Paths
    train_path = "/opt/ml/input/data/training/train.jsonl"
    val_path = "/opt/ml/input/data/validation/val.jsonl"

    log("Loading dataset...")
    dataset = load_dataset("json", data_files={
        "train": train_path,
        "validation": val_path
    })

    # Tokenizer
    model_id = "meta-llama/Llama-3.2-3B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token

    label_tokens = build_label_token_set(tokenizer)
    hash_tokens = build_hash_token_set(tokenizer)

    log("Tokenizing dataset...")
    dataset = dataset.map(
        lambda x: tokenize(x, tokenizer, label_tokens, hash_tokens),
        remove_columns=[
            "prompt_main",
            "completion_main",
            "prompt_contrast",
            "completion_contrast"
        ],
        num_proc=min(8, os.cpu_count() or 1)
    )

    # QLoRA config
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    log("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto"
    )

    model = prepare_model_for_kbit_training(model)

    # LoRA
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=["q_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM"
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Training args
    args = TrainingArguments(
        output_dir=checkpoint_dir,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=NUM_EPOCHS,
        learning_rate=LR,
        bf16=True,

        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        gradient_checkpointing=True,

        evaluation_strategy="steps",
        eval_steps=1000,
        save_strategy="epoch",
        save_total_limit=2,

        logging_steps=25,
        report_to="none",
        remove_unused_columns=False
    )

    trainer = DualPassTrainer(
        model=model,
        args=args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"]
    )

    log("Training start...")
    trainer.train()

    log("Running final evaluation...")
    final_metrics = trainer.evaluate()

    log("Saving model artifacts...")
    model.save_pretrained(sm_model_dir, safe_serialization=True)
    tokenizer.save_pretrained(sm_model_dir)

    write_training_report(sm_model_dir, final_metrics)

    log("=== Training Complete ===")


if __name__ == "__main__":
    main()
