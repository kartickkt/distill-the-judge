import os
import json
import torch
import boto3
import sys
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
SCHEMA_KEYS = ["primary", "secondary", "confidence", "schema_version"]

LORA_R = 64
LORA_ALPHA = 128
LORA_DROPOUT = 0.05
MAX_LENGTH = 384
NUM_EPOCHS = 4
LR = 2e-4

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
# Token weighting helpers
# -----------------------------
def build_schema_token_set(tokenizer):
    tokens = set()
    for k in SCHEMA_KEYS:
        for t in tokenizer.encode(f"\"{k}\"", add_special_tokens=False):
            tokens.add(t)
    for t in tokenizer.encode("{ } [ ] : ,", add_special_tokens=False):
        tokens.add(t)
    return tokens


def tokenize(example, tokenizer, schema_tokens):
    full_text = example["prompt"] + example["completion"]

    tokens = tokenizer(
        full_text,
        truncation=True,
        max_length=MAX_LENGTH,
        padding=False
    )

    labels = tokens["input_ids"].copy()
    weights = [1.0] * len(labels)

    prompt_ids = tokenizer(
        example["prompt"],
        truncation=True,
        max_length=MAX_LENGTH,
        add_special_tokens=False
    )["input_ids"]

    # Mask prompt from loss
    for i in range(min(len(prompt_ids), len(labels))):
        labels[i] = -100
        weights[i] = 0.0

    # Upweight schema tokens
    for i, tok in enumerate(labels):
        if tok in schema_tokens:
            weights[i] = 2.5

    tokens["labels"] = labels
    tokens["weights"] = weights
    return tokens

# -----------------------------
# Custom Trainer
# -----------------------------
class WeightedLossTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False):
        labels = inputs.pop("labels")
        weights = inputs.pop("weights")

        outputs = model(**inputs)
        logits = outputs.logits

        loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
        loss = loss_fct(
            logits.view(-1, logits.size(-1)),
            labels.view(-1)
        )

        weights = torch.tensor(weights, device=loss.device).view(-1)
        loss = loss * weights
        loss = loss.sum() / (weights.sum() + 1e-6)

        return (loss, outputs) if return_outputs else loss

# -----------------------------
# Training Report Writer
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
            "target_modules": [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj"
            ]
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
    log("=== DTJ V2 Training ===")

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

    schema_tokens = build_schema_token_set(tokenizer)

    log("Tokenizing dataset...")
    num_proc = min(8, os.cpu_count() or 1)
    dataset = dataset.map(
        lambda x: tokenize(x, tokenizer, schema_tokens),
        remove_columns=["prompt", "completion"],
        num_proc=num_proc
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
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ],
        task_type="CAUSAL_LM"
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Training args
    args = TrainingArguments(
        output_dir=checkpoint_dir,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        num_train_epochs=NUM_EPOCHS,
        learning_rate=LR,
        bf16=True,

        evaluation_strategy="steps",
        eval_steps=1000,
        save_strategy="epoch",
        save_total_limit=2,

        logging_steps=25,
        report_to="none",
        remove_unused_columns=False
    )

    trainer = WeightedLossTrainer(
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
