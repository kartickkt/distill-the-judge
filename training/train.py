import os
import json
import torch
import boto3
import sys
import shutil
import math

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

SCHEMA_KEYS = ["primary", "secondary", "confidence", "schema_version"]

def log(msg):
    print(f"[TRAIN] {msg}", flush=True)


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


def build_schema_token_set(tokenizer):
    tokens = set()
    for k in SCHEMA_KEYS:
        for t in tokenizer.encode(f"\"{k}\"", add_special_tokens=False):
            tokens.add(t)
    for t in tokenizer.encode("{ } [ ] : ,", add_special_tokens=False):
        tokens.add(t)
    return tokens


def tokenize(example, tokenizer, schema_tokens, max_length=384):
    full_text = example["prompt"] + example["completion"]

    tokens = tokenizer(
        full_text,
        truncation=True,
        max_length=max_length,
        padding=False
    )

    labels = tokens["input_ids"].copy()
    weights = [1.0] * len(labels)

    prompt_ids = tokenizer(
        example["prompt"],
        truncation=True,
        max_length=max_length,
        add_special_tokens=False
    )["input_ids"]

    for i in range(min(len(prompt_ids), len(labels))):
        labels[i] = -100
        weights[i] = 0.0

    for i, tok in enumerate(labels):
        if tok in schema_tokens:
            weights[i] = 2.5

    tokens["labels"] = labels
    tokens["weights"] = weights
    return tokens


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


def main():
    log("=== DTJ V2 Training ===")

    sm_model_dir = os.environ["SM_MODEL_DIR"]
    checkpoint_dir = "/opt/ml/checkpoints"

    os.makedirs(sm_model_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    hf_token = get_hf_token()
    if hf_token:
        login(token=hf_token)

    train_path = "/opt/ml/input/data/training/train.jsonl"
    val_path = "/opt/ml/input/data/validation/val.jsonl"

    dataset = load_dataset("json", data_files={
        "train": train_path,
        "validation": val_path
    })

    model_id = "meta-llama/Llama-3.2-3B-Instruct"

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token

    schema_tokens = build_schema_token_set(tokenizer)

    num_proc = min(8, os.cpu_count() or 1)
    dataset = dataset.map(
        lambda x: tokenize(x, tokenizer, schema_tokens),
        remove_columns=["prompt", "completion"],
        num_proc=num_proc
    )

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto"
    )

    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=64,
        lora_alpha=128,
        lora_dropout=0.05,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ],
        task_type="CAUSAL_LM"
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir=checkpoint_dir,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        num_train_epochs=4,
        learning_rate=2e-4,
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

    log("Saving final model...")
    model.save_pretrained(sm_model_dir, safe_serialization=True)
    tokenizer.save_pretrained(sm_model_dir)

    log("=== Training Complete ===")


if __name__ == "__main__":
    main()
