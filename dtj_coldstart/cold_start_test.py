import time
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

BASE_MODEL = "meta-llama/Llama-3.2-3B-Instruct"
ADAPTER_PATH = "./"

# ==========================
# PROMPT — MUST MATCH TRAINING
# ==========================

SYSTEM_PROMPT = """You are Distill-the-Judge, an AI system that verifies logical reasoning in academic and policy arguments.
Your task is to detect logical fallacies and return a structured JSON verdict.

Rules:
- Output MUST be valid JSON
- Use the specified schema
- Be concise and academic
"""

SCHEMA = """{
  "fallacy": true|false,
  "primary": "Ad Hominem|Strawman|Slippery Slope|False Dilemma|Red Herring|Appeal to Emotion|Circular Reasoning|Hasty Generalization|",
  "secondary": [],
  "confidence": 0.0,
  "explanation": "string"
}"""

def build_prompt(statement: str) -> str:
    return (
        "<|begin_of_text|>\n"
        "<|start_header_id|>system<|end_header_id|>\n"
        f"{SYSTEM_PROMPT}\n"
        "<|eot_id|>\n"
        "<|start_header_id|>user<|end_header_id|>\n"
        f"Analyze the following statement:\n\n{statement}\n\n"
        f"Return your verdict as JSON using this schema:\n{SCHEMA}\n"
        "<|eot_id|>\n"
        "<|start_header_id|>assistant<|end_header_id|>\n"
    )

print("\n[BOOT] Starting cold start sequence...")
t0 = time.time()

print("[BOOT] Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

print("[BOOT] Loading base model in 4-bit...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.bfloat16
)

print("[BOOT] Attaching LoRA adapter...")
model = PeftModel.from_pretrained(model, ADAPTER_PATH)

boot_time = time.time() - t0
print(f"[BOOT] Model ready in {boot_time:.2f}s")

# ==========================
# INFERENCE
# ==========================

statement = "If we allow AI in schools, soon robots will replace teachers entirely and society will collapse."

prompt = build_prompt(statement)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

eot_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")

print("\n[INFER] Generating response...")
t1 = time.time()

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=False,
        eos_token_id=eot_id
    )

latency = time.time() - t1
print(f"[INFER] First response in {latency:.2f}s\n")

raw_text = tokenizer.decode(outputs[0], skip_special_tokens=False)
raw_text = raw_text.split("<|eot_id|>")[0].strip()

print("========== OUTPUT ==========")
print(raw_text)
print("============================")

# ==========================
# VALIDATE JSON
# ==========================

try:
    parsed = json.loads(raw_text)
    print("\n[VALIDATION] JSON parsed successfully")
    print(json.dumps(parsed, indent=2))
except Exception as e:
    print("\n[VALIDATION] JSON PARSE FAILED:", e)
