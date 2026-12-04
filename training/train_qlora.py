"""QLoRA fine-tuning. Run on Colab/Kaggle GPU (T4).
    pip install -r requirements-train.txt
    python training/train_qlora.py
NOTE: library versions change often. If an argument name errors, send me the error.
"""
import json
import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

BASE = "Qwen/Qwen2.5-1.5B-Instruct"
TRAIN_FILES = ["data/processed/sciq_train.jsonl", "data/processed/race_train.jsonl",
               "data/processed/synthetic_train.jsonl"]

tok = AutoTokenizer.from_pretrained(BASE)
rows = [json.loads(l) for f in TRAIN_FILES for l in open(f)]


def to_text(r):
    msgs = [{"role": "system", "content": r["system"]},
            {"role": "user", "content": r["prompt"]},
            {"role": "assistant", "content": r["completion"]}]
    return {"text": tok.apply_chat_template(msgs, tokenize=False)}


ds = Dataset.from_list(rows).map(to_text)

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.float16)
model = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map="auto")

lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                  "gate_proj", "up_proj", "down_proj"])

cfg = SFTConfig(output_dir="outputs/adapter", num_train_epochs=2, per_device_train_batch_size=2,
                gradient_accumulation_steps=8, learning_rate=2e-4, logging_steps=10,
                fp16=True, max_seq_length=1024, dataset_text_field="text", save_strategy="epoch",
                report_to="none")

trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, peft_config=lora, processing_class=tok)
trainer.train()
trainer.model.save_pretrained("outputs/adapter")
tok.save_pretrained("outputs/adapter")
print("Adapter saved to outputs/adapter")
