"""Generate predictions on the test set with BASE or BASE+ADAPTER (run on Colab GPU).
    python eval/predict_hf.py --out eval/pred_base.jsonl
    python eval/predict_hf.py --adapter outputs/adapter --out eval/pred_ft.jsonl
"""
import argparse
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ap = argparse.ArgumentParser()
ap.add_argument("--adapter", default=None)
ap.add_argument("--test", default="data/processed/sciq_test.jsonl")
ap.add_argument("--out", required=True)
a = ap.parse_args()

BASE = "Qwen/Qwen2.5-1.5B-Instruct"
tok = AutoTokenizer.from_pretrained(BASE)
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
model = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map="auto")
if a.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, a.adapter)

with open(a.out, "w") as fo:
    for line in open(a.test):
        r = json.loads(line)
        msgs = [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["prompt"]}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
        out = model.generate(ids, max_new_tokens=400, do_sample=False)
        text = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
        fo.write(json.dumps({"prompt": r["prompt"], "raw": text, "reference": r["completion"]}) + "\n")
print("saved", a.out)
