"""Run: uv run python example.py [Hugging Face model ID]"""
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from int4_llama import quantize_llama

model_id = sys.argv[1] if len(sys.argv) > 1 else "unsloth/Llama-3.2-1B-Instruct"
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()
replaced = quantize_llama(model)
print(f"Replaced {len(replaced)} layers:")
print("\n".join(replaced))
inputs = tokenizer("The capital of France is", return_tensors="pt").to(device)
with torch.inference_mode():
    output = model(**inputs)
    next_id = output.logits[:, -1].argmax(dim=-1)
print("Logits:", tuple(output.logits.shape))
print("Next token:", tokenizer.decode(next_id[0]))
