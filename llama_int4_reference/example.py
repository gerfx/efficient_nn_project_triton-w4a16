"""One forward pass. Run from repository root with python -m llama_int4_reference.example."""
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig, LlamaForCausalLM
from llama_int4_reference.int4_llama import quantize_llama


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="unsloth/Llama-3.2-1B-Instruct")
    parser.add_argument("--tiny", action="store_true", help="random tiny Llama, no model download")
    parser.add_argument("--reference", action="store_true", help="slow PyTorch reference backend")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda" and not args.reference:
        parser.error("Triton backend requires CUDA; use --reference for a correctness example")
    if args.tiny:
        config = LlamaConfig(vocab_size=128, hidden_size=128, intermediate_size=256,
                             num_hidden_layers=2, num_attention_heads=4,
                             num_key_value_heads=2, tie_word_embeddings=True)
        model = LlamaForCausalLM(config).to(device=device, dtype=torch.bfloat16).eval()
        inputs = {"input_ids": torch.tensor([[1, 2, 3, 4]], device=device)}
        tokenizer = None
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(device).eval()
        inputs = tokenizer("The capital of France is", return_tensors="pt").to(device)
    names = quantize_llama(model, backend="reference" if args.reference else "triton")
    print(f"Replaced {len(names)} layers:\n" + "\n".join(names))
    with torch.inference_mode():
        logits = model(**inputs, use_cache=False, return_dict=True).logits
    print("logits:", tuple(logits.shape), "finite:", bool(torch.isfinite(logits).all()))
    if tokenizer:
        print("next token:", tokenizer.decode(logits[:, -1].argmax(dim=-1)[0]))


if __name__ == "__main__":
    main()
