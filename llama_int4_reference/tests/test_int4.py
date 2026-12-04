import torch
from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM
from int4_llama import QuantizedLinear, dequantize_weight, quantize_llama, quantize_weight


def test_pack_sign_order_padding_and_zero_row():
    w = torch.tensor([[-7., -1., 0., 1., 7.], [0., 0., 0., 0., 0.]])
    q = quantize_weight(w)
    assert q.packed.tolist() == [[249, 16, 7], [0, 0, 0]]
    assert torch.equal(dequantize_weight(q), w)
    assert q.scales.tolist() == [[1.], [1.]]


def test_round_trip_error_and_linear_bias():
    torch.manual_seed(1)
    layer = nn.Linear(11, 5)
    q = quantize_weight(layer.weight)
    restored = dequantize_weight(q)
    assert torch.all((restored - layer.weight).abs() <= q.scales / 2 + 1e-6)
    x = torch.randn(2, 3, 11)
    actual = QuantizedLinear.from_linear(layer)(x)
    torch.testing.assert_close(actual, torch.nn.functional.linear(x, restored, layer.bias))


def test_llama_conversion_and_forward():
    config = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, tie_word_embeddings=True)
    model = LlamaForCausalLM(config).eval()
    head = model.lm_head
    embed = model.model.embed_tokens.weight
    names = quantize_llama(model)
    assert len(names) == 14 and len(set(names)) == 14
    assert model.lm_head is head and model.lm_head.weight is embed
    assert all(isinstance(model.get_submodule(name), QuantizedLinear) for name in names)
    with torch.inference_mode():
        logits = model(input_ids=torch.tensor([[1, 2, 3]])).logits
    assert logits.shape == (1, 3, 64) and torch.isfinite(logits).all()
