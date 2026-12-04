import unittest
import torch
from torch import nn
from w4a16 import dequantize_ref, matmul, matmul_ref, quantize_ref
from w4a16.quantize import quantize
from llama_int4_reference.int4_llama import QuantizedLinear, quantize_llama


class QuantizationTests(unittest.TestCase):
    def test_reference_encoding(self):
        w = torch.tensor([[-7., -1., 0., 1., 7.], [0., 0., 0., 0., 0.]], dtype=torch.float16)
        q = quantize_ref(w)
        self.assertEqual(q.packed[0, :3].to(torch.uint8).tolist(), [249, 16, 7])
        self.assertTrue(torch.equal(dequantize_ref(q), w.float()))
        self.assertTrue(torch.equal(q.scales, torch.ones_like(q.scales)))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_triton_quantization_and_matmul(self):
        torch.manual_seed(7)
        for k in (1, 127, 128, 129, 257):
            w = torch.randn((9, k), device="cuda", dtype=torch.float16)
            w[0].zero_()
            a, b = quantize(w), quantize_ref(w)
            self.assertTrue(torch.equal(a.scales, b.scales), f"scales K={k}")
            self.assertTrue(torch.equal(a.packed, b.packed), f"packed K={k}")
            x = torch.randn((5, k), device="cuda", dtype=torch.bfloat16)
            torch.testing.assert_close(matmul(x, a), matmul_ref(x, a), rtol=0.02, atol=0.125)

        edge = torch.zeros((3, 129), dtype=torch.float16, device="cuda")
        edge[0, :8] = torch.tensor([-7, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 7], device="cuda")
        edge[1, 0] = torch.finfo(torch.float16).smallest_normal / 2
        edge[2, -1] = -7
        actual, expected = quantize(edge), quantize_ref(edge)
        self.assertTrue(torch.equal(actual.scales, expected.scales))
        self.assertTrue(torch.equal(actual.packed, expected.packed))

        # A larger sample catches rare ties affected by approximate division.
        torch.manual_seed(19)
        sample = torch.randn((512, 2048), device="cuda", dtype=torch.float16)
        actual, expected = quantize(sample), quantize_ref(sample)
        self.assertTrue(torch.equal(actual.scales, expected.scales))
        self.assertTrue(torch.equal(actual.packed, expected.packed))

    def test_llama_forward_and_tied_head(self):
        from transformers import LlamaConfig, LlamaForCausalLM
        config = LlamaConfig(vocab_size=64, hidden_size=128, intermediate_size=256,
                             num_hidden_layers=2, num_attention_heads=4,
                             num_key_value_heads=2, tie_word_embeddings=True)
        model = LlamaForCausalLM(config).to(dtype=torch.bfloat16).eval()
        embedding = model.model.embed_tokens.weight
        self.assertIs(model.lm_head.weight, embedding)
        names = quantize_llama(model, backend="reference")
        self.assertEqual(len(names), 15)
        self.assertIn("lm_head", names)
        self.assertIs(model.model.embed_tokens.weight, embedding)
        self.assertTrue(all(isinstance(model.get_submodule(name), QuantizedLinear) for name in names))
        with torch.inference_mode():
            output = model(input_ids=torch.tensor([[1, 2, 3]]), use_cache=False, return_dict=True).logits
        self.assertEqual(tuple(output.shape), (1, 3, 64))
        self.assertTrue(torch.isfinite(output).all())


if __name__ == "__main__":
    unittest.main()
