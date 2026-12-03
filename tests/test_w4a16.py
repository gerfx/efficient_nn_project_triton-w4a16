import unittest
from dataclasses import replace

import torch

from w4a16 import Int4Weights, dequantize_ref, matmul, matmul_ref, quantize_ref


def _supported_cuda_device() -> torch.device | None:
    if torch.version.cuda is None or not torch.cuda.is_available():
        return None
    for index in range(torch.cuda.device_count()):
        if torch.cuda.get_device_capability(index) >= (8, 0):
            return torch.device("cuda", index)
    return None


CUDA_DEVICE = _supported_cuda_device()


def _exact_matmul_case(device: torch.device) -> tuple[torch.Tensor, Int4Weights]:
    packed = torch.zeros((3, 128), dtype=torch.int8)
    # Each row has distinct signed nibbles on either side of the group boundary.
    packed[0, [0, 63, 64]] = torch.tensor([0x2F, -77, 0x07], dtype=torch.int8)
    packed[1, [0, 63, 64]] = torch.tensor([-44, -31, 0x0F], dtype=torch.int8)
    scales = torch.tensor([[1.0, 0.5], [2.0, 0.25], [1.0, 1.0]], dtype=torch.float16)
    x = torch.zeros((1, 129), dtype=torch.bfloat16)
    x[0, [0, 1, 127, 128]] = torch.tensor([2, -3, 1, 4], dtype=torch.bfloat16)
    return x.to(device), Int4Weights(
        packed=packed.to(device),
        scales=scales.to(device),
        in_features=129,
        group_size=128,
    )


class ReferenceTests(unittest.TestCase):
    def test_exact_packing_and_round_trip_of_all_codes(self):
        codes = torch.arange(-7, 8, dtype=torch.float16).reshape(1, 15)
        weights = quantize_ref(codes)

        self.assertEqual(weights.in_features, 15)
        self.assertEqual(weights.group_size, 128)
        expected_packed = torch.zeros((1, 64), dtype=torch.int8)
        expected_packed[0, :8] = torch.tensor(
            [-87, -53, -19, 15, 33, 67, 101, 7], dtype=torch.int8
        )
        torch.testing.assert_close(weights.packed, expected_packed, rtol=0, atol=0)
        torch.testing.assert_close(
            weights.scales, torch.ones((1, 1), dtype=torch.float16), rtol=0, atol=0
        )
        torch.testing.assert_close(dequantize_ref(weights), codes.float(), rtol=0, atol=0)

    def test_zero_tiny_and_distinct_groups_with_half_even_rounding(self):
        tiny = torch.finfo(torch.float16).tiny
        w = torch.zeros((2, 129), dtype=torch.float16)
        w[0, :6] = torch.tensor([7, -7, 2.5, 3.5, -2.5, -3.5], dtype=torch.float16)
        w[0, 128] = 0.75 * tiny
        w[1, 128] = -14

        weights = quantize_ref(w)

        expected_scales = torch.tensor([[1, tiny], [1, 2]], dtype=torch.float16)
        torch.testing.assert_close(weights.scales, expected_scales, rtol=0, atol=0)
        self.assertEqual(weights.packed[0, 64].item(), 1)
        self.assertEqual(weights.packed[1, 64].item(), 9)
        self.assertTrue(torch.all(weights.packed[:, 65:] == 0).item())
        expected = w.float()
        expected[0, 2:6] = torch.tensor([2, 4, -2, -4], dtype=torch.float32)
        expected[0, 128] = tiny
        torch.testing.assert_close(dequantize_ref(weights), expected, rtol=0, atol=0)

    def test_codes_use_the_stored_fp16_scale(self):
        # The second value is exactly half the saved scale, but above half
        # the FP32 scale before it is rounded for storage.
        w = torch.tensor([[1.857421875, 0.1326904296875]], dtype=torch.float16)
        weights = quantize_ref(w)

        self.assertEqual(weights.scales.item(), 0.265380859375)
        self.assertEqual(weights.packed[0, 0].item(), 7)

    def test_reference_supports_other_even_group_sizes(self):
        w = torch.tensor([[7, -1, 3, -7, 14]], dtype=torch.float16)
        weights = quantize_ref(w, group_size=4)

        self.assertEqual(weights.group_size, 4)
        self.assertEqual(weights.packed.shape, (1, 4))
        torch.testing.assert_close(dequantize_ref(weights), w.float(), rtol=0, atol=0)

    def test_reference_rejects_invalid_weights(self):
        invalid_weights = {
            "dtype": torch.zeros((1, 5), dtype=torch.float32),
            "rank": torch.zeros(5, dtype=torch.float16),
            "empty": torch.zeros((1, 0), dtype=torch.float16),
            "nan": torch.tensor([[float("nan")]], dtype=torch.float16),
            "inf": torch.tensor([[float("inf")]], dtype=torch.float16),
        }
        for case, w in invalid_weights.items():
            with self.subTest(case=case), self.assertRaises(ValueError):
                quantize_ref(w)

        w = torch.ones((1, 5), dtype=torch.float16)
        for group_size in (0, -2, 3):
            with self.subTest(group_size=group_size), self.assertRaises(ValueError):
                quantize_ref(w, group_size=group_size)

    def test_exact_reference_matmul_and_cpu_dispatch(self):
        x, weights = _exact_matmul_case(torch.device("cpu"))

        expected = torch.tensor([[1, 29, 0]], dtype=torch.bfloat16)
        torch.testing.assert_close(matmul_ref(x, weights), expected, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            matmul(x, weights)


@unittest.skipUnless(CUDA_DEVICE is not None, "requires NVIDIA CUDA compute capability 8.0+")
class CudaMatmulTests(unittest.TestCase):
    def test_exact_signed_int4_and_group_boundary(self):
        x, weights = _exact_matmul_case(CUDA_DEVICE)

        result = matmul(x, weights)

        expected = torch.tensor([[1, 29, 0]], dtype=torch.bfloat16, device=CUDA_DEVICE)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def test_randomized_matches_reference(self):
        generator = torch.Generator(device=CUDA_DEVICE).manual_seed(7)
        previous_reduction = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        try:
            for m, n, k in ((17, 67, 259), (33, 19, 128), (7, 11, 1)):
                with self.subTest(m=m, n=n, k=k):
                    x = torch.randn(
                        (m, k), generator=generator, dtype=torch.bfloat16, device=CUDA_DEVICE
                    )
                    w = torch.randn(
                        (n, k), generator=generator, dtype=torch.float16, device=CUDA_DEVICE
                    )
                    weights = quantize_ref(w)
                    torch.testing.assert_close(
                        matmul(x, weights), matmul_ref(x, weights), rtol=1e-2, atol=1e-2
                    )
        finally:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous_reduction

    def test_noncontiguous_inputs(self):
        x, weights = _exact_matmul_case(CUDA_DEVICE)
        x = x.repeat_interleave(2, dim=1)[:, ::2]
        weights = replace(
            weights,
            packed=weights.packed.repeat_interleave(2, dim=1)[:, ::2],
            scales=weights.scales.repeat_interleave(2, dim=1)[:, ::2],
        )

        self.assertFalse(x.is_contiguous())
        self.assertFalse(weights.packed.is_contiguous())
        self.assertFalse(weights.scales.is_contiguous())
        torch.testing.assert_close(
            matmul(x, weights), matmul_ref(x, weights), rtol=0, atol=0
        )

    def test_rejects_invalid_operands(self):
        x, weights = _exact_matmul_case(CUDA_DEVICE)
        invalid_x = {
            "dtype": x.float(),
            "rank": x[0],
            "wrong K": x[:, :-1],
            "empty": x[:0],
        }
        for case, invalid in invalid_x.items():
            with self.subTest(case=case), self.assertRaises(ValueError):
                matmul(invalid, weights)

        invalid_weights = {
            "packed dtype": replace(weights, packed=weights.packed.to(torch.uint8)),
            "packed rank": replace(weights, packed=weights.packed[0]),
            "packed width": replace(weights, packed=weights.packed[:, :-1]),
            "empty rows": replace(weights, packed=weights.packed[:0], scales=weights.scales[:0]),
            "scales dtype": replace(weights, scales=weights.scales.float()),
            "scales shape": replace(weights, scales=weights.scales[:, :1]),
            "scales device": replace(weights, scales=weights.scales.cpu()),
            "packed device": replace(weights, packed=weights.packed.cpu()),
            "group size": replace(weights, group_size=64),
            "invalid K metadata": replace(weights, in_features=0),
        }
        for case, invalid in invalid_weights.items():
            with self.subTest(case=case), self.assertRaises(ValueError):
                matmul(x, invalid)


if __name__ == "__main__":
    unittest.main()
