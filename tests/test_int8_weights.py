"""INT8 weight numeric reference; no accelerator or model trainer required."""

import unittest
from io import BytesIO

import torch
from torch import nn

from klab.training.int8_weights import FixedInt8Grid, adamw_update_int8


class Int8WeightTests(unittest.TestCase):
    def test_fixed_symmetric_grid_nearest_rounding_and_clipping(self):
        grid = FixedInt8Grid(torch.tensor([[[0.5], [2.0]]]), 4)
        values = torch.tensor([[0.0, 0.25, -0.75, 1000.0, -1000.0, 2.0, -2.0, 3.0]])
        expected = torch.tensor([[0, 0, -2, 127, -127, 1, -1, 2]], dtype=torch.int8)
        assert torch.equal(grid.quantize(values), expected)
        assert torch.equal(
            grid.dequantize(expected),
            torch.tensor([[0.0, 0.0, -1.0, 63.5, -254.0, 2.0, -2.0, 4.0]]),
        )

    def test_uniform_stochastic_rounding_of_signed_substep_updates(self):
        scale = torch.ones((2, 1, 1), dtype=torch.float32)
        grid = FixedInt8Grid(scale, 20_000)
        values = torch.stack((torch.full((20_000,), -0.1), torch.full((20_000,), 0.1)))
        codes = grid.quantize(values, generator=torch.Generator().manual_seed(751))
        assert set(codes.unique().tolist()) == {-1, 0, 1}
        for row, expected in zip(codes, [-0.1, 0.1], strict=True):
            assert abs(float(row.float().mean()) - expected) < 0.01

    def test_grid_calibration_and_group_contract(self):
        weights = torch.tensor([[1.0, -2.0, 0.0, 0.0], [8.0, 0.0, 6.0, -6.0]])
        grid = FixedInt8Grid.from_initial_weights(weights, group_size=2, headroom=2.0)
        assert torch.allclose(
            grid.scales.flatten(), torch.tensor([4, 16, 16, 12]) / 127
        )
        with self.assertRaisesRegex(ValueError, "positive integer"):
            FixedInt8Grid.from_initial_weights(weights, group_size=0, headroom=1.0)
        with self.assertRaisesRegex(ValueError, "all-zero"):
            FixedInt8Grid.from_initial_weights(weights * 0, group_size=2, headroom=1.0)

    def test_direct_and_master_share_initial_bf16_forward_and_direct_resume(self):
        for policy in ("fixed", "absmax"):
            for width in (8, 9):
                with self.subTest(policy=policy, width=width):
                    self.check_resume(policy, width)

    def check_resume(self, policy, width):
        weights = torch.linspace(-1.0, 1.0, 8 * width).reshape(8, width)
        grid = FixedInt8Grid.from_initial_weights(weights, group_size=4, headroom=2.0)
        direct = grid.quantize(weights)
        master = grid.dequantize(direct)
        assert torch.equal(grid.quantize(master), direct)
        first, second = (torch.zeros_like(weights) for _ in range(2))
        x = torch.ones((1, width), dtype=torch.bfloat16)

        def run(q, scales, m, v, start, end):
            step_grid = FixedInt8Grid(scales, grid.group_size, grid.width)
            for update in range(start, end):
                leaf = step_grid.dequantize(q).requires_grad_(True)
                with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                    out = nn.functional.linear(x.float(), leaf)
                (grad,) = torch.autograd.grad((out.float() - 0.5).square().mean(), leaf)
                counts = adamw_update_int8(
                    q,
                    step_grid,
                    grad,
                    m,
                    v,
                    lr=0.0002,
                    weight_decay=0.1,
                    betas=(0.9, 0.95),
                    eps=1e-8,
                    update=update,
                    seed=123,
                    stream=4,
                    diagnostics=True,
                    scale_policy=policy,
                )
                assert counts is not None
                assert counts.weight_count == q.numel()
                assert counts.subgrid_updates > 0
                assert counts.clipped_targets == 0
            return q, scales, m, v

        assert torch.equal(
            nn.functional.linear(x, grid.dequantize(direct, dtype=torch.bfloat16)),
            nn.functional.linear(
                x, grid.dequantize(grid.quantize(master), dtype=torch.bfloat16)
            ),
        )
        uninterrupted = run(
            direct.clone(), grid.scales.clone(), first.clone(), second.clone(), 1, 21
        )
        mid = run(direct, grid.scales.clone(), first, second, 1, 11)
        stream = BytesIO()
        torch.save(
            {
                "codes": mid[0],
                "scales": mid[1],
                "first": mid[2],
                "second": mid[3],
                "update": 10,
            },
            stream,
        )
        stream.seek(0)
        restored = torch.load(stream, weights_only=True)
        assert restored["codes"].dtype == torch.int8
        assert set(restored) == {"codes", "scales", "first", "second", "update"}
        resumed = run(
            restored["codes"],
            restored["scales"],
            restored["first"],
            restored["second"],
            11,
            21,
        )
        assert all(
            torch.equal(a, b) for a, b in zip(uninterrupted, resumed, strict=True)
        )

    def test_tinystories_tail_contains_exactly_32_weights(self):
        for rows in (1, 2):
            with self.subTest(rows=rows):
                width = 1376
                weights = torch.linspace(-1.0, 1.0, width).repeat(rows, 1)
                grid = FixedInt8Grid.from_initial_weights(
                    weights, group_size=64, headroom=1.0
                )
                assert grid.width == width
                assert grid.scales.shape == (rows, 22, 1)
                expected_scale = weights[:, -32:].abs().amax(dim=-1) / 127
                assert torch.allclose(grid.scales[:, -1, 0], expected_scale)

                codes = grid.quantize(weights)
                before = grid.dequantize(codes)
                assert before.shape == codes.shape == (rows, width)
                assert codes.is_contiguous() and before.is_contiguous()
                assert codes.untyped_storage().nbytes() == rows * width
                assert before.untyped_storage().nbytes() == rows * width * 4
                with self.assertRaisesRegex(ValueError, "shape or device"):
                    grid.quantize(torch.ones(rows, width + 32))

                moments = [torch.zeros_like(before), torch.zeros_like(before)]
                counts = adamw_update_int8(
                    codes,
                    grid,
                    torch.ones_like(before),
                    *moments,
                    lr=0.00001,
                    weight_decay=0.0,
                    betas=(0.9, 0.95),
                    eps=1e-8,
                    update=1,
                    seed=43,
                    stream=0,
                    scale_policy="absmax",
                    diagnostics=True,
                )
                assert counts is not None
                assert counts.weight_count == counts.subgrid_updates == rows * width
                assert counts.clipped_targets == 0
                assert 0 < counts.changed_scales <= rows * 22
                actual = grid.dequantize(codes) - before
                assert torch.allclose(
                    actual.square().sum(), counts.effective_movement_ss
                )

    def test_fresh_absmax_policy_and_fixed_noop(self):
        codes = torch.tensor([[11, -41, 4, 113]], dtype=torch.int8)
        grid = FixedInt8Grid(torch.tensor([[[0.01337], [0.333]]]), 2)
        before = grid.dequantize(codes)
        state = [torch.zeros_like(before) for _ in range(2)]
        settings = {
            "lr": 0.001,
            "weight_decay": 0.0,
            "betas": (0.9, 0.95),
            "eps": 1e-8,
            "update": 1,
            "seed": 123,
            "stream": 4,
        }
        counts = adamw_update_int8(
            codes,
            grid,
            torch.zeros_like(before),
            *state,
            diagnostics=True,
            **settings,
        )
        assert counts is not None
        assert counts.changed_codes == 0
        assert counts.changed_scales == 0
        assert counts.effective_movement_ss == 0
        assert torch.equal(before, grid.dequantize(codes))
        target_grid = grid.refreshed(before)
        assert torch.allclose(
            target_grid.scales.flatten(),
            torch.tensor([0.01337 * 41, 0.333 * 113]) / 127,
        )
        # Same real-valued no-op, but a scale change legitimately remaps codes.
        counts = adamw_update_int8(
            codes,
            grid,
            torch.zeros_like(before),
            *state,
            scale_policy="absmax",
            diagnostics=True,
            **settings,
        )
        assert counts is not None
        assert counts.changed_scales == 2
        assert counts.code_movement_ss > 0
        assert counts.scale_movement_ss > 0
        assert torch.equal(grid.scales, target_grid.scales)
        actual = before - grid.dequantize(codes)
        assert torch.all(actual.reshape(1, 2, 2).abs() <= grid.scales * (1 + 1e-6))
        assert torch.allclose(
            actual.square().sum(), counts.effective_movement_ss, atol=1e-6
        )


if __name__ == "__main__":
    unittest.main()
