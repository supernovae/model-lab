"""Masked Engram occupancy uses the same deterministic path on CPU and ROCm."""

from collections import Counter

import pytest
import torch

from klab.model.memory import _diagnostics

_METRICS = (
    "lookup_count",
    "unique_addresses",
    "collision_count",
    "bucket_reuse_rate",
    "table_utilization",
    "maximum_address_fraction",
    "gate_mean",
    "value_norm",
    "hidden_norm",
)


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.rocm)])
def device(request):
    if request.param == "cuda" and (
        not torch.version.hip or not torch.cuda.is_available()
    ):
        pytest.skip("requires an AMD ROCm device")
    return request.param


@pytest.mark.parametrize("table_size", [5, 13_020_853])
@pytest.mark.parametrize(
    "mask",
    [
        [[1, 0, 1, 1], [0, 1, 0, 0], [0, 0, 0, 0]],
        [[0, 0, 0, 0]] * 3,
        [[1, 1, 1, 1]] * 3,
        [[], [], []],
    ],
)
def test_masked_engram_diagnostics_match_document_reference(device, table_size, mask):
    width = len(mask[0])
    rows = [[1, 4, 1, 4], [1, 4, 4, 4], [3, 2, 0, 2]]
    rows = [[table_size - 1 if x == 4 else x for x in row[:width]] for row in rows]
    addresses = torch.tensor(rows, device=device, dtype=torch.long)
    gate = torch.arange(1, 3 * width + 1, device=device, dtype=torch.float32).reshape(
        3, width, 1
    )
    values = torch.cat((gate, torch.zeros_like(gate)), dim=-1)
    hidden = torch.cat((gate * 2, torch.zeros_like(gate)), dim=-1)
    position_mask = torch.tensor(mask, device=device, dtype=torch.bool)
    counts = [
        Counter(x for x, keep in zip(row, m, strict=True) if keep)
        for row, m in zip(rows, mask, strict=True)
    ]
    lengths = [sum(c.values()) for c in counts]
    total = sum(lengths)
    unique = sum(map(len, counts))
    denominator = max(total, 1)
    gate_sum = sum(
        i + 1 for i, keep in enumerate(x for row in mask for x in row) if keep
    )
    expected = (
        float(total),
        unique,
        float(total - unique),
        (total - unique) / denominator,
        sum(len(c) * n for c, n in zip(counts, lengths, strict=True))
        / denominator
        / table_size,
        sum(max(c.values(), default=0) for c in counts) / denominator,
        gate_sum / denominator,
        gate_sum / denominator,
        2 * gate_sum / denominator,
    )

    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        actual = _diagnostics(
            addresses, gate, values, hidden, table_size, position_mask
        )
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)

    assert actual.document_scoped
    for name, value in zip(_METRICS, expected, strict=True):
        target = torch.tensor(
            value, dtype=torch.long if isinstance(value, int) else torch.float32
        )
        torch.testing.assert_close(
            getattr(actual, name).cpu(), target, atol=0, rtol=1e-6
        )
