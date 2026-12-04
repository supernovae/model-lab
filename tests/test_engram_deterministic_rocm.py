"""Masked Engram counters must support deterministic ROCm training."""

import pytest
import torch

from klab.model.memory import _diagnostics


@pytest.mark.rocm
@pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available(),
    reason="requires an AMD ROCm device",
)
@pytest.mark.parametrize(
    "mask",
    [
        [[1, 1, 0], [1, 0, 0], [0, 0, 0]],
        [[0, 0, 0]] * 3,
        [[1, 1, 1]] * 3,
    ],
)
def test_masked_engram_diagnostics_match_cpu_in_deterministic_rocm(mask):
    addresses = torch.tensor([[1, 1, 3], [1, 1, 1], [0, 2, 3]])
    gate = torch.ones(3, 3, 1)
    values = torch.ones(3, 3, 2)
    hidden = torch.ones(3, 3, 4)
    mask = torch.tensor(mask, dtype=torch.bool)
    args = (addresses, gate, values, hidden)
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        cpu = _diagnostics(*args, 5, mask)
        rocm = _diagnostics(*(a.cuda() for a in args), 5, mask.cuda())
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)

    assert cpu.document_scoped and rocm.document_scoped
    metrics = (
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
    for metric in metrics:
        torch.testing.assert_close(getattr(cpu, metric), getattr(rocm, metric).cpu())
