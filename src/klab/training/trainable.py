"""Select which model storages an optimizer updates."""

from __future__ import annotations

import torch

from klab.config.models import RunConfig
from klab.model.inspection import named_tensor_inventory


def apply_trainable_parameter_filter(
    model: torch.nn.Module, config: RunConfig
) -> tuple[tuple[str, torch.nn.Parameter], ...]:
    """Freeze every nonselected storage and return main optimizer parameters by name.

    Sparse row-wise Adagrad parameters (such as UltraMemV2 value pools) remain
    ``requires_grad=False`` so autograd never allocates dense gradient storage;
    their trainability is controlled via ``pool.sparse_trainable``.
    """
    from klab.model.engram_nvme import (
        sparse_device_engram_tables,
        tiered_nvme_store_of,
    )
    from klab.model.ultramem_v2 import (
        is_sparse_row_adagrad_parameter,
        sparse_row_adagrad_pools,
    )

    pools: dict[str, object] = dict(sparse_row_adagrad_pools(model))
    pools.update(dict(sparse_device_engram_tables(model)))
    tiered_store = tiered_nvme_store_of(model)
    names = config.training.trainable_parameters
    if names is None:
        for pool in pools.values():
            pool.sparse_trainable = True  # type: ignore[attr-defined]
        if tiered_store is not None:
            tiered_store.sparse_trainable = tiered_store.lr_multiplier > 0.0
        return tuple(
            (name, parameter)
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
            and not is_sparse_row_adagrad_parameter(parameter)
        )
    inventory = named_tensor_inventory(
        config.model,
        config.attention,
        trainable_parameters=names,
        sparse_engram=config.uses_sparse_engram,
    )
    parameters = dict(model.named_parameters())
    selected: list[tuple[str, torch.nn.Parameter]] = []
    for name in names:
        spec = inventory.get(name)
        if spec is None or not spec.trainable:
            raise ValueError(
                f"configured trainable parameter is not a canonical model storage: {name}"
            )
        if spec.offloaded_storage == "tiered_nvme":
            continue
        if name not in parameters:
            raise ValueError(
                f"configured trainable parameter is not a canonical model storage: {name}"
            )
        if not is_sparse_row_adagrad_parameter(parameters[name]):
            selected.append((name, parameters[name]))
    selected_names = set(names)
    for name, parameter in parameters.items():
        if is_sparse_row_adagrad_parameter(parameter):
            parameter.requires_grad_(False)
        else:
            parameter.requires_grad_(name in selected_names)
    for pool_name, pool in pools.items():
        pool.sparse_trainable = pool_name in selected_names  # type: ignore[attr-defined]
    if tiered_store is not None:
        tiered_store.sparse_trainable = tiered_store.lr_multiplier > 0.0 and any(
            inventory[n].offloaded_storage == "tiered_nvme"
            for n in selected_names
            if n in inventory
        )
    return tuple(selected)
