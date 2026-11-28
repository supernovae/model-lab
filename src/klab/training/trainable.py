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
    from klab.model.ultramem_v2 import (
        is_sparse_row_adagrad_parameter,
        sparse_row_adagrad_pools,
    )

    pools = dict(sparse_row_adagrad_pools(model))
    names = config.training.trainable_parameters
    if names is None:
        for pool in pools.values():
            pool.sparse_trainable = True
        return tuple(
            (name, parameter)
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
            and not is_sparse_row_adagrad_parameter(parameter)
        )
    inventory = named_tensor_inventory(
        config.model, config.attention, trainable_parameters=names
    )
    parameters = dict(model.named_parameters())
    selected: list[tuple[str, torch.nn.Parameter]] = []
    for name in names:
        if name not in parameters or not inventory[name].trainable:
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
        pool.sparse_trainable = pool_name in selected_names
    return tuple(selected)
