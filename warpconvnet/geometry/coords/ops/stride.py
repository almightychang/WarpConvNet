# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Literal, Optional, Tuple
from jaxtyping import Int

import torch
from torch import Tensor

from warpconvnet.geometry.coords.ops.batch_index import offsets_from_batch_index
from warpconvnet.geometry.coords.ops.serialization import POINT_ORDERING, encode
from warpconvnet.utils.device_constant import int32_constant
from warpconvnet.utils.ntuple import ntuple
from warpconvnet.utils.ravel import ravel_multi_index_auto_shape
from warpconvnet.utils.unique import coordinate_hash_table, unique_inverse


@torch.no_grad()
def stride_coords(
    batch_indexed_coords: Int[Tensor, "N D+1"],
    stride: Tuple[int, ...],
    order: POINT_ORDERING | str = POINT_ORDERING.RANDOM,
    check_range: bool = True,
    num_batches: Optional[int] = None,
) -> Tuple[Int[Tensor, "M D+1"], Int[Tensor, "B + 1"]]:  # noqa: F821
    """
    Downsample batch-sorted coordinates by the stride.

    Floor division keeps in-range coordinates in range, so a caller that has range-checked
    ``batch_indexed_coords`` can pass ``check_range=False``. Passing ``num_batches`` spares a
    device-to-host read of the largest batch index.
    """
    num_spatial_dims = batch_indexed_coords.shape[1] - 1
    assert (
        len(stride) == num_spatial_dims
    ), f"Stride must match the number of spatial dimensions. Got {len(stride)} spatial dimensions for but coordinates with {num_spatial_dims} spatial dimensions."

    if all(s == 1 for s in stride):
        # Assume that the batch index is already sorted
        return batch_indexed_coords, offsets_from_batch_index(
            batch_indexed_coords[:, 0], num_batches
        )

    device = batch_indexed_coords.device
    batched_stride = int32_constant((1, *ntuple(stride, ndim=num_spatial_dims)), device)
    discretized_coords = torch.div(batch_indexed_coords, batched_stride, rounding_mode="floor")
    unique_rows, out_offsets = _unique_rows(discretized_coords, num_batches, check_range)
    # Ascending rows of batch-sorted coordinates stay batch-sorted.
    unique_coords = discretized_coords[unique_rows]
    if order != POINT_ORDERING.RANDOM:
        code_result = encode(unique_coords, order=order, return_perm=True)
        unique_coords = unique_coords[code_result.perm]
    return unique_coords, out_offsets


def _unique_rows(
    batch_indexed_coords: Int[Tensor, "N D+1"],  # noqa: F821
    num_batches: Optional[int],
    check_range: bool,
) -> Tuple[Int[Tensor, "M"], Int[Tensor, "B + 1"]]:  # noqa: F821
    """The rows the hash table keeps, ascending, and their batch offsets."""
    is_unique = coordinate_hash_table(batch_indexed_coords, check_range=check_range).unique_mask
    batch_index = batch_indexed_coords[:, 0]
    if num_batches is None:
        rows = torch.nonzero(is_unique).squeeze(1)
        return rows, offsets_from_batch_index(batch_index[rows])
    counts = torch.zeros(num_batches, dtype=torch.int64, device=is_unique.device)
    counts.index_add_(0, batch_index.long(), is_unique.long())
    offsets = torch.cat([counts.new_zeros(1), counts.cumsum(dim=0)]).cpu()
    return torch.nonzero_static(is_unique, size=int(offsets[-1])).squeeze(1), offsets
