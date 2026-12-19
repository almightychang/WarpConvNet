# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import warnings

import pytest
import torch

from warpconvnet.geometry.coords.ops.stride import stride_coords
from warpconvnet.geometry.types.voxels import Voxels
from warpconvnet.geometry.coords.ops.batch_index import batch_indexed_coordinates


@pytest.fixture
def setup_voxels():
    """Setup test voxels with random coordinates."""
    torch.manual_seed(0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B, min_N, max_N, C = 3, 100000, 1000000, 7
    Ns = torch.randint(min_N, max_N, (B,))
    voxel_size = 0.01
    coords = [(torch.rand((N, 3)) / voxel_size).int() for N in Ns]
    features = [torch.rand((N, C)) for N in Ns]
    voxels = Voxels(coords, features, device=device.type).unique()
    return voxels


def test_stride_coords(setup_voxels):
    """Test basic striding functionality."""
    voxels = setup_voxels
    batch_indexed_coords = batch_indexed_coordinates(
        voxels.coordinate_tensor,
        voxels.offsets,
    )

    output_coords, offsets = stride_coords(batch_indexed_coords, stride=(2, 2, 2))

    # Test output properties
    assert output_coords.shape[0] < batch_indexed_coords.shape[0]
    assert offsets.shape == (voxels.batch_size + 1,)


def test_stride_coords_matches_floor_division_per_batch():
    torch.manual_seed(1)
    coords = [torch.randint(-50, 50, (n, 3), dtype=torch.int32) for n in (3000, 1, 2000)]
    bcoords = batch_indexed_coordinates(
        torch.cat(coords).cuda(), torch.tensor([0, 3000, 3001, 5001])
    )

    out, offsets = stride_coords(bcoords, stride=(2, 3, 4))

    assert torch.equal(out[:, 0], out[:, 0].sort().values)
    assert offsets.tolist() == [0, *torch.bincount(out[:, 0].cpu()).cumsum(0).tolist()]
    divisor = torch.tensor([2, 3, 4], dtype=torch.int32)
    for b, c in enumerate(coords):
        expected = torch.div(c, divisor, rounding_mode="floor").unique(dim=0)
        assert torch.equal(out[offsets[b] : offsets[b + 1], 1:].cpu().unique(dim=0), expected)


def test_stride_coords_with_known_batch_count_reads_back_once():
    torch.manual_seed(2)
    coords = [torch.randint(-50, 50, (n, 3), dtype=torch.int32) for n in (3000, 2000, 0)]
    bcoords = batch_indexed_coordinates(
        torch.cat(coords).cuda(), torch.tensor([0, 3000, 5000, 5000])
    )
    expected, expected_offsets = stride_coords(bcoords, stride=(2, 2, 2))
    torch.cuda.synchronize()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        torch.cuda.set_sync_debug_mode("warn")
        try:
            out, offsets = stride_coords(bcoords, (2, 2, 2), check_range=False, num_batches=3)
        finally:
            torch.cuda.set_sync_debug_mode("default")
    syncs = [w for w in caught if "called a synchronizing CUDA operation" in str(w.message)]
    assert len(syncs) == 1
    assert torch.equal(out.unique(dim=0), expected.unique(dim=0))
    assert offsets.tolist() == [*expected_offsets.tolist(), expected_offsets[-1].item()]
