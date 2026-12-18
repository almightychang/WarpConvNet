# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Kernel maps share one hash table per coordinate set, and the set is range-checked once."""

import pytest
import torch

from warpconvnet.geometry.coords.ops.stride import stride_coords
from warpconvnet.geometry.coords.search.packed_hashmap import PackedHashTable
from warpconvnet.geometry.coords.search.torch_discrete import coordinate_table, generate_kernel_map
from warpconvnet.geometry.types.voxels import Voxels
from warpconvnet.nn.modules.sparse_conv import SparseConv3d

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _voxels(n=3000, coord_range=40, channels=16, seed=0, far=None) -> Voxels:
    torch.manual_seed(seed)
    coords = torch.unique(torch.randint(0, coord_range, (2 * n, 3), dtype=torch.int32), dim=0)[:n]
    if far is not None:
        coords[0, 0] = far
    feats = torch.randn(coords.shape[0], channels, dtype=torch.half)
    return Voxels([coords], [feats]).to("cuda")


def _pairs(kernel_map):
    return [
        sorted(zip(kernel_map[k][0].tolist(), kernel_map[k][1].tolist()))
        for k in range(len(kernel_map.offsets) - 1)
    ]


@pytest.fixture
def inserts(monkeypatch):
    """The check_range of every hash-table insert."""
    calls = []
    insert = PackedHashTable.insert

    def recording_insert(self, coords, check_range=True):
        calls.append(check_range)
        return insert(self, coords, check_range=check_range)

    monkeypatch.setattr(PackedHashTable, "insert", recording_insert)
    return calls


@pytest.mark.parametrize("stride", [1, 2])
def test_kernel_map_from_a_given_table_matches_a_fresh_one(stride):
    voxels = _voxels()
    in_coords = voxels.batch_indexed_coordinates
    out_coords, _ = stride_coords(in_coords, (stride,) * 3)
    args = (in_coords, out_coords, (stride,) * 3, (3, 3, 3))

    fresh = generate_kernel_map(*args)
    given = generate_kernel_map(*args, in_hashtable=coordinate_table(in_coords))

    assert torch.equal(fresh.offsets, given.offsets)
    assert _pairs(fresh) == _pairs(given)


def test_one_table_per_coordinate_set(inserts):
    subm, down, coarse, coarse_again = (
        SparseConv3d(16, 16, kernel_size=3, bias=False),
        SparseConv3d(16, 16, kernel_size=2, stride=2, bias=False),
        SparseConv3d(16, 16, kernel_size=3, bias=False),
        SparseConv3d(16, 16, kernel_size=3, bias=False),
    )
    net = torch.nn.ModuleList([subm, down, coarse, coarse_again]).cuda().half()
    x = _voxels()
    with torch.inference_mode():
        for layer in net:
            x = layer(x)

    # fine set (checked), its strided copy for unique (not checked), coarse set (checked)
    assert inserts == [True, False, True]


def test_out_of_range_input_still_raises():
    # 140000 is past COORD_MAX, but its stride-2 image 70000 is not: only the input check catches it.
    voxels = _voxels(far=140_000)
    down = SparseConv3d(16, 16, kernel_size=2, stride=2, bias=False).cuda().half()
    with torch.inference_mode(), pytest.raises(ValueError, match="out of range"):
        down(voxels)


def test_stride_coords_checks_by_default():
    coords = _voxels(far=300_000).batch_indexed_coordinates
    with pytest.raises(ValueError, match="out of range"):
        stride_coords(coords, (2, 2, 2))
