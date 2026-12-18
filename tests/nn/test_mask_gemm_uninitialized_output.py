# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""mask_gemm fwd allocates its output and pair mask uninitialized, so every tile must write every row."""

import contextlib

import pytest
import torch

from warpconvnet.geometry.coords.ops.batch_index import batch_indexed_coordinates
from warpconvnet.geometry.coords.ops.stride import stride_coords
from warpconvnet.geometry.coords.search.torch_discrete import generate_kernel_map
from warpconvnet.geometry.types.voxels import Voxels
from warpconvnet.nn.functional.sparse_conv import _explicit_gemm_forward_logic
from warpconvnet.nn.functional.sparse_conv.detail.algo_params import _AB_MASK_GEMM
from warpconvnet.nn.functional.sparse_conv.detail.dispatch import _execute_forward

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

_FWD_TILES = sorted({entry[1]["tile_id"] for entry in _AB_MASK_GEMM})


@contextlib.contextmanager
def garbage_filled_empty():
    """torch.empty that hands out NaN- or -1-filled tensors, as reused memory might be."""
    empty = torch.empty

    def poisoned(*args, **kwargs):
        tensor = empty(*args, **kwargs)
        if tensor.dtype == torch.bool:
            return tensor
        return tensor.fill_(float("nan") if tensor.is_floating_point() else -1)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch, "empty", poisoned)
        yield


def _kernel_map(kernel_size, stride, isolated_outputs):
    """Kernel map over random voxels; isolated_outputs adds output rows no input reaches."""
    torch.manual_seed(0)
    coords = [
        torch.unique(torch.randint(0, 12, (500, 3), dtype=torch.int32), dim=0) for _ in range(2)
    ]
    voxels = Voxels(coords, [torch.randn(c.shape[0], 64) for c in coords]).to("cuda")
    in_coords = batch_indexed_coordinates(voxels.coordinate_tensor, voxels.offsets)
    out_coords = in_coords if stride == 1 else stride_coords(in_coords, (stride,) * 3)[0]
    if isolated_outputs:
        far = torch.tensor([[0, 1000, 1000, 1000], [1, -1000, 0, 0]], dtype=torch.int32)
        out_coords = torch.cat([out_coords, far.cuda()])
    kmap = generate_kernel_map(in_coords, out_coords, (stride,) * 3, kernel_size)
    return voxels.feature_tensor.half(), kmap, out_coords.shape[0]


@pytest.mark.parametrize("tile_id", _FWD_TILES)
@pytest.mark.parametrize(
    "kernel_size,stride,isolated_outputs",
    [((3, 3, 3), 1, True), ((2, 2, 2), 2, False)],
    ids=["subm_isolated_rows", "stride2"],
)
def test_fwd_writes_every_output_row(tile_id, kernel_size, stride, isolated_outputs):
    features, kmap, num_out = _kernel_map(kernel_size, stride, isolated_outputs)
    K = len(kmap)
    weight = torch.randn(K, 64, 64, device="cuda", dtype=torch.half)
    reference = _explicit_gemm_forward_logic(features, weight, kmap, num_out, torch.half)

    with garbage_filled_empty():
        try:
            output = _execute_forward(
                "mask_gemm",
                {"tile_id": tile_id},
                features,
                weight,
                kmap,
                num_out,
                torch.half,
                None,
            )
        except (RuntimeError, ValueError) as error:
            pytest.skip(f"tile {tile_id} does not run this shape: {error}")

    assert not output.isnan().any(), f"tile {tile_id} left output rows unwritten"
    rdiff = (
        (output.float() - reference.float()).abs().mean() / reference.float().abs().mean()
    ).item()
    assert rdiff < 1e-1, f"tile {tile_id} rdiff {rdiff:.3e}"
