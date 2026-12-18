import pytest
import torch

from warpconvnet.geometry.coords.search.torch_discrete import generate_kernel_map
from warpconvnet.utils.device_constant import int32_constant

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_reuses_one_tensor_per_values_and_device():
    first = int32_constant((3, 3, 3), "cuda")
    assert int32_constant([3, 3, 3], torch.device("cuda", torch.cuda.current_device())) is first
    assert first.device.index == torch.cuda.current_device()
    assert first.dtype == torch.int32 and first.tolist() == [3, 3, 3]
    assert int32_constant((1, 2, 2, 2), "cuda") is not first


def test_cached_constant_does_not_sync():
    int32_constant((1, 2, 2, 2), "cuda")
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        int32_constant((1, 2, 2, 2), "cuda")
    finally:
        torch.cuda.set_sync_debug_mode("default")


def test_strided_kernel_map_uploads_no_constants(monkeypatch):
    """Repeated kernel-map searches reuse the uploaded kernel size and stride."""
    coords = torch.unique(torch.randint(0, 64, (4000, 3), device="cuda", dtype=torch.int32), dim=0)
    in_coords = torch.nn.functional.pad(coords, (1, 0))
    out_coords = torch.unique(torch.div(in_coords, 2, rounding_mode="floor"), dim=0)
    kwargs = dict(in_to_out_stride_ratio=(2, 2, 2), kernel_size=(3, 3, 3), kernel_dilation=(1, 1, 1))
    generate_kernel_map(in_coords, out_coords, **kwargs)

    copies = []
    tensor = torch.tensor

    def record(data, *args, **kw):
        if kw.get("device") is not None and torch.device(kw["device"]).type == "cuda":
            copies.append(data)
        return tensor(data, *args, **kw)

    monkeypatch.setattr(torch, "tensor", record)
    generate_kernel_map(in_coords, out_coords, **kwargs)
    assert copies == []
