# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from functools import lru_cache
from typing import Sequence, Tuple, Union

import torch
from torch import Tensor


def int32_constant(values: Sequence[int], device: Union[str, torch.device]) -> Tensor:
    """Shared, read-only int32 tensor of ``values`` on ``device``.

    ``torch.tensor(list, device="cuda")`` is a synchronizing pageable copy, so shape
    constants used on every call are uploaded once per device instead.
    """
    return _int32_constant(tuple(int(v) for v in values), _concrete(torch.device(device)))


def _concrete(device: torch.device) -> torch.device:
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


@lru_cache(maxsize=None)
def _int32_constant(values: Tuple[int, ...], device: torch.device) -> Tensor:
    return torch.tensor(values, dtype=torch.int32, device=device)
