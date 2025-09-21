from __future__ import annotations
from dataclasses import dataclass
from typing import List
import torch


@dataclass
class GateMatrixSpec:
    key: str
    shape: torch.Size
    layer_idx: int
    kind: str
    r_start: int
    r_len: int
    c_start: int
    c_len: int


@dataclass
class GateSpec:
    mats: List[GateMatrixSpec]
    total_gates: int
