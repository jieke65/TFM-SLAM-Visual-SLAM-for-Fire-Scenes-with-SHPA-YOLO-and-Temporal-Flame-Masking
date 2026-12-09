"""C2f blocks with output attention and weight-compatible C2f parameters."""

import torch

from ultralytics.nn.EMA_GCSA import EMA, GCSA

from .block import C2f
from .conv import CoordAttention


class C2fCoordAttention(C2f):
    """Official C2f followed by coordinate attention."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, g: int = 1, e: float = 0.5):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.attention = CoordAttention(c2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.attention(super().forward(x))

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        return self.attention(super().forward_split(x))


class C2fEMA(C2f):
    """Official C2f followed by efficient multi-scale attention."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, g: int = 1, e: float = 0.5):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.attention = EMA(c2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.attention(super().forward(x))

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        return self.attention(super().forward_split(x))


class C2fGCSA(C2f):
    """Official C2f followed by global channel-spatial attention."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, g: int = 1, e: float = 0.5):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.attention = GCSA(c2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.attention(super().forward(x))

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        return self.attention(super().forward_split(x))
