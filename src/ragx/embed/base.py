from __future__ import annotations

from typing import Protocol

import numpy as np
from numpy.typing import NDArray

Vectors = NDArray[np.float32]


class Embedder(Protocol):
    model_id: str
    max_sequence_length: int

    def encode(self, texts: list[str]) -> Vectors: ...

    def tokenize(self, text: str) -> list[str]: ...
