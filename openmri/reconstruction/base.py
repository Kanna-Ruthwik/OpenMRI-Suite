"""Common reconstruction interface enforcing explicit complex inputs and convergence logging."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import numpy as np
from numpy.typing import NDArray


@dataclass
class ReconstructionOutput:
    image: NDArray[np.complex128]
    method: str
    convergence_residuals: list[float] = field(default_factory=list)
    metadata: dict[str, object] = field(default_factory=dict)


class BaseReconstructor(ABC):
    """Unified interface for classical, iterative, and learned MRI reconstructors."""

    @abstractmethod
    def reconstruct(
        self,
        kspace_coils: NDArray[np.complex128],
        mask: NDArray[np.float64],
        sensitivities: NDArray[np.complex128],
    ) -> ReconstructionOutput:
        ...
