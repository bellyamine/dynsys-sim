"""Base integrator protocol and shared validation helpers."""

from __future__ import annotations

import math
from typing import Sequence, Tuple

from ..core import DynamicalSystem, ODESolution, Vector


class Integrator:
    """Abstract base class for numerical ODE integrators."""

    name: str = "Integrator"
    is_adaptive: bool = False
    is_symplectic: bool = False
    is_implicit: bool = False
    order: int = 1

    def integrate(
        self,
        system: DynamicalSystem,
        y0: Sequence[float],
        t_span: Tuple[float, float],
        max_points: int = 20000,
    ) -> ODESolution:
        raise NotImplementedError

    @staticmethod
    def _validate_inputs(y0: Sequence[float], t_span: Tuple[float, float]) -> Tuple[Vector, float, float]:
        t0, tf = float(t_span[0]), float(t_span[1])
        if not math.isfinite(t0) or not math.isfinite(tf) or tf <= t0:
            raise ValueError(f"Invalid t_span ({t0}, {tf}): tf must be strictly greater than t0.")
        state = [float(v) for v in y0]
        if not state or any(not math.isfinite(v) for v in state):
            raise ValueError("Initial condition y0 must be non-empty and finite.")
        return state, t0, tf

    @staticmethod
    def _downsample_indices(total: int, max_points: int) -> list[int]:
        if total <= max_points or max_points < 2:
            return list(range(total))
        step = (total - 1) / (max_points - 1)
        indices = [round(i * step) for i in range(max_points)]
        indices[0] = 0
        indices[-1] = total - 1
        return indices
