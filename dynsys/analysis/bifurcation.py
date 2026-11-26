"""Poincaré return maps and multi-parameter bifurcation diagram sweeps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Sequence, Tuple

from ..core import DynamicalSystem, ODESolution, Vector
from ..integrators.explicit import DOPRI5


@dataclass
class PoincareResult:
    """Hyperplane intersection crossings extracted from an ODE trajectory."""

    plane_index: int
    plane_value: float
    direction: int
    crossing_times: Vector
    crossings: List[Vector]


@dataclass
class BifurcationResult:
    """Parameter sweep capturing attractor local maxima across a control parameter."""

    param_name: str
    observable_index: int
    param_values: Vector
    attractor_values: List[Vector]

    def plot(self, show: bool = True) -> object:
        from ..viz import plot_bifurcation

        return plot_bifurcation(self, show=show)


def poincare_section(
    solution: ODESolution,
    plane_index: int = 2,
    plane_value: float = 27.0,
    direction: int = 1,
) -> PoincareResult:
    """Compute linearly interpolated Poincaré hyperplane crossings y[plane_index] = plane_value.

    direction: +1 for upward crossings, -1 for downward crossings, 0 for both.
    """
    ts = solution.t
    ys = solution.y
    crossing_times: Vector = []
    crossings: List[Vector] = []

    if len(ts) < 2:
        return PoincareResult(plane_index, plane_value, direction, crossing_times, crossings)

    n = len(ys[0])
    for i in range(len(ts) - 1):
        v0 = ys[i][plane_index] - plane_value
        v1 = ys[i + 1][plane_index] - plane_value
        crossed_up = v0 <= 0.0 and v1 > 0.0
        crossed_down = v0 >= 0.0 and v1 < 0.0

        if (direction > 0 and crossed_up) or (direction < 0 and crossed_down) or (
            direction == 0 and (crossed_up or crossed_down)
        ):
            denom = v1 - v0
            alpha = -v0 / denom if abs(denom) > 1e-15 else 0.5
            alpha = min(1.0, max(0.0, alpha))
            tc = ts[i] + alpha * (ts[i + 1] - ts[i])
            yc = [ys[i][j] + alpha * (ys[i + 1][j] - ys[i][j]) for j in range(n)]
            crossing_times.append(tc)
            crossings.append(yc)

    return PoincareResult(
        plane_index=plane_index,
        plane_value=plane_value,
        direction=direction,
        crossing_times=crossing_times,
        crossings=crossings,
    )


def bifurcation_sweep(
    system_factory: Callable[[float], DynamicalSystem],
    param_name: str,
    param_range: Tuple[float, float],
    num_params: int = 60,
    y0: Sequence[float] = (1.0, 1.0, 1.0),
    observable_index: int = 2,
    t_transient: float = 25.0,
    t_sample: float = 20.0,
    max_peaks_per_param: int = 40,
) -> BifurcationResult:
    """Sweep a system parameter and record local maxima of an observable after transient decay."""
    p_min, p_max = float(param_range[0]), float(param_range[1])
    steps = max(2, int(num_params))
    param_values: Vector = [
        p_min + (p_max - p_min) * i / (steps - 1) for i in range(steps)
    ]
    attractor_values: List[Vector] = []

    solver = DOPRI5(rtol=1e-5, atol=1e-8, dt_init=0.02, dt_max=0.05)

    for p_val in param_values:
        sys_inst = system_factory(p_val)
        sol = solver.integrate(sys_inst, y0=y0, t_span=(0.0, t_transient + t_sample), max_points=4000)

        # Extract local maxima after t >= t_transient
        peaks: Vector = []
        ts = sol.t
        ys = sol.y
        for idx in range(1, len(ts) - 1):
            if ts[idx] < t_transient:
                continue
            prev_v = ys[idx - 1][observable_index]
            curr_v = ys[idx][observable_index]
            next_v = ys[idx + 1][observable_index]
            if curr_v > prev_v and curr_v >= next_v:
                peaks.append(curr_v)
                if len(peaks) >= max_peaks_per_param:
                    break

        if not peaks and ys:
            # Fixed-point equilibrium: record final settled value
            peaks.append(ys[-1][observable_index])

        attractor_values.append(peaks)

    return BifurcationResult(
        param_name=param_name,
        observable_index=observable_index,
        param_values=param_values,
        attractor_values=attractor_values,
    )
