"""Integrator accuracy, conservation, and computational cost benchmarking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from ..core import DynamicalSystem, HamiltonianSystem, Vector, vec_norm2, vec_sub
from ..integrators.base import Integrator
from ..integrators.explicit import CashKarp45, DOPRI5, RK4
from ..integrators.implicit import ImplicitMidpoint, RadauIIA5
from ..integrators.symplectic import VelocityVerlet, Yoshida4


@dataclass
class BenchmarkEntry:
    """Single solver benchmark measurement against a high-precision reference."""

    method: str
    order: int
    is_adaptive: bool
    is_implicit: bool
    is_symplectic: bool
    nfev: int
    njev: int
    n_accepted: int
    n_rejected: int
    wall_time_ms: float
    final_l2_error: float
    max_energy_drift: Optional[float]
    success: bool


def compare_integrators(
    system: DynamicalSystem,
    y0: Sequence[float],
    t_span: Tuple[float, float],
    dt: float = 0.02,
    rtol: float = 1e-6,
    atol: float = 1e-9,
    methods: Optional[Sequence[str]] = None,
) -> List[BenchmarkEntry]:
    """Benchmark multiple solvers against an ultra-tight DOPRI5 reference trajectory."""
    ref_solver = DOPRI5(rtol=1e-11, atol=1e-13, dt_init=min(0.005, dt), dt_max=0.05, max_steps=300000)
    ref_sol = ref_solver.integrate(system, y0, t_span, max_points=500)
    y_ref_final: Vector = ref_sol.y[-1]

    candidates: List[Integrator] = []
    available: dict[str, Integrator] = {
        "RK4": RK4(dt=dt),
        "DOPRI5": DOPRI5(rtol=rtol, atol=atol, dt_init=dt),
        "CashKarp45": CashKarp45(rtol=rtol, atol=atol, dt_init=dt),
        "ImplicitMidpoint": ImplicitMidpoint(dt=dt),
        "RadauIIA5": RadauIIA5(rtol=rtol, atol=atol, dt_init=dt),
    }
    if isinstance(system, HamiltonianSystem) and system.is_separable:
        available["VelocityVerlet"] = VelocityVerlet(dt=dt)
        available["Yoshida4"] = Yoshida4(dt=dt)

    if methods is None:
        candidates = list(available.values())
    else:
        for m in methods:
            if m in available:
                candidates.append(available[m])

    results: List[BenchmarkEntry] = []
    for solver in candidates:
        sol = solver.integrate(system, y0, t_span, max_points=2000)
        if sol.success and sol.y:
            err = vec_norm2(vec_sub(sol.y[-1], y_ref_final))
        else:
            err = float("nan")
        results.append(
            BenchmarkEntry(
                method=sol.method,
                order=solver.order,
                is_adaptive=solver.is_adaptive,
                is_implicit=solver.is_implicit,
                is_symplectic=solver.is_symplectic,
                nfev=sol.nfev,
                njev=sol.njev,
                n_accepted=sol.n_accepted,
                n_rejected=sol.n_rejected,
                wall_time_ms=sol.wall_time_ms,
                final_l2_error=err,
                max_energy_drift=sol.max_energy_drift,
                success=sol.success,
            )
        )
    return results
