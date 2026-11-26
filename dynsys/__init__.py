"""DynSys: Scientific library for dynamical systems simulation and numerical analysis."""

from __future__ import annotations

import importlib
from typing import Any, Dict, Optional, Sequence, Tuple, Union

from .analysis import (
    BenchmarkEntry,
    BifurcationResult,
    LyapunovResult,
    PoincareResult,
    bifurcation_sweep,
    compare_integrators,
    kaplan_yorke_dimension,
    lyapunov_spectrum,
    poincare_section,
)
from .backends import SciPySolver, solution_to_numpy
from .core import DynamicalSystem, HamiltonianSystem, ODESolution
from .integrators import (
    CashKarp45,
    DOPRI5,
    ImplicitMidpoint,
    Integrator,
    RK4,
    RadauIIA5,
    VelocityVerlet,
    Yoshida4,
)
from .systems import (
    CustomExpressionSystem,
    DoublePendulum,
    DuffingOscillator,
    HarmonicOscillator,
    HenonHeilesSystem,
    LorenzSystem,
    RobertsonStiffSystem,
    RosslerSystem,
    SYSTEM_REGISTRY,
    VanDerPolSystem,
    create_system,
)
from .viz import (
    animate_interactive,
    animate_trajectory,
    plot_bifurcation,
    plot_lyapunov,
    plot_phase,
    plot_timeseries,
)

__version__ = "0.5.0"


def simulate(
    system: Union[str, DynamicalSystem],
    method: Union[str, Integrator] = "DOPRI5",
    params: Optional[Dict[str, float]] = None,
    y0: Optional[Sequence[float]] = None,
    t_span: Tuple[float, float] = (0.0, 30.0),
    dt: float = 0.01,
    rtol: float = 1e-6,
    atol: float = 1e-9,
    max_points: int = 20000,
) -> ODESolution:
    """One-line helper to construct/run any dynamical system with any dynsys or SciPy solver."""
    sys_obj = create_system(system, params=params) if isinstance(system, str) else system
    init_y0 = list(y0) if y0 is not None else list(sys_obj.default_y0)

    if isinstance(method, Integrator):
        solver = method
    else:
        m = str(method).strip()
        if m == "DOPRI5":
            solver = DOPRI5(rtol=rtol, atol=atol, dt_init=dt)
        elif m == "CashKarp45":
            solver = CashKarp45(rtol=rtol, atol=atol, dt_init=dt)
        elif m == "RK4":
            solver = RK4(dt=dt)
        elif m == "RadauIIA5":
            solver = RadauIIA5(rtol=rtol, atol=atol, dt_init=dt)
        elif m == "ImplicitMidpoint":
            solver = ImplicitMidpoint(dt=dt)
        elif m == "VelocityVerlet":
            solver = VelocityVerlet(dt=dt)
        elif m == "Yoshida4":
            solver = Yoshida4(dt=dt)
        elif m.startswith("SciPy:"):
            solver = SciPySolver(scipy_method=m.split(":", 1)[1], rtol=rtol, atol=atol)
        elif m in {"RK45", "DOP853", "Radau", "BDF", "LSODA"}:
            solver = SciPySolver(scipy_method=m, rtol=rtol, atol=atol)
        else:
            raise ValueError(f"Unknown integrator '{method}'.")

    return solver.integrate(sys_obj, y0=init_y0, t_span=t_span, max_points=max_points)


def __getattr__(name: str) -> Any:
    """Lazy accessors so users can write `ds.np`, `ds.plt`, or `ds.scipy` from dynsys alone."""
    if name == "np":
        return importlib.import_module("numpy")
    if name == "plt":
        return importlib.import_module("matplotlib.pyplot")
    if name == "scipy":
        return importlib.import_module("scipy")
    raise AttributeError(f"module 'dynsys' has no attribute {name!r}")


__all__ = [
    "__version__",
    "DynamicalSystem",
    "HamiltonianSystem",
    "ODESolution",
    "Integrator",
    "RK4",
    "DOPRI5",
    "CashKarp45",
    "ImplicitMidpoint",
    "RadauIIA5",
    "VelocityVerlet",
    "Yoshida4",
    "SciPySolver",
    "LorenzSystem",
    "RosslerSystem",
    "VanDerPolSystem",
    "HenonHeilesSystem",
    "DoublePendulum",
    "DuffingOscillator",
    "RobertsonStiffSystem",
    "HarmonicOscillator",
    "CustomExpressionSystem",
    "SYSTEM_REGISTRY",
    "create_system",
    "simulate",
    "solution_to_numpy",
    "plot_timeseries",
    "plot_phase",
    "animate_trajectory",
    "animate_interactive",
    "plot_lyapunov",
    "plot_bifurcation",
    "LyapunovResult",
    "lyapunov_spectrum",
    "kaplan_yorke_dimension",
    "PoincareResult",
    "BifurcationResult",
    "poincare_section",
    "bifurcation_sweep",
    "BenchmarkEntry",
    "compare_integrators",
]
