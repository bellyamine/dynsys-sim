"""Optional NumPy and SciPy interoperability backends for dynsys."""

from __future__ import annotations

import importlib
import time
from typing import Any, Optional, Sequence, Tuple

from .core import DynamicalSystem, ODESolution
from .integrators.base import Integrator


def get_numpy() -> Any:
    """Lazily import numpy, raising an actionable error if unavailable."""
    try:
        return importlib.import_module("numpy")
    except ImportError as exc:
        raise ImportError(
            "NumPy is required for this operation. Install it with: pip install numpy"
        ) from exc


def get_scipy_integrate() -> Any:
    """Lazily import scipy.integrate, raising an actionable error if unavailable."""
    try:
        return importlib.import_module("scipy.integrate")
    except ImportError as exc:
        raise ImportError(
            "SciPy is required for SciPySolver. Install it with: pip install scipy"
        ) from exc


def solution_to_numpy(sol: ODESolution) -> Tuple[Any, Any]:
    """Convert an ODESolution's time and state arrays to NumPy ndarrays (t, y)."""
    np = get_numpy()
    return np.asarray(sol.t, dtype=float), np.asarray(sol.y, dtype=float)


class SciPySolver(Integrator):
    """Adapter wrapping scipy.integrate.solve_ivp inside dynsys's Integrator interface.

    Supports SciPy methods such as 'RK45', 'DOP853', 'Radau', 'BDF', and 'LSODA'.
    """

    def __init__(
        self,
        scipy_method: str = "DOP853",
        rtol: float = 1e-6,
        atol: float = 1e-9,
        max_step: float = float("inf"),
        use_jacobian: bool = True,
    ) -> None:
        self.scipy_method = str(scipy_method)
        self.name = f"SciPy:{self.scipy_method}"
        self.is_adaptive = True
        self.is_implicit = self.scipy_method in {"Radau", "BDF"}
        self.order = 8 if self.scipy_method == "DOP853" else 5
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.max_step = float(max_step)
        self.use_jacobian = bool(use_jacobian)

    def integrate(
        self,
        system: DynamicalSystem,
        y0: Sequence[float],
        t_span: Tuple[float, float],
        max_points: int = 20000,
    ) -> ODESolution:
        sci_int = get_scipy_integrate()
        np = get_numpy()
        y_init, t0, tf = self._validate_inputs(y0, t_span)

        t_start = time.perf_counter()
        jac_fn = (
            (lambda t, y: np.asarray(system.jacobian(t, y), dtype=float))
            if self.use_jacobian and self.is_implicit
            else None
        )

        res = sci_int.solve_ivp(
            fun=lambda t, y: system.rhs(t, y),
            t_span=(t0, tf),
            y0=np.asarray(y_init, dtype=float),
            method=self.scipy_method,
            rtol=self.rtol,
            atol=self.atol,
            max_step=self.max_step,
            jac=jac_fn,
        )
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0

        ts = [float(v) for v in res.t]
        ys = [[float(v) for v in res.y[:, i]] for i in range(res.y.shape[1])]
        idx = self._downsample_indices(len(ts), max_points)

        ts_out = [ts[i] for i in idx]
        ys_out = [ys[i] for i in idx]

        energies: Optional[list[float]] = None
        if ys_out and system.hamiltonian(ys_out[0]) is not None:
            energies = [float(system.hamiltonian(row)) for row in ys_out]  # type: ignore[arg-type]

        return ODESolution(
            t=ts_out,
            y=ys_out,
            method=self.name,
            nfev=int(getattr(res, "nfev", 0)),
            njev=int(getattr(res, "njev", 0)),
            nlu=int(getattr(res, "nlu", 0)),
            n_accepted=max(0, len(ts) - 1),
            n_rejected=0,
            wall_time_ms=elapsed_ms,
            success=bool(res.success),
            message=str(res.message),
            energy=energies,
            state_labels=list(system.state_labels),
        )
