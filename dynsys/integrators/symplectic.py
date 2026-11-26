"""Symplectic geometric integrators for Hamiltonian systems."""

from __future__ import annotations

import math
import time
from typing import Sequence, Tuple

from ..core import DynamicalSystem, HamiltonianSystem, ODESolution, Vector
from .base import Integrator


class VelocityVerlet(Integrator):
    """2nd-order symplectic Störmer-Verlet integrator for separable Hamiltonians."""

    name = "VelocityVerlet"
    is_adaptive = False
    is_symplectic = True
    order = 2

    def __init__(self, dt: float = 0.01) -> None:
        if dt <= 0.0:
            raise ValueError("Time step dt must be strictly positive.")
        self.dt = float(dt)

    def integrate(
        self,
        system: DynamicalSystem,
        y0: Sequence[float],
        t_span: Tuple[float, float],
        max_points: int = 20000,
    ) -> ODESolution:
        if not isinstance(system, HamiltonianSystem) or not system.is_separable:
            raise TypeError(
                f"{self.name} requires a separable HamiltonianSystem; "
                f"use ImplicitMidpoint for general systems."
            )

        t_start = time.perf_counter()
        y, t, tf = self._validate_inputs(y0, t_span)
        half = len(y) // 2
        q = y[:half]
        p = y[half:]

        ts: Vector = [t]
        ys: list[Vector] = [y[:]]
        energies: Vector = []
        h0 = system.hamiltonian(y)
        if h0 is not None:
            energies.append(h0)
        steps: Vector = []

        nfev = 0
        accepted = 0
        dp = system.neg_grad_V(q)
        nfev += 1

        while t < tf - 1e-12:
            h = min(self.dt, tf - t)
            # Kick-Drift-Kick
            p_half = [p[i] + 0.5 * h * dp[i] for i in range(half)]
            dq = system.grad_T(p_half)
            q_next = [q[i] + h * dq[i] for i in range(half)]
            dp_next = system.neg_grad_V(q_next)
            p_next = [p_half[i] + 0.5 * h * dp_next[i] for i in range(half)]
            nfev += 2

            state = q_next + p_next
            if any(not math.isfinite(v) for v in state):
                return ODESolution(
                    t=ts,
                    y=ys,
                    method=self.name,
                    nfev=nfev,
                    n_accepted=accepted,
                    wall_time_ms=(time.perf_counter() - t_start) * 1000.0,
                    success=False,
                    message=f"Numerical overflow at t={t:.4f}.",
                    energy=energies or None,
                    step_sizes=steps,
                    state_labels=list(system.state_labels),
                )

            q, p, dp = q_next, p_next, dp_next
            t += h
            accepted += 1
            ts.append(t)
            ys.append(state)
            steps.append(h)
            if energies:
                e = system.hamiltonian(state)
                if e is not None:
                    energies.append(e)

        idx = self._downsample_indices(len(ts), max_points)
        return ODESolution(
            t=[ts[i] for i in idx],
            y=[ys[i] for i in idx],
            method=self.name,
            nfev=nfev,
            n_accepted=accepted,
            wall_time_ms=(time.perf_counter() - t_start) * 1000.0,
            energy=[energies[i] for i in idx] if energies else None,
            step_sizes=steps[:max_points],
            state_labels=list(system.state_labels),
        )


class Yoshida4(Integrator):
    """4th-order symplectic integrator (Yoshida 1990 triple Verlet composition).

    Preserves the symplectic 2-form dp ^ dq exactly and maintains bounded
    modified-Hamiltonian energy error over ultra-long time horizons.
    """

    name = "Yoshida4"
    is_adaptive = False
    is_symplectic = True
    order = 4

    _CBRT2 = 2.0 ** (1.0 / 3.0)
    _W1 = 1.0 / (2.0 - _CBRT2)
    _W0 = -_CBRT2 / (2.0 - _CBRT2)
    _C = (_W1 * 0.5, (_W0 + _W1) * 0.5, (_W0 + _W1) * 0.5, _W1 * 0.5)
    _D = (_W1, _W0, _W1)

    def __init__(self, dt: float = 0.01) -> None:
        if dt <= 0.0:
            raise ValueError("Time step dt must be strictly positive.")
        self.dt = float(dt)

    def integrate(
        self,
        system: DynamicalSystem,
        y0: Sequence[float],
        t_span: Tuple[float, float],
        max_points: int = 20000,
    ) -> ODESolution:
        if not isinstance(system, HamiltonianSystem) or not system.is_separable:
            raise TypeError(
                f"{self.name} requires a separable HamiltonianSystem; "
                f"use ImplicitMidpoint for non-separable Hamiltonian systems."
            )

        t_start = time.perf_counter()
        y, t, tf = self._validate_inputs(y0, t_span)
        half = len(y) // 2
        q = y[:half]
        p = y[half:]

        ts: Vector = [t]
        ys: list[Vector] = [y[:]]
        energies: Vector = []
        h0 = system.hamiltonian(y)
        if h0 is not None:
            energies.append(h0)
        steps: Vector = []

        nfev = 0
        accepted = 0

        while t < tf - 1e-12:
            h = min(self.dt, tf - t)
            # 3-stage Drift-Kick composition
            dq1 = system.grad_T(p)
            q = [q[i] + self._C[0] * h * dq1[i] for i in range(half)]
            dp1 = system.neg_grad_V(q)
            p = [p[i] + self._D[0] * h * dp1[i] for i in range(half)]

            dq2 = system.grad_T(p)
            q = [q[i] + self._C[1] * h * dq2[i] for i in range(half)]
            dp2 = system.neg_grad_V(q)
            p = [p[i] + self._D[1] * h * dp2[i] for i in range(half)]

            dq3 = system.grad_T(p)
            q = [q[i] + self._C[2] * h * dq3[i] for i in range(half)]
            dp3 = system.neg_grad_V(q)
            p = [p[i] + self._D[2] * h * dp3[i] for i in range(half)]

            dq4 = system.grad_T(p)
            q = [q[i] + self._C[3] * h * dq4[i] for i in range(half)]
            nfev += 7

            state = q + p
            if any(not math.isfinite(v) for v in state):
                return ODESolution(
                    t=ts,
                    y=ys,
                    method=self.name,
                    nfev=nfev,
                    n_accepted=accepted,
                    wall_time_ms=(time.perf_counter() - t_start) * 1000.0,
                    success=False,
                    message=f"Numerical overflow at t={t:.4f}.",
                    energy=energies or None,
                    step_sizes=steps,
                    state_labels=list(system.state_labels),
                )

            t += h
            accepted += 1
            ts.append(t)
            ys.append(state)
            steps.append(h)
            if energies:
                e = system.hamiltonian(state)
                if e is not None:
                    energies.append(e)

        idx = self._downsample_indices(len(ts), max_points)
        return ODESolution(
            t=[ts[i] for i in idx],
            y=[ys[i] for i in idx],
            method=self.name,
            nfev=nfev,
            n_accepted=accepted,
            wall_time_ms=(time.perf_counter() - t_start) * 1000.0,
            energy=[energies[i] for i in idx] if energies else None,
            step_sizes=steps[:max_points],
            state_labels=list(system.state_labels),
        )
