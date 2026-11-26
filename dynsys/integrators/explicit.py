"""Explicit fixed-step and adaptive embedded Runge-Kutta integrators."""

from __future__ import annotations

import math
import time
from typing import Sequence, Tuple

from ..core import (
    DynamicalSystem,
    ODESolution,
    Vector,
    vec_rms_error,
)
from .base import Integrator


class RK4(Integrator):
    """Classical 4th-order fixed-step Runge-Kutta integrator."""

    name = "RK4"
    is_adaptive = False
    order = 4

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
        t_start = time.perf_counter()
        y, t, tf = self._validate_inputs(y0, t_span)
        n = len(y)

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
            k1 = system.rhs(t, y)
            k2 = system.rhs(t + 0.5 * h, [y[i] + 0.5 * h * k1[i] for i in range(n)])
            k3 = system.rhs(t + 0.5 * h, [y[i] + 0.5 * h * k2[i] for i in range(n)])
            k4 = system.rhs(t + h, [y[i] + h * k3[i] for i in range(n)])
            nfev += 4

            y_next = [
                y[i] + (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
                for i in range(n)
            ]
            if any(not math.isfinite(v) for v in y_next):
                return ODESolution(
                    t=ts,
                    y=ys,
                    method=self.name,
                    nfev=nfev,
                    n_accepted=accepted,
                    wall_time_ms=(time.perf_counter() - t_start) * 1000.0,
                    success=False,
                    message=f"Numerical overflow / instability encountered at t={t:.4f}.",
                    energy=energies or None,
                    step_sizes=steps,
                    state_labels=list(system.state_labels),
                )

            y = y_next
            t += h
            accepted += 1
            ts.append(t)
            ys.append(y[:])
            steps.append(h)
            if energies:
                e = system.hamiltonian(y)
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


class DOPRI5(Integrator):
    """Dormand-Prince 5(4) adaptive Runge-Kutta solver with FSAL and PI control."""

    name = "DOPRI5"
    is_adaptive = True
    order = 5

    # Dormand-Prince Butcher tableau
    C2, C3, C4, C5 = 1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0
    A21 = 1.0 / 5.0
    A31, A32 = 3.0 / 40.0, 9.0 / 40.0
    A41, A42, A43 = 44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0
    A51, A52, A53, A54 = 19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0
    A61, A62, A63, A64, A65 = (
        9017.0 / 3168.0,
        -355.0 / 33.0,
        46732.0 / 5247.0,
        49.0 / 176.0,
        -5103.0 / 18656.0,
    )
    B1, B3, B4, B5, B6 = (
        35.0 / 384.0,
        500.0 / 1113.0,
        125.0 / 192.0,
        -2187.0 / 6784.0,
        11.0 / 84.0,
    )
    # 5th - 4th order error coefficients E_i = B_i - B_hat_i
    E1 = 71.0 / 57600.0
    E3 = -71.0 / 16695.0
    E4 = 71.0 / 1920.0
    E5 = -17253.0 / 339200.0
    E6 = 22.0 / 525.0
    E7 = -1.0 / 40.0

    def __init__(
        self,
        rtol: float = 1e-6,
        atol: float = 1e-9,
        dt_init: float = 0.01,
        dt_min: float = 1e-10,
        dt_max: float = 1.0,
        max_steps: int = 200000,
    ) -> None:
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.dt_init = float(dt_init)
        self.dt_min = float(dt_min)
        self.dt_max = float(dt_max)
        self.max_steps = int(max_steps)

    def integrate(
        self,
        system: DynamicalSystem,
        y0: Sequence[float],
        t_span: Tuple[float, float],
        max_points: int = 20000,
    ) -> ODESolution:
        t_start = time.perf_counter()
        y, t, tf = self._validate_inputs(y0, t_span)
        n = len(y)

        h = min(self.dt_init, tf - t, self.dt_max)
        k1 = system.rhs(t, y)
        nfev = 1

        ts: Vector = [t]
        ys: list[Vector] = [y[:]]
        energies: Vector = []
        h0 = system.hamiltonian(y)
        if h0 is not None:
            energies.append(h0)
        steps: Vector = []

        accepted = 0
        rejected = 0
        prev_err = 1.0

        while t < tf - 1e-12:
            if accepted + rejected >= self.max_steps:
                return ODESolution(
                    t=ts,
                    y=ys,
                    method=self.name,
                    nfev=nfev,
                    n_accepted=accepted,
                    n_rejected=rejected,
                    wall_time_ms=(time.perf_counter() - t_start) * 1000.0,
                    success=False,
                    message=f"Exceeded max_steps ({self.max_steps}).",
                    energy=energies or None,
                    step_sizes=steps,
                    state_labels=list(system.state_labels),
                )

            if t + h > tf:
                h = tf - t

            k2 = system.rhs(t + self.C2 * h, [y[i] + h * self.A21 * k1[i] for i in range(n)])
            k3 = system.rhs(
                t + self.C3 * h,
                [y[i] + h * (self.A31 * k1[i] + self.A32 * k2[i]) for i in range(n)],
            )
            k4 = system.rhs(
                t + self.C4 * h,
                [y[i] + h * (self.A41 * k1[i] + self.A42 * k2[i] + self.A43 * k3[i]) for i in range(n)],
            )
            k5 = system.rhs(
                t + self.C5 * h,
                [
                    y[i]
                    + h
                    * (self.A51 * k1[i] + self.A52 * k2[i] + self.A53 * k3[i] + self.A54 * k4[i])
                    for i in range(n)
                ],
            )
            k6 = system.rhs(
                t + h,
                [
                    y[i]
                    + h
                    * (
                        self.A61 * k1[i]
                        + self.A62 * k2[i]
                        + self.A63 * k3[i]
                        + self.A64 * k4[i]
                        + self.A65 * k5[i]
                    )
                    for i in range(n)
                ],
            )
            y_next = [
                y[i]
                + h
                * (
                    self.B1 * k1[i]
                    + self.B3 * k3[i]
                    + self.B4 * k4[i]
                    + self.B5 * k5[i]
                    + self.B6 * k6[i]
                )
                for i in range(n)
            ]
            k7 = system.rhs(t + h, y_next)
            nfev += 6

            if any(not math.isfinite(v) for v in y_next):
                h *= 0.25
                rejected += 1
                if h < self.dt_min:
                    return ODESolution(
                        t=ts,
                        y=ys,
                        method=self.name,
                        nfev=nfev,
                        n_accepted=accepted,
                        n_rejected=rejected,
                        wall_time_ms=(time.perf_counter() - t_start) * 1000.0,
                        success=False,
                        message="Step size collapsed under numerical instability.",
                        energy=energies or None,
                        step_sizes=steps,
                        state_labels=list(system.state_labels),
                    )
                continue

            err_vec = [
                h
                * (
                    self.E1 * k1[i]
                    + self.E3 * k3[i]
                    + self.E4 * k4[i]
                    + self.E5 * k5[i]
                    + self.E6 * k6[i]
                    + self.E7 * k7[i]
                )
                for i in range(n)
            ]
            err = vec_rms_error(err_vec, y, y_next, self.rtol, self.atol)

            if err <= 1.0:
                t += h
                y = y_next
                k1 = k7  # FSAL reuse
                accepted += 1
                ts.append(t)
                ys.append(y[:])
                steps.append(h)
                if energies:
                    e = system.hamiltonian(y)
                    if e is not None:
                        energies.append(e)

                # Hairer PI step-size controller (alpha = 0.7/5, beta = 0.4/5)
                if err < 1e-16:
                    factor = 5.0
                else:
                    factor = 0.9 * (err ** -0.14) * (prev_err ** 0.08)
                prev_err = max(err, 1e-4)
                h = min(self.dt_max, max(self.dt_min, h * min(5.0, max(0.2, factor))))
            else:
                rejected += 1
                factor = max(0.1, 0.9 * (err ** -0.2))
                h = max(self.dt_min, h * factor)
                if h <= self.dt_min and t + h == t:
                    return ODESolution(
                        t=ts,
                        y=ys,
                        method=self.name,
                        nfev=nfev,
                        n_accepted=accepted,
                        n_rejected=rejected,
                        wall_time_ms=(time.perf_counter() - t_start) * 1000.0,
                        success=False,
                        message="Step size underflow.",
                        energy=energies or None,
                        step_sizes=steps,
                        state_labels=list(system.state_labels),
                    )

        idx = self._downsample_indices(len(ts), max_points)
        return ODESolution(
            t=[ts[i] for i in idx],
            y=[ys[i] for i in idx],
            method=self.name,
            nfev=nfev,
            n_accepted=accepted,
            n_rejected=rejected,
            wall_time_ms=(time.perf_counter() - t_start) * 1000.0,
            energy=[energies[i] for i in idx] if energies else None,
            step_sizes=steps[:max_points],
            state_labels=list(system.state_labels),
        )


class CashKarp45(Integrator):
    """Cash-Karp 5(4) adaptive embedded Runge-Kutta solver."""

    name = "CashKarp45"
    is_adaptive = True
    order = 5

    C = (0.0, 0.2, 0.3, 0.6, 1.0, 0.875)
    B5 = (37.0 / 378.0, 0.0, 250.0 / 621.0, 125.0 / 594.0, 0.0, 512.0 / 1771.0)
    B4 = (2825.0 / 27648.0, 0.0, 18575.0 / 48384.0, 13525.0 / 55296.0, 277.0 / 14336.0, 0.25)

    def __init__(
        self,
        rtol: float = 1e-6,
        atol: float = 1e-9,
        dt_init: float = 0.01,
        dt_min: float = 1e-10,
        dt_max: float = 1.0,
        max_steps: int = 200000,
    ) -> None:
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.dt_init = float(dt_init)
        self.dt_min = float(dt_min)
        self.dt_max = float(dt_max)
        self.max_steps = int(max_steps)

    def integrate(
        self,
        system: DynamicalSystem,
        y0: Sequence[float],
        t_span: Tuple[float, float],
        max_points: int = 20000,
    ) -> ODESolution:
        t_start = time.perf_counter()
        y, t, tf = self._validate_inputs(y0, t_span)
        n = len(y)
        h = min(self.dt_init, tf - t, self.dt_max)

        ts: Vector = [t]
        ys: list[Vector] = [y[:]]
        energies: Vector = []
        h0 = system.hamiltonian(y)
        if h0 is not None:
            energies.append(h0)
        steps: Vector = []
        nfev = 0
        accepted = 0
        rejected = 0

        while t < tf - 1e-12:
            if accepted + rejected >= self.max_steps:
                break
            if t + h > tf:
                h = tf - t

            k1 = system.rhs(t, y)
            k2 = system.rhs(t + 0.2 * h, [y[i] + 0.2 * h * k1[i] for i in range(n)])
            k3 = system.rhs(
                t + 0.3 * h,
                [y[i] + h * (3.0 / 40.0 * k1[i] + 9.0 / 40.0 * k2[i]) for i in range(n)],
            )
            k4 = system.rhs(
                t + 0.6 * h,
                [y[i] + h * (0.3 * k1[i] - 0.9 * k2[i] + 1.2 * k3[i]) for i in range(n)],
            )
            k5 = system.rhs(
                t + h,
                [
                    y[i]
                    + h
                    * (
                        -11.0 / 54.0 * k1[i]
                        + 2.5 * k2[i]
                        - 70.0 / 27.0 * k3[i]
                        + 35.0 / 27.0 * k4[i]
                    )
                    for i in range(n)
                ],
            )
            k6 = system.rhs(
                t + 0.875 * h,
                [
                    y[i]
                    + h
                    * (
                        1631.0 / 55296.0 * k1[i]
                        + 175.0 / 512.0 * k2[i]
                        + 575.0 / 13824.0 * k3[i]
                        + 44275.0 / 110592.0 * k4[i]
                        + 253.0 / 4096.0 * k5[i]
                    )
                    for i in range(n)
                ],
            )
            nfev += 6

            y_next = [
                y[i]
                + h
                * (
                    self.B5[0] * k1[i]
                    + self.B5[2] * k3[i]
                    + self.B5[3] * k4[i]
                    + self.B5[5] * k6[i]
                )
                for i in range(n)
            ]
            err_vec = [
                h
                * (
                    (self.B5[0] - self.B4[0]) * k1[i]
                    + (self.B5[2] - self.B4[2]) * k3[i]
                    + (self.B5[3] - self.B4[3]) * k4[i]
                    + (self.B5[4] - self.B4[4]) * k5[i]
                    + (self.B5[5] - self.B4[5]) * k6[i]
                )
                for i in range(n)
            ]

            if any(not math.isfinite(v) for v in y_next):
                h = max(self.dt_min, h * 0.25)
                rejected += 1
                continue

            err = vec_rms_error(err_vec, y, y_next, self.rtol, self.atol)
            if err <= 1.0:
                t += h
                y = y_next
                accepted += 1
                ts.append(t)
                ys.append(y[:])
                steps.append(h)
                if energies:
                    e = system.hamiltonian(y)
                    if e is not None:
                        energies.append(e)
                factor = 5.0 if err < 1e-16 else min(5.0, max(0.2, 0.9 * (err ** -0.2)))
                h = min(self.dt_max, max(self.dt_min, h * factor))
            else:
                rejected += 1
                h = max(self.dt_min, h * max(0.1, 0.9 * (err ** -0.25)))

        idx = self._downsample_indices(len(ts), max_points)
        return ODESolution(
            t=[ts[i] for i in idx],
            y=[ys[i] for i in idx],
            method=self.name,
            nfev=nfev,
            n_accepted=accepted,
            n_rejected=rejected,
            wall_time_ms=(time.perf_counter() - t_start) * 1000.0,
            energy=[energies[i] for i in idx] if energies else None,
            step_sizes=steps[:max_points],
            state_labels=list(system.state_labels),
        )
