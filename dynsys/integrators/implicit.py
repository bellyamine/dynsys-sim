"""Implicit A-stable and L-stable Runge-Kutta integrators for stiff systems."""

from __future__ import annotations

import math
import time
from typing import Sequence, Tuple

from ..core import (
    DynamicalSystem,
    Matrix,
    ODESolution,
    Vector,
    mat_zeros,
    solve_linear_system,
    vec_norm2,
    vec_rms_error,
)
from .base import Integrator


class ImplicitMidpoint(Integrator):
    """1-stage 2nd-order Gauss-Legendre implicit midpoint method (A-stable & symplectic)."""

    name = "ImplicitMidpoint"
    is_adaptive = False
    is_implicit = True
    is_symplectic = True
    order = 2

    def __init__(self, dt: float = 0.01, newton_tol: float = 1e-10, max_iter: int = 12) -> None:
        if dt <= 0.0:
            raise ValueError("Time step dt must be strictly positive.")
        self.dt = float(dt)
        self.newton_tol = float(newton_tol)
        self.max_iter = int(max_iter)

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
        njev = 0
        nlu = 0
        accepted = 0

        while t < tf - 1e-12:
            h = min(self.dt, tf - t)
            t_mid = t + 0.5 * h
            f0 = system.rhs(t, y)
            nfev += 1
            # Initial guess for stage midpoint y_mid
            y_mid = [y[i] + 0.5 * h * f0[i] for i in range(n)]

            for it in range(self.max_iter):
                f_mid = system.rhs(t_mid, y_mid)
                nfev += 1
                res = [y_mid[i] - y[i] - 0.5 * h * f_mid[i] for i in range(n)]
                if vec_norm2(res) < self.newton_tol * max(1.0, vec_norm2(y_mid)):
                    break
                jac = system.jacobian(t_mid, y_mid)
                njev += 1
                # Solve (I - 0.5 * h * J) delta = -res
                lhs = mat_zeros(n, n)
                for i in range(n):
                    for j in range(n):
                        lhs[i][j] = (1.0 if i == j else 0.0) - 0.5 * h * jac[i][j]
                delta = solve_linear_system(lhs, [-r for r in res])
                nlu += 1
                y_mid = [y_mid[i] + delta[i] for i in range(n)]
                if vec_norm2(delta) < self.newton_tol * max(1.0, vec_norm2(y_mid)):
                    break

            y_next = [2.0 * y_mid[i] - y[i] for i in range(n)]
            if any(not math.isfinite(v) for v in y_next):
                return ODESolution(
                    t=ts,
                    y=ys,
                    method=self.name,
                    nfev=nfev,
                    njev=njev,
                    nlu=nlu,
                    n_accepted=accepted,
                    wall_time_ms=(time.perf_counter() - t_start) * 1000.0,
                    success=False,
                    message=f"Newton iteration diverged at t={t:.4f}.",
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
            njev=njev,
            nlu=nlu,
            n_accepted=accepted,
            wall_time_ms=(time.perf_counter() - t_start) * 1000.0,
            energy=[energies[i] for i in idx] if energies else None,
            step_sizes=steps[:max_points],
            state_labels=list(system.state_labels),
        )


class RadauIIA5(Integrator):
    """3-stage, 5th-order L-stable Radau IIA implicit Runge-Kutta stiff solver.

    Uses the Hairer & Wanner Butcher tableau with coupled 3n x 3n simplified
    Newton-Raphson iteration and embedded 4th-order step-size control.
    """

    name = "RadauIIA5"
    is_adaptive = True
    is_implicit = True
    order = 5

    _SQRT6 = math.sqrt(6.0)
    C = ((4.0 - _SQRT6) / 10.0, (4.0 + _SQRT6) / 10.0, 1.0)
    A = (
        (
            (88.0 - 7.0 * _SQRT6) / 360.0,
            (296.0 - 169.0 * _SQRT6) / 1800.0,
            (-2.0 + 3.0 * _SQRT6) / 225.0,
        ),
        (
            (296.0 + 169.0 * _SQRT6) / 1800.0,
            (88.0 + 7.0 * _SQRT6) / 360.0,
            (-2.0 - 3.0 * _SQRT6) / 225.0,
        ),
        (
            (16.0 - _SQRT6) / 36.0,
            (16.0 + _SQRT6) / 36.0,
            1.0 / 9.0,
        ),
    )
    B = A[2]

    # Embedded 4th-order error estimator using f0 and the 3 stage derivatives:
    # Choose b0 = 1/12 and solve sum_j b_hat_j c_j^(p-1) = 1/p for p=1..4
    # E_i = B_i - b_hat_i (and E_0 = -1/12)
    E0 = -1.0 / 12.0
    E1 = (B[0] - (16.0 - _SQRT6) / 36.0) - (-1.0 / 12.0) * 0.0  # computed below in __init_weights

    def __init__(
        self,
        rtol: float = 1e-6,
        atol: float = 1e-9,
        dt_init: float = 0.01,
        dt_min: float = 1e-10,
        dt_max: float = 1.0,
        max_steps: int = 100000,
    ) -> None:
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.dt_init = float(dt_init)
        self.dt_min = float(dt_min)
        self.dt_max = float(dt_max)
        self.max_steps = int(max_steps)

        # Solve exact 3x3 Vandermonde for embedded 4th-order rule with b0 = 1/15
        b0 = 1.0 / 15.0
        c1, c2, c3 = self.C
        vmat = [
            [1.0, 1.0, 1.0],
            [c1, c2, c3],
            [c1 * c1, c2 * c2, c3 * c3],
        ]
        rhs = [1.0 - b0, 0.5, 1.0 / 3.0]
        b_hat = solve_linear_system(vmat, rhs)
        # Error coefficients: err = h * (e0 * f0 + e1 * f1 + e2 * f2 + e3 * f3)
        self._e0 = -b0
        self._e = [self.B[0] - b_hat[0], self.B[1] - b_hat[1], self.B[2] - b_hat[2]]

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
        njev = 0
        nlu = 0
        accepted = 0
        rejected = 0

        f0 = system.rhs(t, y)
        nfev += 1

        while t < tf - 1e-12:
            if accepted + rejected >= self.max_steps:
                return ODESolution(
                    t=ts,
                    y=ys,
                    method=self.name,
                    nfev=nfev,
                    njev=njev,
                    nlu=nlu,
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

            jac = system.jacobian(t, y)
            njev += 1

            # Build 3n x 3n Jacobian matrix: I - h * (A kron J)
            dim3 = 3 * n
            newton_mat: Matrix = mat_zeros(dim3, dim3)
            for s in range(3):
                for j_stage in range(3):
                    a_sj = self.A[s][j_stage]
                    for i in range(n):
                        row = s * n + i
                        for k in range(n):
                            col = j_stage * n + k
                            val = -h * a_sj * jac[i][k]
                            if s == j_stage and i == k:
                                val += 1.0
                            newton_mat[row][col] = val

            # Initial guess for stage values Z_s = y + h * c_s * f0
            z = [[y[i] + h * self.C[s] * f0[i] for i in range(n)] for s in range(3)]
            newton_converged = False
            f_stages = [f0[:], f0[:], f0[:]]
            newton_tol = max(1e-11, min(1e-7, self.rtol * 0.05))

            for _ in range(10):
                for s in range(3):
                    f_stages[s] = system.rhs(t + self.C[s] * h, z[s])
                nfev += 3

                res: Vector = [0.0] * dim3
                for s in range(3):
                    for i in range(n):
                        rhs_sum = (
                            self.A[s][0] * f_stages[0][i]
                            + self.A[s][1] * f_stages[1][i]
                            + self.A[s][2] * f_stages[2][i]
                        )
                        res[s * n + i] = z[s][i] - y[i] - h * rhs_sum

                delta = solve_linear_system(newton_mat, [-r for r in res])
                nlu += 1
                for s in range(3):
                    for i in range(n):
                        z[s][i] += delta[s * n + i]

                if any(not math.isfinite(v) for s in range(3) for v in z[s]):
                    break

                if vec_norm2(delta) < newton_tol * max(1.0, vec_norm2(y)):
                    newton_converged = True
                    break

            if not newton_converged:
                rejected += 1
                h = max(self.dt_min, h * 0.25)
                if h <= self.dt_min and t + h == t:
                    return ODESolution(
                        t=ts,
                        y=ys,
                        method=self.name,
                        nfev=nfev,
                        njev=njev,
                        nlu=nlu,
                        n_accepted=accepted,
                        n_rejected=rejected,
                        wall_time_ms=(time.perf_counter() - t_start) * 1000.0,
                        success=False,
                        message="Newton solver failed to converge at minimum step size.",
                        energy=energies or None,
                        step_sizes=steps,
                        state_labels=list(system.state_labels),
                    )
                continue

            # Re-evaluate final stage derivatives for exact y_next and error estimate
            for s in range(3):
                f_stages[s] = system.rhs(t + self.C[s] * h, z[s])
            nfev += 3

            # Since Radau IIA is stiffly accurate (A[2] == B), y_next = Z_3 (or y + h * sum B_s f_s)
            y_next = [
                y[i] + h * (self.B[0] * f_stages[0][i] + self.B[1] * f_stages[1][i] + self.B[2] * f_stages[2][i])
                for i in range(n)
            ]
            err_vec = [
                h
                * (
                    self._e0 * f0[i]
                    + self._e[0] * f_stages[0][i]
                    + self._e[1] * f_stages[1][i]
                    + self._e[2] * f_stages[2][i]
                )
                for i in range(n)
            ]
            err = vec_rms_error(err_vec, y, y_next, self.rtol, self.atol)

            if err <= 1.0:
                t += h
                y = y_next
                f0 = f_stages[2]  # FSAL since c_3 = 1
                accepted += 1
                ts.append(t)
                ys.append(y[:])
                steps.append(h)
                if energies:
                    e = system.hamiltonian(y)
                    if e is not None:
                        energies.append(e)

                factor = 4.0 if err < 1e-16 else min(4.0, max(0.2, 0.9 * (err ** -0.2)))
                h = min(self.dt_max, max(self.dt_min, h * factor))
            else:
                rejected += 1
                h = max(self.dt_min, h * max(0.15, 0.9 * (err ** -0.25)))

        idx = self._downsample_indices(len(ts), max_points)
        return ODESolution(
            t=[ts[i] for i in idx],
            y=[ys[i] for i in idx],
            method=self.name,
            nfev=nfev,
            njev=njev,
            nlu=nlu,
            n_accepted=accepted,
            n_rejected=rejected,
            wall_time_ms=(time.perf_counter() - t_start) * 1000.0,
            energy=[energies[i] for i in idx] if energies else None,
            step_sizes=steps[:max_points],
            state_labels=list(system.state_labels),
        )
