"""Lyapunov exponent spectrum, Kaplan-Yorke dimension, and chaos diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Sequence

from ..core import DynamicalSystem, Matrix, Vector, modified_gram_schmidt


@dataclass
class LyapunovResult:
    """Results from Benettin variational Lyapunov spectrum estimation."""

    exponents: Vector
    convergence_t: Vector
    convergence_history: List[Vector]
    kaplan_yorke_dimension: float
    ks_entropy: float
    regime: str

    def plot(self, show: bool = True) -> object:
        from ..viz import plot_lyapunov

        return plot_lyapunov(self, show=show)


def kaplan_yorke_dimension(exponents: Sequence[float]) -> float:
    """Compute the Kaplan-Yorke (Lyapunov) fractal dimension D_KY."""
    sorted_exp = sorted((float(e) for e in exponents), reverse=True)
    if not sorted_exp or sorted_exp[0] <= 0.0:
        return 0.0
    running = 0.0
    j = 0
    for idx, lam in enumerate(sorted_exp):
        if running + lam >= 0.0:
            running += lam
            j = idx + 1
        else:
            break
    if j == len(sorted_exp):
        return float(j)
    denom = abs(sorted_exp[j])
    if denom < 1e-12:
        return float(j)
    return float(j) + running / denom


def _classify_regime(exponents: Sequence[float], tol: float = 0.025) -> str:
    pos_count = sum(1 for e in exponents if e > tol)
    zero_count = sum(1 for e in exponents if abs(e) <= tol)
    if pos_count >= 2:
        return "Hyperchaotic"
    if pos_count == 1:
        return "Chaotic Attractor"
    if zero_count >= 1:
        return "Periodic / Quasi-Periodic"
    return "Stable Equilibrium"


def _rk4_variational_step(
    system: DynamicalSystem,
    t: float,
    y: Vector,
    q_cols: List[Vector],
    h: float,
) -> tuple[Vector, List[Vector]]:
    """Advance both state y and n tangent vectors simultaneously via 4th-order RK4."""
    n = len(y)

    def deriv(time_val: float, state: Vector, tangents: List[Vector]) -> tuple[Vector, List[Vector]]:
        dy = system.rhs(time_val, state)
        jac: Matrix = system.jacobian(time_val, state)
        dtan: List[Vector] = []
        for vec in tangents:
            dtan.append([sum(jac[i][j] * vec[j] for j in range(n)) for i in range(n)])
        return dy, dtan

    k1_y, k1_q = deriv(t, y, q_cols)

    y2 = [y[i] + 0.5 * h * k1_y[i] for i in range(n)]
    q2 = [[q_cols[m][i] + 0.5 * h * k1_q[m][i] for i in range(n)] for m in range(n)]
    k2_y, k2_q = deriv(t + 0.5 * h, y2, q2)

    y3 = [y[i] + 0.5 * h * k2_y[i] for i in range(n)]
    q3 = [[q_cols[m][i] + 0.5 * h * k2_q[m][i] for i in range(n)] for m in range(n)]
    k3_y, k3_q = deriv(t + 0.5 * h, y3, q3)

    y4 = [y[i] + h * k3_y[i] for i in range(n)]
    q4 = [[q_cols[m][i] + h * k3_q[m][i] for i in range(n)] for m in range(n)]
    k4_y, k4_q = deriv(t + h, y4, q4)

    y_next = [
        y[i] + (h / 6.0) * (k1_y[i] + 2.0 * k2_y[i] + 2.0 * k3_y[i] + k4_y[i])
        for i in range(n)
    ]
    q_next = [
        [
            q_cols[m][i]
            + (h / 6.0) * (k1_q[m][i] + 2.0 * k2_q[m][i] + 2.0 * k3_q[m][i] + k4_q[m][i])
            for i in range(n)
        ]
        for m in range(n)
    ]
    return y_next, q_next


def lyapunov_spectrum(
    system: DynamicalSystem,
    y0: Sequence[float],
    t_total: float = 40.0,
    transient: float = 5.0,
    dt: float = 0.01,
    ortho_steps: int = 10,
) -> LyapunovResult:
    """Estimate the full Lyapunov exponent spectrum using Benettin's QR method."""
    y = [float(v) for v in y0]
    n = len(y)
    t = 0.0

    # Discard initial transient using RK4
    n_trans = max(0, int(round(transient / dt)))
    q_identity = [[1.0 if i == m else 0.0 for i in range(n)] for m in range(n)]
    for _ in range(n_trans):
        # State-only RK4 advance during transient
        k1 = system.rhs(t, y)
        k2 = system.rhs(t + 0.5 * dt, [y[i] + 0.5 * dt * k1[i] for i in range(n)])
        k3 = system.rhs(t + 0.5 * dt, [y[i] + 0.5 * dt * k2[i] for i in range(n)])
        k4 = system.rhs(t + dt, [y[i] + dt * k3[i] for i in range(n)])
        y = [y[i] + (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) for i in range(n)]
        t += dt

    q_cols = [col[:] for col in q_identity]
    log_sums = [0.0] * n
    elapsed = 0.0
    total_steps = max(ortho_steps, int(round(t_total / dt)))

    conv_t: Vector = []
    conv_hist: List[Vector] = []
    record_stride = max(1, (total_steps // ortho_steps) // 60)
    block_idx = 0

    for step in range(1, total_steps + 1):
        y, q_cols = _rk4_variational_step(system, t, y, q_cols, dt)
        t += dt
        elapsed += dt

        if step % ortho_steps == 0:
            q_cols, norms = modified_gram_schmidt(q_cols)
            for i in range(n):
                log_sums[i] += math.log(max(norms[i], 1e-300))
            block_idx += 1
            if block_idx % record_stride == 0 or step == total_steps:
                conv_t.append(elapsed)
                conv_hist.append([ls / elapsed for ls in log_sums])

    if elapsed <= 0.0:
        elapsed = 1.0
    exponents = sorted([ls / elapsed for ls in log_sums], reverse=True)
    d_ky = kaplan_yorke_dimension(exponents)
    ks_entropy = sum(e for e in exponents if e > 0.0)
    regime = _classify_regime(exponents)

    return LyapunovResult(
        exponents=exponents,
        convergence_t=conv_t,
        convergence_history=conv_hist,
        kaplan_yorke_dimension=d_ky,
        ks_entropy=ks_entropy,
        regime=regime,
    )
