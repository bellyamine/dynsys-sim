"""Core linear algebra utilities, system abstractions, and solution containers."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

Vector = List[float]
Matrix = List[List[float]]


def vec_copy(v: Sequence[float]) -> Vector:
    return [float(x) for x in v]


def vec_add(a: Sequence[float], b: Sequence[float]) -> Vector:
    return [x + y for x, y in zip(a, b)]


def vec_sub(a: Sequence[float], b: Sequence[float]) -> Vector:
    return [x - y for x, y in zip(a, b)]


def vec_scale(a: Sequence[float], s: float) -> Vector:
    return [x * s for x in a]


def vec_axpy(a: float, x: Sequence[float], y: Sequence[float]) -> Vector:
    return [a * xi + yi for xi, yi in zip(x, y)]


def vec_dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def vec_norm2(a: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in a))


def vec_rms_error(err: Sequence[float], y0: Sequence[float], y1: Sequence[float], rtol: float, atol: float) -> float:
    n = len(err)
    if n == 0:
        return 0.0
    total = 0.0
    for ei, a, b in zip(err, y0, y1):
        scale = atol + rtol * max(abs(a), abs(b))
        ratio = ei / scale if scale > 0.0 else abs(ei)
        total += ratio * ratio
    return math.sqrt(total / n)


def mat_zeros(rows: int, cols: int) -> Matrix:
    return [[0.0] * cols for _ in range(rows)]


def mat_eye(n: int) -> Matrix:
    m = mat_zeros(n, n)
    for i in range(n):
        m[i][i] = 1.0
    return m


def mat_vec_mul(a: Matrix, v: Sequence[float]) -> Vector:
    return [sum(row[j] * v[j] for j in range(len(v))) for row in a]


def solve_linear_system(a: Matrix, b: Sequence[float]) -> Vector:
    """Solve Ax = b using Gaussian elimination with scaled partial pivoting."""
    n = len(b)
    m = [row[:] + [float(b[i])] for i, row in enumerate(a)]

    for col in range(n):
        # Partial pivoting
        pivot_row = col
        max_val = abs(m[col][col])
        for row in range(col + 1, n):
            val = abs(m[row][col])
            if val > max_val:
                max_val = val
                pivot_row = row
        if max_val < 1e-15:
            # Tiny diagonal regularization for near-singular Jacobians
            m[pivot_row][col] += 1e-12
        if pivot_row != col:
            m[col], m[pivot_row] = m[pivot_row], m[col]

        diag = m[col][col]
        if abs(diag) < 1e-15:
            diag = 1e-15 if diag >= 0 else -1e-15

        inv_diag = 1.0 / diag
        for row in range(col + 1, n):
            factor = m[row][col] * inv_diag
            if factor == 0.0:
                continue
            m[row][col] = 0.0
            for k in range(col + 1, n + 1):
                m[row][k] -= factor * m[col][k]

    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = m[i][n]
        for j in range(i + 1, n):
            s -= m[i][j] * x[j]
        diag = m[i][i]
        x[i] = s / diag if abs(diag) >= 1e-15 else 0.0
    return x


def modified_gram_schmidt(columns: List[Vector]) -> Tuple[List[Vector], Vector]:
    """Orthonormalize a list of column vectors, returning (Q_cols, norms)."""
    q_cols: List[Vector] = []
    norms: Vector = []
    for col in columns:
        v = col[:]
        for q in q_cols:
            proj = vec_dot(v, q)
            v = [vi - proj * qi for vi, qi in zip(v, q)]
        nrm = vec_norm2(v)
        if nrm < 1e-15:
            nrm = 1e-15
        norms.append(nrm)
        q_cols.append([vi / nrm for vi in v])
    return q_cols, norms


def finite_difference_jacobian(
    rhs: Callable[[float, Vector], Vector],
    t: float,
    y: Sequence[float],
    f0: Optional[Vector] = None,
    eps: float = 1e-7,
) -> Matrix:
    """Compute central/forward finite-difference Jacobian df/dy at (t, y)."""
    n = len(y)
    base = f0 if f0 is not None else rhs(t, list(y))
    jac = mat_zeros(n, n)
    y_work = list(y)
    for j in range(n):
        h = eps * max(1.0, abs(y_work[j]))
        orig = y_work[j]
        y_work[j] = orig + h
        f_plus = rhs(t, y_work)
        y_work[j] = orig
        inv_h = 1.0 / h
        for i in range(n):
            jac[i][j] = (f_plus[i] - base[i]) * inv_h
    return jac


@dataclass
class ODESolution:
    """Container for numerical integration results and diagnostics."""

    t: Vector
    y: List[Vector]
    method: str
    nfev: int = 0
    njev: int = 0
    nlu: int = 0
    n_accepted: int = 0
    n_rejected: int = 0
    wall_time_ms: float = 0.0
    success: bool = True
    message: str = "Integration completed successfully."
    energy: Optional[Vector] = None
    step_sizes: Vector = field(default_factory=list)
    state_labels: List[str] = field(default_factory=list)

    @property
    def max_energy_drift(self) -> Optional[float]:
        if not self.energy or len(self.energy) < 2:
            return None
        e0 = self.energy[0]
        return max(abs(e - e0) for e in self.energy)

    def to_numpy(self) -> Tuple[object, object]:
        from .backends import solution_to_numpy

        return solution_to_numpy(self)

    def plot(self, show: bool = True, title: Optional[str] = None) -> object:
        from .viz import plot_timeseries

        return plot_timeseries(self, show=show, title=title)

    def plot_phase(
        self,
        dims: Optional[Sequence[int]] = None,
        poincare: Optional[object] = None,
        show: bool = True,
        title: Optional[str] = None,
    ) -> object:
        from .viz import plot_phase

        return plot_phase(self, dims=dims, poincare=poincare, show=show, title=title)  # type: ignore[arg-type]

    def animate(
        self,
        dims: Optional[Sequence[int]] = None,
        interval: int = 20,
        step: int = 4,
        show: bool = True,
        title: Optional[str] = None,
    ) -> object:
        from .viz import animate_trajectory

        return animate_trajectory(
            self, dims=dims, interval=interval, step=step, show=show, title=title
        )


class DynamicalSystem:
    """Base class for continuous-time dynamical systems dy/dt = f(t, y)."""

    name: str = "DynamicalSystem"
    state_labels: List[str] = []
    default_params: Dict[str, float] = {}
    default_y0: Vector = []

    def __init__(self, **params: float) -> None:
        self.params: Dict[str, float] = dict(self.default_params)
        for k, v in params.items():
            self.params[k] = float(v)

    @property
    def dim(self) -> int:
        return len(self.state_labels) if self.state_labels else len(self.default_y0)

    def rhs(self, t: float, y: Sequence[float]) -> Vector:
        raise NotImplementedError("Subclasses must implement rhs(t, y).")

    def jacobian(self, t: float, y: Sequence[float]) -> Matrix:
        return finite_difference_jacobian(self.rhs, t, y)

    def hamiltonian(self, y: Sequence[float]) -> Optional[float]:
        return None


class HamiltonianSystem(DynamicalSystem):
    """Separable or general Hamiltonian system with canonical (q, p) coordinates.

    For separable Hamiltonians H(q, p) = T(p) + V(q), subclasses should implement
    `grad_T(p)` (dq/dt) and `neg_grad_V(q)` (dp/dt = -dV/dq) so symplectic
    integrators (VelocityVerlet, Yoshida4) can operate directly.
    """

    is_separable: bool = True

    def grad_T(self, p: Sequence[float]) -> Vector:
        raise NotImplementedError

    def neg_grad_V(self, q: Sequence[float]) -> Vector:
        raise NotImplementedError

    def rhs(self, t: float, y: Sequence[float]) -> Vector:
        half = len(y) // 2
        q = y[:half]
        p = y[half:]
        dq = self.grad_T(p)
        dp = self.neg_grad_V(q)
        return list(dq) + list(dp)
