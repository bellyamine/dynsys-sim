"""Canonical nonlinear, chaotic, stiff, and Hamiltonian dynamical systems."""

from __future__ import annotations

import ast
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Type

from ..core import DynamicalSystem, HamiltonianSystem, Matrix, Vector


class LorenzSystem(DynamicalSystem):
    """Lorenz-63 atmospheric convection chaotic attractor."""

    name = "lorenz"
    state_labels = ["x", "y", "z"]
    default_params = {"sigma": 10.0, "rho": 28.0, "beta": 8.0 / 3.0}
    default_y0 = [1.0, 1.0, 1.0]

    def rhs(self, t: float, y: Sequence[float]) -> Vector:
        s, r, b = self.params["sigma"], self.params["rho"], self.params["beta"]
        x, yv, z = y[0], y[1], y[2]
        return [
            s * (yv - x),
            x * (r - z) - yv,
            x * yv - b * z,
        ]

    def jacobian(self, t: float, y: Sequence[float]) -> Matrix:
        s, r, b = self.params["sigma"], self.params["rho"], self.params["beta"]
        x, yv, z = y[0], y[1], y[2]
        return [
            [-s, s, 0.0],
            [r - z, -1.0, -x],
            [yv, x, -b],
        ]


class RosslerSystem(DynamicalSystem):
    """Rössler 3D continuous-time chaotic spiral attractor."""

    name = "rossler"
    state_labels = ["x", "y", "z"]
    default_params = {"a": 0.2, "b": 0.2, "c": 5.7}
    default_y0 = [0.1, 0.0, 0.0]

    def rhs(self, t: float, y: Sequence[float]) -> Vector:
        a, b, c = self.params["a"], self.params["b"], self.params["c"]
        x, yv, z = y[0], y[1], y[2]
        return [
            -yv - z,
            x + a * yv,
            b + z * (x - c),
        ]

    def jacobian(self, t: float, y: Sequence[float]) -> Matrix:
        a, c = self.params["a"], self.params["c"]
        x, z = y[0], y[2]
        return [
            [0.0, -1.0, -1.0],
            [1.0, a, 0.0],
            [z, 0.0, x - c],
        ]


class VanDerPolSystem(DynamicalSystem):
    """Van der Pol nonlinear oscillator (becomes strongly stiff for mu >= 15)."""

    name = "vanderpol"
    state_labels = ["x", "v"]
    default_params = {"mu": 12.0}
    default_y0 = [2.0, 0.0]

    def rhs(self, t: float, y: Sequence[float]) -> Vector:
        mu = self.params["mu"]
        x, v = y[0], y[1]
        return [
            v,
            mu * (1.0 - x * x) * v - x,
        ]

    def jacobian(self, t: float, y: Sequence[float]) -> Matrix:
        mu = self.params["mu"]
        x, v = y[0], y[1]
        return [
            [0.0, 1.0],
            [-2.0 * mu * x * v - 1.0, mu * (1.0 - x * x)],
        ]


class HenonHeilesSystem(HamiltonianSystem):
    """Hénon-Heiles galactic potential (separable Hamiltonian system)."""

    name = "henon_heiles"
    state_labels = ["qx", "qy", "px", "py"]
    default_params = {"lam": 1.0}
    default_y0 = [0.0, 0.1, 0.4, 0.0]
    is_separable = True

    def grad_T(self, p: Sequence[float]) -> Vector:
        return [p[0], p[1]]

    def neg_grad_V(self, q: Sequence[float]) -> Vector:
        lam = self.params["lam"]
        qx, qy = q[0], q[1]
        return [
            -qx - 2.0 * lam * qx * qy,
            -qy - lam * (qx * qx - qy * qy),
        ]

    def hamiltonian(self, y: Sequence[float]) -> float:
        lam = self.params["lam"]
        qx, qy, px, py = y[0], y[1], y[2], y[3]
        kinetic = 0.5 * (px * px + py * py)
        potential = 0.5 * (qx * qx + qy * qy) + lam * (qx * qx * qy - (qy ** 3) / 3.0)
        return kinetic + potential


class HarmonicOscillator(HamiltonianSystem):
    """Undamped 1D harmonic oscillator (analytical energy conservation benchmark)."""

    name = "harmonic"
    state_labels = ["q", "p"]
    default_params = {"omega": 2.0, "mass": 1.0}
    default_y0 = [1.0, 0.0]
    is_separable = True

    def grad_T(self, p: Sequence[float]) -> Vector:
        return [p[0] / self.params["mass"]]

    def neg_grad_V(self, q: Sequence[float]) -> Vector:
        w = self.params["omega"]
        return [-self.params["mass"] * w * w * q[0]]

    def hamiltonian(self, y: Sequence[float]) -> float:
        m = self.params["mass"]
        w = self.params["omega"]
        q, p = y[0], y[1]
        return 0.5 * (p * p) / m + 0.5 * m * w * w * q * q


class DoublePendulum(HamiltonianSystem):
    """Planar double pendulum in canonical Hamiltonian (theta1, theta2, p1, p2) form."""

    name = "double_pendulum"
    state_labels = ["theta1", "theta2", "p1", "p2"]
    default_params = {"m1": 1.0, "m2": 1.0, "l1": 1.0, "l2": 1.0, "g": 9.81}
    default_y0 = [2.1, 2.4, 0.0, 0.0]
    is_separable = False  # Kinetic energy depends on cos(theta1 - theta2); use ImplicitMidpoint/DOPRI5

    def rhs(self, t: float, y: Sequence[float]) -> Vector:
        m1 = self.params["m1"]
        m2 = self.params["m2"]
        l1 = self.params["l1"]
        l2 = self.params["l2"]
        g = self.params["g"]

        th1, th2, p1, p2 = y[0], y[1], y[2], y[3]
        delta = th1 - th2
        cos_d = math.cos(delta)
        sin_d = math.sin(delta)
        denom = m1 + m2 * sin_d * sin_d

        dth1 = (l2 * p1 - l1 * p2 * cos_d) / (l1 * l1 * l2 * denom)
        dth2 = (-m2 * l2 * p1 * cos_d + (m1 + m2) * l1 * p2) / (m2 * l1 * l2 * l2 * denom)

        c1 = (p1 * p2 * sin_d) / (l1 * l2 * denom)
        c2 = (
            (m2 * l2 * l2 * p1 * p1 + (m1 + m2) * l1 * l1 * p2 * p2 - 2.0 * m2 * l1 * l2 * p1 * p2 * cos_d)
            * math.sin(2.0 * delta)
        ) / (2.0 * l1 * l1 * l2 * l2 * denom * denom)

        dp1 = -(m1 + m2) * g * l1 * math.sin(th1) - c1 + c2
        dp2 = -m2 * g * l2 * math.sin(th2) + c1 - c2
        return [dth1, dth2, dp1, dp2]

    def hamiltonian(self, y: Sequence[float]) -> float:
        m1 = self.params["m1"]
        m2 = self.params["m2"]
        l1 = self.params["l1"]
        l2 = self.params["l2"]
        g = self.params["g"]

        th1, th2, p1, p2 = y[0], y[1], y[2], y[3]
        delta = th1 - th2
        cos_d = math.cos(delta)
        sin_d = math.sin(delta)
        denom = 2.0 * l1 * l1 * l2 * l2 * (m1 + m2 * sin_d * sin_d)
        kinetic = (
            m2 * l2 * l2 * p1 * p1
            + (m1 + m2) * l1 * l1 * p2 * p2
            - 2.0 * m2 * l1 * l2 * p1 * p2 * cos_d
        ) / denom
        potential = -(m1 + m2) * g * l1 * math.cos(th1) - m2 * g * l2 * math.cos(th2)
        return kinetic + potential


class DuffingOscillator(DynamicalSystem):
    """Periodically forced damped Duffing double-well nonlinear oscillator."""

    name = "duffing"
    state_labels = ["x", "v"]
    default_params = {"alpha": -1.0, "beta": 1.0, "delta": 0.3, "gamma": 0.5, "omega": 1.2}
    default_y0 = [1.0, 0.0]

    def rhs(self, t: float, y: Sequence[float]) -> Vector:
        alpha = self.params["alpha"]
        beta = self.params["beta"]
        delta = self.params["delta"]
        gamma = self.params["gamma"]
        omega = self.params["omega"]
        x, v = y[0], y[1]
        return [
            v,
            gamma * math.cos(omega * t) - delta * v - alpha * x - beta * (x ** 3),
        ]


class RobertsonStiffSystem(DynamicalSystem):
    """Robertson stiff chemical kinetics benchmark (eigenvalue ratio > 10^8)."""

    name = "robertson"
    state_labels = ["y1", "y2", "y3"]
    default_params = {"k1": 0.04, "k2": 1e4, "k3": 3e7}
    default_y0 = [1.0, 0.0, 0.0]

    def rhs(self, t: float, y: Sequence[float]) -> Vector:
        k1, k2, k3 = self.params["k1"], self.params["k2"], self.params["k3"]
        y1, y2, y3 = y[0], y[1], y[2]
        return [
            -k1 * y1 + k2 * y2 * y3,
            k1 * y1 - k2 * y2 * y3 - k3 * y2 * y2,
            k3 * y2 * y2,
        ]

    def jacobian(self, t: float, y: Sequence[float]) -> Matrix:
        k1, k2, k3 = self.params["k1"], self.params["k2"], self.params["k3"]
        y2, y3 = y[1], y[2]
        return [
            [-k1, k2 * y3, k2 * y2],
            [k1, -k2 * y3 - 2.0 * k3 * y2, -k2 * y2],
            [0.0, 2.0 * k3 * y2, 0.0],
        ]


_SAFE_FUNCS: Dict[str, Callable[..., float]] = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "exp": math.exp,
    "log": math.log,
    "sqrt": math.sqrt,
    "abs": abs,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "tanh": math.tanh,
}

_SAFE_CONSTS: Dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}

_ALLOWED_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.USub,
    ast.UAdd,
)


def _compile_safe_expr(expr: str, allowed_vars: set[str]) -> Callable[[Dict[str, float]], float]:
    tree = ast.parse(expr.strip(), mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise ValueError(f"Unsupported expression syntax: {type(node).__name__}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCS:
                raise ValueError("Only whitelisted math functions (sin, cos, exp, sqrt, ...) are allowed.")
            if node.keywords:
                raise ValueError("Keyword arguments are not permitted in expressions.")
        if isinstance(node, ast.Name):
            if (
                node.id not in allowed_vars
                and node.id not in _SAFE_FUNCS
                and node.id not in _SAFE_CONSTS
            ):
                raise ValueError(f"Unknown identifier '{node.id}' in ODE expression.")
    code = compile(tree, "<dynsys_expr>", "eval")

    def evaluator(env: Dict[str, float]) -> float:
        scope: Dict[str, Any] = dict(_SAFE_CONSTS)
        scope.update(_SAFE_FUNCS)
        scope.update(env)
        val = eval(code, {"__builtins__": {}}, scope)
        return float(val)

    return evaluator


class CustomExpressionSystem(DynamicalSystem):
    """Dynamical system defined by AST-validated mathematical ODE expressions."""

    name = "custom"

    def __init__(
        self,
        equations: Sequence[str],
        state_labels: Optional[Sequence[str]] = None,
        params: Optional[Dict[str, float]] = None,
    ) -> None:
        super().__init__(**(params or {}))
        n = len(equations)
        if n == 0 or n > 6:
            raise ValueError("Custom system must have between 1 and 6 state equations.")
        if state_labels is not None:
            if len(state_labels) != n:
                raise ValueError("state_labels length must match equations length.")
            self.state_labels = [str(s) for s in state_labels]
        else:
            default_names = ["x", "y", "z", "w", "u", "v"]
            self.state_labels = default_names[:n]

        allowed_vars = set(self.state_labels) | {"t"} | set(self.params.keys())
        self._compiled = [_compile_safe_expr(eq, allowed_vars) for eq in equations]
        self.default_y0 = [0.5] * n

    def rhs(self, t: float, y: Sequence[float]) -> Vector:
        env: Dict[str, float] = {"t": float(t)}
        env.update(self.params)
        for label, val in zip(self.state_labels, y):
            env[label] = float(val)
        return [fn(env) for fn in self._compiled]


SYSTEM_REGISTRY: Dict[str, Type[DynamicalSystem]] = {
    "lorenz": LorenzSystem,
    "rossler": RosslerSystem,
    "vanderpol": VanDerPolSystem,
    "henon_heiles": HenonHeilesSystem,
    "double_pendulum": DoublePendulum,
    "duffing": DuffingOscillator,
    "robertson": RobertsonStiffSystem,
    "harmonic": HarmonicOscillator,
}


def create_system(name: str, params: Optional[Dict[str, float]] = None) -> DynamicalSystem:
    key = name.strip().lower()
    if key not in SYSTEM_REGISTRY:
        raise ValueError(f"Unknown dynamical system '{name}'. Available: {sorted(SYSTEM_REGISTRY.keys())}")
    cls = SYSTEM_REGISTRY[key]
    return cls(**(params or {}))
