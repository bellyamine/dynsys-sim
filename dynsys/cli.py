"""JSON CLI entrypoint for executing dynsys simulations and analyses."""

from __future__ import annotations

import json
import math
import sys
from typing import Any, Dict, List

from .analysis import (
    bifurcation_sweep,
    compare_integrators,
    lyapunov_spectrum,
    poincare_section,
)
from .core import DynamicalSystem, HamiltonianSystem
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
from .systems import CustomExpressionSystem, create_system


def _clean_float(val: float | None) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return val


def _build_system(payload: Dict[str, Any]) -> DynamicalSystem:
    sys_name = str(payload.get("system", "lorenz"))
    params = payload.get("params") or {}
    if sys_name == "custom":
        equations = payload.get("equations") or ["y", "-x - 0.15*y"]
        labels = payload.get("state_labels") or ["x", "y"]
        return CustomExpressionSystem(equations=equations, state_labels=labels, params=params)
    return create_system(sys_name, params=params)


def _build_integrator(name: str, payload: Dict[str, Any], system: DynamicalSystem) -> Integrator:
    dt = float(payload.get("dt", 0.01))
    rtol = float(payload.get("rtol", 1e-6))
    atol = float(payload.get("atol", 1e-9))

    if name == "RK4":
        return RK4(dt=dt)
    if name == "DOPRI5":
        return DOPRI5(rtol=rtol, atol=atol, dt_init=dt)
    if name == "CashKarp45":
        return CashKarp45(rtol=rtol, atol=atol, dt_init=dt)
    if name == "ImplicitMidpoint":
        return ImplicitMidpoint(dt=dt)
    if name == "RadauIIA5":
        return RadauIIA5(rtol=rtol, atol=atol, dt_init=dt)
    if name == "VelocityVerlet":
        if not isinstance(system, HamiltonianSystem) or not system.is_separable:
            raise ValueError(f"{name} requires a separable Hamiltonian system (Hénon-Heiles or Harmonic).")
        return VelocityVerlet(dt=dt)
    if name == "Yoshida4":
        if not isinstance(system, HamiltonianSystem) or not system.is_separable:
            raise ValueError(f"{name} requires a separable Hamiltonian system (Hénon-Heiles or Harmonic).")
        return Yoshida4(dt=dt)
    raise ValueError(f"Unknown integrator '{name}'.")


def handle_simulate(payload: Dict[str, Any]) -> Dict[str, Any]:
    system = _build_system(payload)
    y0 = payload.get("y0") or system.default_y0
    t_end = float(payload.get("t_end", 30.0))
    t_start = float(payload.get("t_start", 0.0))
    method = str(payload.get("method", "DOPRI5"))
    max_points = int(payload.get("max_points", 2400))

    solver = _build_integrator(method, payload, system)
    sol = solver.integrate(system, y0=y0, t_span=(t_start, t_end), max_points=max_points)

    poincare_cfg = payload.get("poincare")
    poincare_data = None
    if poincare_cfg and sol.success and sol.y:
        p_res = poincare_section(
            sol,
            plane_index=int(poincare_cfg.get("plane_index", 0)),
            plane_value=float(poincare_cfg.get("plane_value", 0.0)),
            direction=int(poincare_cfg.get("direction", 1)),
        )
        poincare_data = {
            "plane_index": p_res.plane_index,
            "plane_value": p_res.plane_value,
            "crossing_times": p_res.crossing_times[:500],
            "crossings": p_res.crossings[:500],
        }

    return {
        "ok": True,
        "system": system.name,
        "state_labels": sol.state_labels,
        "method": sol.method,
        "success": sol.success,
        "message": sol.message,
        "t": sol.t,
        "y": sol.y,
        "energy": sol.energy,
        "max_energy_drift": _clean_float(sol.max_energy_drift),
        "nfev": sol.nfev,
        "njev": sol.njev,
        "nlu": sol.nlu,
        "n_accepted": sol.n_accepted,
        "n_rejected": sol.n_rejected,
        "wall_time_ms": round(sol.wall_time_ms, 3),
        "step_sizes": sol.step_sizes[:600],
        "poincare": poincare_data,
    }


def handle_lyapunov(payload: Dict[str, Any]) -> Dict[str, Any]:
    system = _build_system(payload)
    y0 = payload.get("y0") or system.default_y0
    t_total = float(payload.get("t_total", 30.0))
    transient = float(payload.get("transient", 5.0))
    dt = float(payload.get("dt", 0.01))
    ortho_steps = int(payload.get("ortho_steps", 10))

    res = lyapunov_spectrum(
        system,
        y0=y0,
        t_total=t_total,
        transient=transient,
        dt=dt,
        ortho_steps=ortho_steps,
    )
    return {
        "ok": True,
        "system": system.name,
        "exponents": [round(x, 6) for x in res.exponents],
        "kaplan_yorke_dimension": round(res.kaplan_yorke_dimension, 5),
        "ks_entropy": round(res.ks_entropy, 6),
        "regime": res.regime,
        "convergence_t": res.convergence_t,
        "convergence_history": res.convergence_history,
    }


def handle_bifurcation(payload: Dict[str, Any]) -> Dict[str, Any]:
    sys_name = str(payload.get("system", "lorenz"))
    base_params = dict(payload.get("params") or {})
    param_name = str(payload.get("param_name", "rho"))
    p_min = float(payload.get("param_min", 10.0))
    p_max = float(payload.get("param_max", 45.0))
    num_params = min(90, max(10, int(payload.get("num_params", 55))))
    observable_index = int(payload.get("observable_index", 2))
    t_transient = float(payload.get("t_transient", 20.0))
    t_sample = float(payload.get("t_sample", 15.0))

    template_sys = create_system(sys_name, base_params)
    y0: List[float] = list(payload.get("y0") or template_sys.default_y0)

    def factory(val: float) -> DynamicalSystem:
        p = dict(base_params)
        p[param_name] = val
        return create_system(sys_name, p)

    res = bifurcation_sweep(
        system_factory=factory,
        param_name=param_name,
        param_range=(p_min, p_max),
        num_params=num_params,
        y0=y0,
        observable_index=observable_index,
        t_transient=t_transient,
        t_sample=t_sample,
    )
    return {
        "ok": True,
        "system": sys_name,
        "param_name": res.param_name,
        "observable_index": res.observable_index,
        "param_values": res.param_values,
        "attractor_values": res.attractor_values,
    }


def handle_benchmark(payload: Dict[str, Any]) -> Dict[str, Any]:
    system = _build_system(payload)
    y0 = payload.get("y0") or system.default_y0
    t_end = float(payload.get("t_end", 15.0))
    dt = float(payload.get("dt", 0.02))
    rtol = float(payload.get("rtol", 1e-6))
    atol = float(payload.get("atol", 1e-9))

    entries = compare_integrators(
        system=system,
        y0=y0,
        t_span=(0.0, t_end),
        dt=dt,
        rtol=rtol,
        atol=atol,
    )
    return {
        "ok": True,
        "system": system.name,
        "t_end": t_end,
        "dt": dt,
        "entries": [
            {
                "method": e.method,
                "order": e.order,
                "is_adaptive": e.is_adaptive,
                "is_implicit": e.is_implicit,
                "is_symplectic": e.is_symplectic,
                "nfev": e.nfev,
                "njev": e.njev,
                "n_accepted": e.n_accepted,
                "n_rejected": e.n_rejected,
                "wall_time_ms": round(e.wall_time_ms, 3),
                "final_l2_error": _clean_float(e.final_l2_error),
                "max_energy_drift": _clean_float(e.max_energy_drift),
                "success": e.success,
            }
            for e in entries
        ],
    }


def main() -> int:
    raw = sys.stdin.read()
    if not raw.strip():
        print(json.dumps({"ok": False, "error": "Empty stdin JSON payload."}))
        return 1

    try:
        payload = json.loads(raw)
        action = str(payload.get("action", "simulate"))
        if action == "simulate":
            out = handle_simulate(payload)
        elif action == "lyapunov":
            out = handle_lyapunov(payload)
        elif action == "bifurcation":
            out = handle_bifurcation(payload)
        elif action == "benchmark":
            out = handle_benchmark(payload)
        else:
            out = {"ok": False, "error": f"Unknown action '{action}'."}
        print(json.dumps(out))
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
