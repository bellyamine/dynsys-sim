"""Integrated Matplotlib plotting and interactive real-time animations for dynsys."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Tuple, Union

if TYPE_CHECKING:
    from .analysis.bifurcation import BifurcationResult, PoincareResult
    from .analysis.lyapunov import LyapunovResult
    from .core import DynamicalSystem, ODESolution


def get_matplotlib() -> Tuple[Any, Any, Any]:
    """Lazily import matplotlib.pyplot, animation, and widgets."""
    try:
        plt = importlib.import_module("matplotlib.pyplot")
        animation = importlib.import_module("matplotlib.animation")
        widgets = importlib.import_module("matplotlib.widgets")
        return plt, animation, widgets
    except ImportError as exc:
        raise ImportError(
            "Matplotlib is required for plotting and animations. Install it with: pip install matplotlib"
        ) from exc


def plot_timeseries(
    sol: "ODESolution",
    show: bool = True,
    title: Optional[str] = None,
) -> Any:
    """Plot all state trajectories x_i(t) and Hamiltonian energy drift if available."""
    plt, _, _ = get_matplotlib()
    has_energy = sol.energy is not None and len(sol.energy) == len(sol.t)

    if has_energy:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    else:
        fig, ax1 = plt.subplots(1, 1, figsize=(9, 4.5))
        ax2 = None

    n_vars = len(sol.y[0]) if sol.y else 0
    labels = sol.state_labels or [f"y{i}" for i in range(n_vars)]
    for i in range(n_vars):
        lbl = labels[i] if i < len(labels) else f"y{i}"
        ax1.plot(sol.t, [row[i] for row in sol.y], lw=1.4, label=lbl)

    ax1.set_ylabel("State")
    ax1.set_title(title or f"State Evolution ({sol.method})")
    ax1.legend(loc="upper right")
    ax1.grid(alpha=0.25)

    if ax2 is not None and sol.energy is not None:
        e0 = sol.energy[0]
        ax2.plot(sol.t, [e - e0 for e in sol.energy], color="#0891B2", lw=1.3)
        ax2.set_ylabel("ΔH(t)")
        ax2.set_xlabel("Time t")
        ax2.set_title(f"Hamiltonian Energy Drift (max |ΔH| = {sol.max_energy_drift:.2e})")
        ax2.grid(alpha=0.25)
    else:
        ax1.set_xlabel("Time t")

    plt.tight_layout()
    if show:
        plt.show()
    return fig


def plot_phase(
    sol: "ODESolution",
    dims: Optional[Sequence[int]] = None,
    poincare: Optional["PoincareResult"] = None,
    show: bool = True,
    title: Optional[str] = None,
) -> Any:
    """Plot a 2D or 3D phase portrait directly from an ODESolution."""
    plt, _, _ = get_matplotlib()
    n_vars = len(sol.y[0]) if sol.y else 0
    chosen = list(dims) if dims is not None else ([0, 1, 2] if n_vars >= 3 else [0, 1])
    labels = sol.state_labels or [f"y{i}" for i in range(n_vars)]

    fig = plt.figure(figsize=(8, 6))
    if len(chosen) >= 3:
        i0, i1, i2 = chosen[0], chosen[1], chosen[2]
        ax = fig.add_subplot(111, projection="3d")
        ax.plot(
            [row[i0] for row in sol.y],
            [row[i1] for row in sol.y],
            [row[i2] for row in sol.y],
            lw=0.75,
            color="#2563EB",
            label=sol.method,
        )
        if poincare and poincare.crossings:
            ax.scatter(
                [c[i0] for c in poincare.crossings],
                [c[i1] for c in poincare.crossings],
                [c[i2] for c in poincare.crossings],
                color="#D97706",
                s=14,
                label="Poincaré",
            )
        ax.set_xlabel(labels[i0])
        ax.set_ylabel(labels[i1])
        ax.set_zlabel(labels[i2])
    else:
        i0, i1 = chosen[0], chosen[1] if len(chosen) > 1 else 0
        ax = fig.add_subplot(111)
        ax.plot(
            [row[i0] for row in sol.y],
            [row[i1] for row in sol.y],
            lw=1.2,
            color="#2563EB",
            label=sol.method,
        )
        if poincare and poincare.crossings:
            ax.scatter(
                [c[i0] for c in poincare.crossings],
                [c[i1] for c in poincare.crossings],
                color="#D97706",
                s=18,
                label="Poincaré",
            )
        ax.set_xlabel(labels[i0])
        ax.set_ylabel(labels[i1])
        ax.grid(alpha=0.25)

    ax.set_title(title or f"Phase Space ({sol.method})")
    ax.legend()
    plt.tight_layout()
    if show:
        plt.show()
    return fig


def animate_trajectory(
    sol: "ODESolution",
    dims: Optional[Sequence[int]] = None,
    interval: int = 20,
    step: int = 4,
    show: bool = True,
    title: Optional[str] = None,
) -> Any:
    """Create a live animated 2D or 3D trajectory playback from an ODESolution."""
    plt, animation, _ = get_matplotlib()
    n_vars = len(sol.y[0]) if sol.y else 0
    chosen = list(dims) if dims is not None else ([0, 1, 2] if n_vars >= 3 else [0, 1])
    labels = sol.state_labels or [f"y{i}" for i in range(n_vars)]
    is_3d = len(chosen) >= 3

    fig = plt.figure(figsize=(8.5, 6.5))
    if is_3d:
        i0, i1, i2 = chosen[0], chosen[1], chosen[2]
        xs = [r[i0] for r in sol.y]
        ys = [r[i1] for r in sol.y]
        zs = [r[i2] for r in sol.y]
        ax = fig.add_subplot(111, projection="3d")
        (line,) = ax.plot([], [], [], lw=0.85, color="#2563EB")
        (head,) = ax.plot([], [], [], "o", color="#D97706", markersize=5)
        ax.set_xlim(min(xs), max(xs))
        ax.set_ylim(min(ys), max(ys))
        ax.set_zlim(min(zs), max(zs))
        ax.set_xlabel(labels[i0])
        ax.set_ylabel(labels[i1])
        ax.set_zlabel(labels[i2])

        def update(frame_idx: int) -> Tuple[Any, ...]:
            k = min(len(xs), max(2, frame_idx * step))
            line.set_data(xs[:k], ys[:k])
            line.set_3d_properties(zs[:k])
            head.set_data([xs[k - 1]], [ys[k - 1]])
            head.set_3d_properties([zs[k - 1]])
            return line, head

    else:
        i0, i1 = chosen[0], chosen[1] if len(chosen) > 1 else 0
        xs = [r[i0] for r in sol.y]
        ys = [r[i1] for r in sol.y]
        ax = fig.add_subplot(111)
        (line,) = ax.plot([], [], lw=1.3, color="#2563EB")
        (head,) = ax.plot([], [], "o", color="#D97706", markersize=6)
        ax.set_xlim(min(xs), max(xs))
        ax.set_ylim(min(ys), max(ys))
        ax.set_xlabel(labels[i0])
        ax.set_ylabel(labels[i1])
        ax.grid(alpha=0.25)

        def update(frame_idx: int) -> Tuple[Any, ...]:
            k = min(len(xs), max(2, frame_idx * step))
            line.set_data(xs[:k], ys[:k])
            head.set_data([xs[k - 1]], [ys[k - 1]])
            return line, head

    ax.set_title(title or f"Live Trajectory Animation ({sol.method})")
    n_frames = max(2, len(sol.y) // max(1, step))
    anim = animation.FuncAnimation(
        fig, update, frames=n_frames, interval=interval, blit=False, repeat=True
    )
    fig._dynsys_anim = anim  # Keep strong reference to avoid GC in Spyder
    if show:
        plt.show()
    return anim


def animate_interactive(
    system: Union[str, "DynamicalSystem"],
    method: str = "DOPRI5",
    t_span: Tuple[float, float] = (0.0, 35.0),
    y0: Optional[Sequence[float]] = None,
    dims: Optional[Sequence[int]] = None,
    param_ranges: Optional[Dict[str, Tuple[float, float]]] = None,
    interval: int = 20,
    show: bool = True,
) -> Any:
    """Open an interactive animated window with live parameter sliders for any system."""
    from . import simulate
    from .systems import create_system

    plt, animation, widgets = get_matplotlib()

    sys_obj = create_system(system) if isinstance(system, str) else system
    init_y0 = list(y0) if y0 is not None else list(sys_obj.default_y0)
    params_init = dict(sys_obj.params)

    sol0 = simulate(
        sys_obj, method=method, params=params_init, y0=init_y0, t_span=t_span, max_points=1200
    )
    n_vars = len(sol0.y[0]) if sol0.y else 0
    chosen = list(dims) if dims is not None else ([0, 1, 2] if n_vars >= 3 else [0, 1])
    is_3d = len(chosen) >= 3
    labels = sol0.state_labels or [f"y{i}" for i in range(n_vars)]

    slider_keys = list(params_init.keys())[:3]
    fig = plt.figure(figsize=(9, 7))
    plt.subplots_adjust(bottom=0.08 + 0.055 * max(1, len(slider_keys)))

    if is_3d:
        ax = fig.add_subplot(111, projection="3d")
        (line,) = ax.plot([], [], [], lw=0.8, color="#2563EB")
        (head,) = ax.plot([], [], [], "o", color="#D97706", markersize=5)
        ax.set_xlabel(labels[chosen[0]])
        ax.set_ylabel(labels[chosen[1]])
        ax.set_zlabel(labels[chosen[2]])
    else:
        ax = fig.add_subplot(111)
        (line,) = ax.plot([], [], lw=1.3, color="#2563EB")
        (head,) = ax.plot([], [], "o", color="#D97706", markersize=6)
        ax.set_xlabel(labels[chosen[0]])
        ax.set_ylabel(labels[chosen[1]])
        ax.grid(alpha=0.25)

    ax.set_title(f"Interactive {sys_obj.name} ({method})")
    state: Dict[str, Any] = {"sol": sol0, "frame": 2}

    def _apply_bounds(s: "ODESolution") -> None:
        c0 = [r[chosen[0]] for r in s.y]
        c1 = [r[chosen[1]] for r in s.y]
        ax.set_xlim(min(c0), max(c0) if max(c0) > min(c0) else min(c0) + 1.0)
        ax.set_ylim(min(c1), max(c1) if max(c1) > min(c1) else min(c1) + 1.0)
        if is_3d:
            c2 = [r[chosen[2]] for r in s.y]
            ax.set_zlim(min(c2), max(c2) if max(c2) > min(c2) else min(c2) + 1.0)

    _apply_bounds(sol0)

    sliders: Dict[str, Any] = {}
    for idx, key in enumerate(slider_keys):
        val0 = params_init[key]
        if param_ranges and key in param_ranges:
            p_min, p_max = param_ranges[key]
        else:
            p_min = 0.2 * val0 if val0 > 0 else val0 - 2.0
            p_max = 2.0 * val0 if val0 > 0 else val0 + 2.0
            if p_min == p_max:
                p_min, p_max = -2.0, 2.0
        ax_s = plt.axes([0.18, 0.04 + idx * 0.05, 0.65, 0.03])
        sliders[key] = widgets.Slider(ax_s, key, p_min, p_max, valinit=val0)

    def _on_slider(_val: float) -> None:
        new_params = {k: sliders[k].val if k in sliders else v for k, v in params_init.items()}
        sys_obj.params.update(new_params)
        new_sol = simulate(
            sys_obj,
            method=method,
            y0=init_y0,
            t_span=t_span,
            max_points=1200,
        )
        state["sol"] = new_sol
        state["frame"] = 2
        _apply_bounds(new_sol)

    for sl in sliders.values():
        sl.on_changed(_on_slider)

    def _update(_tick: int) -> Tuple[Any, ...]:
        s = state["sol"]
        k = min(len(s.y), state["frame"] + 4)
        if k >= len(s.y):
            k = 2
        state["frame"] = k
        c0 = [r[chosen[0]] for r in s.y[:k]]
        c1 = [r[chosen[1]] for r in s.y[:k]]
        if is_3d:
            c2 = [r[chosen[2]] for r in s.y[:k]]
            line.set_data(c0, c1)
            line.set_3d_properties(c2)
            head.set_data([c0[-1]], [c1[-1]])
            head.set_3d_properties([c2[-1]])
        else:
            line.set_data(c0, c1)
            head.set_data([c0[-1]], [c1[-1]])
        return line, head

    anim = animation.FuncAnimation(fig, _update, interval=interval, blit=False, cache_frame_data=False)
    fig._dynsys_anim = anim
    fig._dynsys_sliders = sliders
    if show:
        plt.show()
    return anim


def plot_lyapunov(result: "LyapunovResult", show: bool = True) -> Any:
    """Plot Lyapunov exponent convergence history."""
    plt, _, _ = get_matplotlib()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    n_exp = len(result.exponents)
    for k in range(n_exp):
        ax.plot(
            result.convergence_t,
            [row[k] for row in result.convergence_history],
            lw=1.4,
            label=f"λ{k + 1} = {result.exponents[k]:.4f}",
        )
    ax.axhline(0.0, color="#64748B", ls="--", lw=1.0)
    ax.set_xlabel("Time t")
    ax.set_ylabel("Lyapunov Exponent")
    ax.set_title(
        f"Lyapunov Spectrum ({result.regime} | D_KY = {result.kaplan_yorke_dimension:.3f})"
    )
    ax.legend()
    ax.grid(alpha=0.25)
    plt.tight_layout()
    if show:
        plt.show()
    return fig


def plot_bifurcation(result: "BifurcationResult", show: bool = True) -> Any:
    """Plot bifurcation diagram from a BifurcationResult."""
    plt, _, _ = get_matplotlib()
    fig, ax = plt.subplots(figsize=(8.5, 5))
    xs: list[float] = []
    ys: list[float] = []
    for p_val, peaks in zip(result.param_values, result.attractor_values):
        for peak in peaks:
            xs.append(p_val)
            ys.append(peak)
    ax.scatter(xs, ys, s=3, color="#2563EB", alpha=0.7)
    ax.set_xlabel(result.param_name)
    ax.set_ylabel(f"Attractor peaks (state[{result.observable_index}])")
    ax.set_title(f"Bifurcation Diagram ({result.param_name})")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    if show:
        plt.show()
    return fig
