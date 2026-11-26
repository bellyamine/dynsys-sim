"""Dynamical analysis tools: Lyapunov spectra, Poincaré maps, bifurcations, and benchmarks."""

from .benchmark import BenchmarkEntry, compare_integrators
from .bifurcation import BifurcationResult, PoincareResult, bifurcation_sweep, poincare_section
from .lyapunov import LyapunovResult, kaplan_yorke_dimension, lyapunov_spectrum

__all__ = [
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
