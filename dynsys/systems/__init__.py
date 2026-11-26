"""Canonical nonlinear, chaotic, stiff, and Hamiltonian dynamical systems."""

from .canonical import (
    CustomExpressionSystem,
    DoublePendulum,
    DuffingOscillator,
    HarmonicOscillator,
    HenonHeilesSystem,
    LorenzSystem,
    RobertsonStiffSystem,
    RosslerSystem,
    SYSTEM_REGISTRY,
    VanDerPolSystem,
    create_system,
)

__all__ = [
    "LorenzSystem",
    "RosslerSystem",
    "VanDerPolSystem",
    "HenonHeilesSystem",
    "DoublePendulum",
    "DuffingOscillator",
    "RobertsonStiffSystem",
    "HarmonicOscillator",
    "CustomExpressionSystem",
    "SYSTEM_REGISTRY",
    "create_system",
]
