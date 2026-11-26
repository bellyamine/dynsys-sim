# DynSys (`dynsys-sim`)

A zero-dependency pure-Python scientific library for simulating, benchmarking, and analyzing continuous-time dynamical systems, stiff differential equations, and Hamiltonian mechanics.

## Implemented Numerical Methods

### Explicit Runge-Kutta
- **`DOPRI5`**: Dormand–Prince 5(4) adaptive method with FSAL (First Same As Last) optimization and PI step-size control.
- **`CashKarp45`**: Cash–Karp 5(4) embedded Runge–Kutta adaptive solver.
- **`RK4`**: Classical 4th-order fixed-step Runge–Kutta integrator.

### Implicit & Stiff Solvers
- **`RadauIIA5`**: 3-stage, 5th-order L-stable implicit Runge–Kutta solver with coupled $3n \times 3n$ Newton–Raphson iteration and adaptive error control, suited for stiff relaxation oscillators and chemical kinetics.
- **`ImplicitMidpoint`**: 1-stage, 2nd-order Gauss–Legendre implicit method (A-stable, symmetric, and symplectic).

### Symplectic Geometric Integrators
- **`VelocityVerlet`**: 2nd-order symplectic Störmer–Verlet method for separable Hamiltonian systems $H(q, p) = T(p) + V(q)$.
- **`Yoshida4`**: 4th-order triple-composition symplectic integrator preserving phase-space volume and bounding long-horizon Hamiltonian energy drift.

### Dynamical Analysis
- **`lyapunov_spectrum`**: Benettin tangent-space variational integration with Modified Gram–Schmidt QR re-orthonormalization, Kaplan–Yorke dimension $D_{KY}$, and Kolmogorov–Sinai entropy.
- **`poincare_section`**: Linearly interpolated hyperplane crossing extraction.
- **`bifurcation_sweep`**: Multi-parameter equilibrium/attractor sweep after transient decay.

## Quickstart

```python
from dynsys import LorenzSystem, DOPRI5, lyapunov_spectrum

system = LorenzSystem(sigma=10.0, rho=28.0, beta=8.0 / 3.0)
solver = DOPRI5(rtol=1e-7, atol=1e-9)
sol = solver.integrate(system, y0=[1.0, 1.0, 1.0], t_span=(0.0, 40.0))

spectrum = lyapunov_spectrum(system, y0=[1.0, 1.0, 1.0], t_total=50.0)
print("Lyapunov exponents:", spectrum.exponents)
print("Kaplan-Yorke dimension:", spectrum.kaplan_yorke_dimension)
```

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```
