"""Example script showcasing dynsys integrators and chaos analysis."""

from dynsys import (
    DOPRI5,
    HenonHeilesSystem,
    LorenzSystem,
    RadauIIA5,
    VanDerPolSystem,
    Yoshida4,
    lyapunov_spectrum,
)


def main() -> None:
    lorenz = LorenzSystem(sigma=10.0, rho=28.0, beta=8.0 / 3.0)
    sol = DOPRI5(rtol=1e-7, atol=1e-9).integrate(lorenz, y0=[1.0, 1.0, 1.0], t_span=(0.0, 30.0))
    print(f"Lorenz DOPRI5: {len(sol.t)} samples, nfev={sol.nfev}, time={sol.wall_time_ms:.2f} ms")

    spec = lyapunov_spectrum(lorenz, y0=[1.0, 1.0, 1.0], t_total=30.0)
    print(f"Lyapunov exponents: {[round(v, 4) for v in spec.exponents]} | D_KY={spec.kaplan_yorke_dimension:.3f}")

    stiff_vdp = VanDerPolSystem(mu=50.0)
    sol_stiff = RadauIIA5(rtol=1e-5, atol=1e-8).integrate(stiff_vdp, y0=[2.0, 0.0], t_span=(0.0, 40.0))
    print(f"Stiff Van der Pol RadauIIA5: accepted={sol_stiff.n_accepted}, rejected={sol_stiff.n_rejected}")

    hh = HenonHeilesSystem()
    sol_symp = Yoshida4(dt=0.05).integrate(hh, y0=[0.0, 0.1, 0.4, 0.0], t_span=(0.0, 50.0))
    print(f"Hénon-Heiles Yoshida4 max energy drift: {sol_symp.max_energy_drift:.3e}")


if __name__ == "__main__":
    main()
