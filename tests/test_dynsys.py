"""Comprehensive unit tests for the dynsys scientific library."""

import math
import sys
import types
import unittest
from unittest.mock import patch

import dynsys as ds
from dynsys import (
    CashKarp45,
    CustomExpressionSystem,
    DOPRI5,
    DoublePendulum,
    HarmonicOscillator,
    HenonHeilesSystem,
    ImplicitMidpoint,
    LorenzSystem,
    RK4,
    RadauIIA5,
    RobertsonStiffSystem,
    RosslerSystem,
    SciPySolver,
    VanDerPolSystem,
    VelocityVerlet,
    Yoshida4,
    bifurcation_sweep,
    compare_integrators,
    kaplan_yorke_dimension,
    lyapunov_spectrum,
    poincare_section,
    simulate,
)


class TestExplicitIntegrators(unittest.TestCase):
    def test_rk4_dopri5_cashkarp_convergence_on_harmonic(self) -> None:
        sys_obj = HarmonicOscillator(omega=2.0, mass=1.0)
        y0 = [1.0, 0.0]
        tf = 2.0 * math.pi
        exact_q = math.cos(2.0 * tf)
        exact_p = -2.0 * math.sin(2.0 * tf)

        for solver in (
            RK4(dt=0.01),
            DOPRI5(rtol=1e-8, atol=1e-10),
            CashKarp45(rtol=1e-8, atol=1e-10),
        ):
            sol = solver.integrate(sys_obj, y0=y0, t_span=(0.0, tf))
            self.assertTrue(sol.success)
            q_end, p_end = sol.y[-1]
            self.assertLess(abs(q_end - exact_q), 1e-5, f"{solver.name} position error too large")
            self.assertLess(abs(p_end - exact_p), 1e-5, f"{solver.name} momentum error too large")


class TestImplicitStiffIntegrators(unittest.TestCase):
    def test_radau_solves_stiff_vanderpol(self) -> None:
        sys_obj = VanDerPolSystem(mu=50.0)
        solver = RadauIIA5(rtol=1e-5, atol=1e-7, dt_init=0.01)
        sol = solver.integrate(sys_obj, y0=[2.0, 0.0], t_span=(0.0, 20.0))
        self.assertTrue(sol.success)
        self.assertGreater(sol.njev, 0)
        self.assertLess(abs(sol.y[-1][0]), 2.5)

    def test_radau_solves_robertson_kinetics_mass_conservation(self) -> None:
        sys_obj = RobertsonStiffSystem()
        solver = RadauIIA5(rtol=1e-5, atol=1e-8, dt_init=1e-4, dt_max=10.0)
        sol = solver.integrate(sys_obj, y0=[1.0, 0.0, 0.0], t_span=(0.0, 100.0))
        self.assertTrue(sol.success)
        y1, y2, y3 = sol.y[-1]
        self.assertAlmostEqual(y1 + y2 + y3, 1.0, places=5)
        self.assertGreaterEqual(y3, 0.0)


class TestSymplecticConservation(unittest.TestCase):
    def test_yoshida4_conserves_henon_heiles_energy_better_than_rk4(self) -> None:
        sys_obj = HenonHeilesSystem(lam=1.0)
        y0 = [0.0, 0.1, 0.4, 0.0]
        dt = 0.15
        t_span = (0.0, 250.0)

        sol_rk4 = RK4(dt=dt).integrate(sys_obj, y0, t_span)
        sol_yoshida = Yoshida4(dt=dt).integrate(sys_obj, y0, t_span)
        sol_verlet = VelocityVerlet(dt=0.05).integrate(sys_obj, y0, (0.0, 60.0))

        self.assertIsNotNone(sol_yoshida.max_energy_drift)
        self.assertIsNotNone(sol_rk4.max_energy_drift)
        self.assertLess(sol_yoshida.max_energy_drift, 1e-4)
        self.assertLess(sol_yoshida.max_energy_drift, sol_rk4.max_energy_drift)
        self.assertLess(sol_verlet.max_energy_drift, 5e-3)

    def test_implicit_midpoint_preserves_double_pendulum_energy(self) -> None:
        sys_obj = DoublePendulum()
        sol = ImplicitMidpoint(dt=0.01).integrate(sys_obj, y0=[1.2, 0.8, 0.0, 0.0], t_span=(0.0, 8.0))
        self.assertTrue(sol.success)
        self.assertIsNotNone(sol.max_energy_drift)
        self.assertLess(sol.max_energy_drift, 5e-3)


class TestDynamicalAnalysis(unittest.TestCase):
    def test_lorenz_lyapunov_spectrum_is_chaotic(self) -> None:
        sys_obj = LorenzSystem(sigma=10.0, rho=28.0, beta=8.0 / 3.0)
        res = lyapunov_spectrum(sys_obj, y0=[1.0, 1.0, 1.0], t_total=25.0, transient=5.0, dt=0.01)
        self.assertEqual(len(res.exponents), 3)
        self.assertGreater(res.exponents[0], 0.5)
        self.assertLess(res.exponents[2], -10.0)
        self.assertGreater(res.kaplan_yorke_dimension, 2.0)
        self.assertLess(res.kaplan_yorke_dimension, 2.15)
        self.assertEqual(res.regime, "Chaotic Attractor")

    def test_kaplan_yorke_formula(self) -> None:
        # Known Lorenz approximate values (0.9056, 0.0, -14.5723) -> 2 + 0.9056/14.5723 ~= 2.0621
        d = kaplan_yorke_dimension([0.9056, 0.0, -14.5723])
        self.assertAlmostEqual(d, 2.06214, places=3)

    def test_poincare_section_crossings(self) -> None:
        sys_obj = RosslerSystem()
        sol = DOPRI5(rtol=1e-6, atol=1e-9).integrate(sys_obj, y0=[0.1, 0.0, 0.0], t_span=(0.0, 60.0))
        p_res = poincare_section(sol, plane_index=0, plane_value=0.0, direction=1)
        self.assertGreater(len(p_res.crossings), 4)
        for pt in p_res.crossings:
            self.assertAlmostEqual(pt[0], 0.0, places=5)

    def test_bifurcation_sweep_and_benchmark(self) -> None:
        bf = bifurcation_sweep(
            system_factory=lambda rho: LorenzSystem(rho=rho),
            param_name="rho",
            param_range=(15.0, 30.0),
            num_params=6,
            t_transient=8.0,
            t_sample=6.0,
        )
        self.assertEqual(len(bf.param_values), 6)
        self.assertEqual(len(bf.attractor_values), 6)

        entries = compare_integrators(
            HenonHeilesSystem(),
            y0=[0.0, 0.1, 0.4, 0.0],
            t_span=(0.0, 5.0),
            dt=0.02,
        )
        methods = {e.method for e in entries}
        self.assertIn("DOPRI5", methods)
        self.assertIn("Yoshida4", methods)
        self.assertIn("RadauIIA5", methods)


class TestCustomExpressionSecurity(unittest.TestCase):
    def test_custom_expression_valid_and_sandboxed(self) -> None:
        sys_obj = CustomExpressionSystem(
            equations=["y", "-omega*omega*x - 0.1*y"],
            state_labels=["x", "y"],
            params={"omega": 2.0},
        )
        sol = DOPRI5().integrate(sys_obj, y0=[1.0, 0.0], t_span=(0.0, 4.0))
        self.assertTrue(sol.success)

        with self.assertRaises(ValueError):
            CustomExpressionSystem(equations=["__import__('os').system('ls')", "0.0"])


class TestIntegratedBackendsAndHelpers(unittest.TestCase):
    def test_one_line_simulate_helper(self) -> None:
        sol_lorenz = simulate("lorenz", method="DOPRI5", t_span=(0.0, 5.0))
        self.assertTrue(sol_lorenz.success)
        self.assertGreater(len(sol_lorenz.t), 20)
        self.assertEqual(sol_lorenz.state_labels, ["x", "y", "z"])

        sol_hh = simulate("henon_heiles", method="Yoshida4", dt=0.05, t_span=(0.0, 10.0))
        self.assertTrue(sol_hh.success)
        self.assertIsNotNone(sol_hh.max_energy_drift)
        self.assertLess(sol_hh.max_energy_drift, 1e-5)

        with self.assertRaises(ValueError):
            simulate("lorenz", method="NonExistentMethod")

    def test_lazy_attribute_lookup_and_errors(self) -> None:
        with self.assertRaises(AttributeError):
            _ = ds.not_a_real_attribute

        with patch.dict(sys.modules, {"numpy": None, "scipy": None, "scipy.integrate": None, "matplotlib": None, "matplotlib.pyplot": None}):
            with self.assertRaises(ImportError):
                _ = ds.np
            with self.assertRaises(ImportError):
                _ = ds.plt
            with self.assertRaises(ImportError):
                _ = ds.scipy
            sol = simulate("lorenz", t_span=(0.0, 1.0))
            with self.assertRaises(ImportError):
                sol.to_numpy()
            with self.assertRaises(ImportError):
                sol.plot(show=False)
            with self.assertRaises(ImportError):
                SciPySolver("DOP853").integrate(LorenzSystem(), [1.0, 1.0, 1.0], (0.0, 1.0))

    def test_scipy_solver_and_to_numpy_with_mocked_backend(self) -> None:
        class _FakeArray:
            def __init__(self, data):
                self.data = data

            @property
            def shape(self):
                if self.data and isinstance(self.data[0], list):
                    return (len(self.data), len(self.data[0]))
                return (len(self.data),)

            def __getitem__(self, item):
                if isinstance(item, tuple):
                    _, col = item
                    return [row[col] for row in self.data]
                return self.data[item]

        fake_np = types.ModuleType("numpy")
        fake_np.asarray = lambda arr, dtype=float: _FakeArray(arr)  # type: ignore[attr-defined]

        fake_scipy = types.ModuleType("scipy")
        fake_sci_int = types.ModuleType("scipy.integrate")
        captured = {}

        def fake_solve_ivp(fun, t_span, y0, method, rtol, atol, max_step, jac=None):
            captured["method"] = method
            captured["has_jac"] = jac is not None
            if jac is not None:
                _ = jac(t_span[0], y0.data)
            y_init = list(y0.data)
            y_mid = [v + 0.01 * d for v, d in zip(y_init, fun(t_span[0], y_init))]
            y_end = [v + 0.02 * d for v, d in zip(y_mid, fun(t_span[1], y_mid))]
            cols = [
                [y_init[i], y_mid[i], y_end[i]]
                for i in range(len(y_init))
            ]
            return types.SimpleNamespace(
                t=[t_span[0], 0.5 * (t_span[0] + t_span[1]), t_span[1]],
                y=_FakeArray(cols),
                nfev=12,
                njev=2 if jac is not None else 0,
                nlu=1 if jac is not None else 0,
                success=True,
                message="Fake SciPy solver finished.",
            )

        fake_sci_int.solve_ivp = fake_solve_ivp  # type: ignore[attr-defined]
        fake_scipy.integrate = fake_sci_int  # type: ignore[attr-defined]

        with patch.dict(sys.modules, {"numpy": fake_np, "scipy": fake_scipy, "scipy.integrate": fake_sci_int}):
            sol = simulate("henon_heiles", method="SciPy:Radau", t_span=(0.0, 1.0))
            self.assertTrue(sol.success)
            self.assertEqual(sol.method, "SciPy:Radau")
            self.assertTrue(captured["has_jac"])
            self.assertEqual(captured["method"], "Radau")
            self.assertIsNotNone(sol.energy)
            self.assertEqual(len(sol.t), 3)
            t_arr, y_arr = sol.to_numpy()
            self.assertEqual(len(t_arr.data), 3)
            self.assertEqual(len(y_arr.data), 3)


if __name__ == "__main__":
    unittest.main()

