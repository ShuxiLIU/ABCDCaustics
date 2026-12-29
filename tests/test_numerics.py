"""Small analytical checks for the published numerical conventions."""

import importlib
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for folder in ("Fig2", "Fig4", "Fig5"):
    sys.path.insert(0, str(ROOT / folder))

forward = importlib.import_module("simulate_theoretical_caustic_intensity")
axicon = importlib.import_module("generate_burch_axicon_holograms")
inverse = importlib.import_module("self_accelerating_phase")
straight = importlib.import_module("generate_burch_straight_focus_cgh")
misalignment = importlib.import_module("generate_fig5_angle_misalignment")
core = importlib.import_module("main_lobe_metrics")


class NumericalConventions(unittest.TestCase):
    def test_forward_caustic_matches_critical_ray_mapping(self):
        theta = forward.k_r / forward.k
        phi = np.linspace(0, 2*np.pi, 180)
        for z in (90.0, 180.0, 240.0):
            a = 1 - (z-forward.l)/forward.f
            b = z - forward.l*(z-forward.l)/forward.f
            radius = theta*(z*np.cos(phi)**2 + (b/a)*np.sin(phi)**2)
            valid = radius > 0
            x, y = forward.caustic_curve(z, phi.size)
            np.testing.assert_allclose(x[valid], ((a*radius-b*theta)*np.cos(phi))[valid], atol=1e-13)
            np.testing.assert_allclose(y[valid], ((radius-z*theta)*np.sin(phi))[valid], atol=1e-13)
        self.assertEqual(forward.caustic_curve(forward.l+forward.f), (None, None))

    def test_source_ellipse_inversion(self):
        z = np.array([0.12, 0.25, 0.43])
        phi = np.array([0.3, 2.1, 4.3])
        x = inverse.P_center(z) + inverse.Bx(z)*inverse.sqrtC(z)*np.cos(phi)
        y = inverse.Q_center(z) + z*inverse.sqrtC(z)*np.sin(phi)
        found = inverse.invert_z_on_input_grid(x[None, :], y[None, :],
                                              np.linspace(0.05, 0.5, 941))
        np.testing.assert_allclose(found[0], z, atol=2e-6, rtol=0)
        self.assertGreater(inverse.verify_nonintersecting_family(
            np.linspace(0.05, 0.5, 101), np.linspace(0, 2*np.pi, 180)), 0)

    def test_fig4_standalone_grid_and_hard_aperture(self):
        axis = inverse.centered_axis(inverse.N, inverse.dx)
        np.testing.assert_allclose(axis, (np.arange(1200) - 599.5) * 8e-6, atol=1e-15)
        self.assertEqual((inverse.z_min, inverse.z_max), (0.05, 0.50))

        # Sample the same 9.6 mm window more coarsely for a small phase solve.
        with patch.multiple(inverse, N=120, dx=80e-6):
            x, y, field, _, z_map, _ = inverse.make_input_field()

        def inside_ellipse(z):
            a = inverse.Bx(z) * inverse.sqrtC(z)
            b = z * inverse.sqrtC(z)
            return ((x - inverse.P_center(z)) / a)**2 + ((y - inverse.Q_center(z)) / b)**2 <= 1

        support = inside_ellipse(0.50) & ~inside_ellipse(0.05)
        np.testing.assert_array_equal(np.isfinite(z_map), support)
        np.testing.assert_allclose(np.abs(field), support.astype(float), atol=1e-15)

    def test_phase_integration_against_known_quadratic(self):
        axis = np.linspace(-1e-3, 1e-3, 25)
        x, y = np.meshgrid(axis, axis)
        phase = 2e6*x*x + 1e6*x*y - 3e6*y*y + 100*x
        px, py = 4e6*x + 1e6*y + 100, 1e6*x - 6e6*y
        recovered, info = inverse.reconstruct_phase_poisson(
            px, py, np.ones_like(x, dtype=bool), axis[1]-axis[0])
        np.testing.assert_allclose(recovered, phase-phase[0, 0], atol=2e-11)
        self.assertLess(info["phase_difference_rms_rad"], 1e-12)

    def test_straight_reference_restores_accelerating_trajectory(self):
        saved = tuple(getattr(inverse, name) for name in ("F", "Fp", "G", "Gp"))
        with straight.zero_trajectory():
            self.assertEqual(float(inverse.F(0.3)), 0)
            self.assertEqual(float(inverse.G(0.3)), 0)
        self.assertEqual(saved, tuple(getattr(inverse, name) for name in ("F", "Fp", "G", "Gp")))
        self.assertAlmostEqual(float(inverse.F(0.3)), 0.0015)
        self.assertAlmostEqual(float(inverse.G(0.3)), 0.00045)

    def test_fresnel_propagation_conserves_power_and_reverses(self):
        rng = np.random.default_rng(7)
        field = rng.normal(size=(40, 40)) + 1j*rng.normal(size=(40, 40))
        propagated = inverse.propagate_fft_fresnel(field, 0.1, spacing=8e-6)
        self.assertAlmostEqual(float(np.sum(np.abs(propagated)**2)/np.sum(np.abs(field)**2)), 1.0, places=12)
        recovered = inverse.propagate_fft_fresnel(propagated, -0.1, spacing=8e-6)
        np.testing.assert_allclose(recovered, field, atol=5e-14)

    def test_burch_negative_order_has_positive_phase(self):
        # Integer spatial frequencies separate DC and both carrier sidebands.
        n, carrier_bin, phase_bin = 256, 40, 3
        index = np.arange(n)
        x = (index*axicon.GRATING_PERIOD*carrier_bin
             / (n*np.cos(axicon.GRATING_ANGLE)))[None, :]
        phase = (2*np.pi*phase_bin*index/n)[None, :]
        hologram = axicon.burch_hologram(np.ones_like(x), phase, x, np.zeros_like(x))
        spectrum = np.fft.fft(hologram[0])/n
        self.assertAlmostEqual(abs(spectrum[(-carrier_bin+phase_bin) % n]), 0.25, places=12)
        self.assertLess(abs(spectrum[(-carrier_bin-phase_bin) % n]), 1e-12)
        outside = axicon.burch_hologram(np.zeros_like(x), phase, x, np.zeros_like(x))
        np.testing.assert_array_equal(np.rint(255*outside), 128)

    def test_rotated_cylinder_matches_nominal_and_orthogonal_axes(self):
        axis = np.linspace(-1e-3, 1e-3, 21)
        expected = np.exp(-1j*np.pi*axis**2/(532e-9*0.1))
        for angle, reference in ((0.0, np.broadcast_to(expected[None, :], (21, 21))),
                                 (np.pi/2, np.broadcast_to(expected[:, None], (21, 21)))):
            np.testing.assert_allclose(misalignment.rotated_cylinder(axis, angle, 532e-9, 0.1),
                                       reference, atol=1e-6)

    def test_bright_core_discriminates_circular_and_elliptical_gaussians(self):
        axis = (np.arange(201)-100)*8e-6
        x, y = np.meshgrid(axis, axis)
        analyzer = core.MainLobeAnalyzer(axis)
        sigma = 80e-6
        circle = analyzer.analyze(np.exp(-(x*x+y*y)/(2*sigma*sigma)))
        ellipse = analyzer.analyze(np.exp(-(x*x/4+y*y)/(2*sigma*sigma)))
        self.assertLess(circle["main_lobe_noncircularity"], 0.003)
        self.assertGreater(ellipse["main_lobe_noncircularity"], 0.3)
        self.assertGreater(ellipse["main_lobe_radius_mm"], circle["main_lobe_radius_mm"])
        self.assertEqual(circle["main_lobe_component_count_native"], 1)


if __name__ == "__main__":
    unittest.main()
