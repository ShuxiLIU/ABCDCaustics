"""Generate and simulate a straight focal-line Burch CGH for the Fig. 4 ABCD system.

The Fig. 4 trajectory functions are set to F(z)=G(z)=0. All other ABCD,
cone-angle, wavelength, SLM, and Burch carrier parameters are retained.
Propagation is simulated for the selected Burch first order through the same
free-space / cylindrical-lens / free-space system.
"""

from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import fft
from scipy.io import savemat

import self_accelerating_phase as theory


HERE = Path(__file__).resolve().parents[1] / "outputs" / "Fig4"
N = 1200
PIXEL_PITCH = 8e-6
WAVELENGTH = 532e-9
GRATING_PERIOD = 24e-6
GRATING_ANGLE = np.pi / 2
WINDOW_SIZE = N * PIXEL_PITCH
PROPAGATION_PAD_FACTOR = 2
Z_SCAN = np.linspace(0.10, 0.50, 9)
OUTPUT_STEM = "Fig4_straight_focus_Burch_HardCut_L24um_theta90deg_1200x1200"


def _zero(z):
    return np.zeros_like(np.asarray(z, dtype=float))


@contextmanager
def zero_trajectory():
    """Temporarily select the straight line without changing later designs."""
    names = ("F", "Fp", "G", "Gp")
    saved = {name: getattr(theory, name) for name in names}
    try:
        for name in names:
            setattr(theory, name, _zero)
        yield
    finally:
        for name, function in saved.items():
            setattr(theory, name, function)


def make_reference_phase():
    with zero_trajectory():
        axis = (np.arange(N) - (N - 1) / 2) * PIXEL_PITCH
        X, Y = np.meshgrid(axis, axis, indexing="xy")
        z_samples = np.linspace(theory.z_min, theory.z_max, theory.z_root_samples)
        z_map = theory.invert_z_on_input_grid(X, Y, z_samples)
        support = np.isfinite(z_map)
        z_valid = z_map[support]

        px = np.zeros_like(X)
        py = np.zeros_like(Y)
        px[support] = theory.k * (
            theory.F(z_valid) - theory.Ax(z_valid) * X[support]
        ) / theory.Bx(z_valid)
        py[support] = theory.k * (
            theory.G(z_valid) - Y[support]
        ) / z_valid
        phase, solver_info = theory.reconstruct_phase_poisson(
            px, py, support, PIXEL_PITCH
        )

        # Hard pupil: unit amplitude in the designed z interval and zero outside.
        theory_amplitude = support.astype(np.float32)
        return axis, X, Y, phase, z_map, support, theory_amplitude, solver_info


def fresnel_propagate_padded(
    field: np.ndarray, distance: float, freq: np.ndarray
) -> np.ndarray:
    """Paraxial transfer-function propagation on an already padded grid."""
    h1d = np.exp(-1j * np.pi * WAVELENGTH * distance * freq**2).astype(
        np.complex64
    )
    transfer = h1d[:, None] * h1d[None, :]
    spectrum = fft.fft2(field, workers=4)
    return fft.ifft2(spectrum * transfer, workers=4).astype(np.complex64)


def propagate_through_abcd(field: np.ndarray, z: float, lens_x: np.ndarray) -> np.ndarray:
    """Same Fig. 4 free-space / cylindrical-lens / free-space sequence."""
    n = field.shape[0]
    n_pad = n * PROPAGATION_PAD_FACTOR
    start = (n_pad - n) // 2
    work = np.zeros((n_pad, n_pad), dtype=np.complex64)
    work[start:start + n, start:start + n] = field
    freq = np.fft.fftfreq(n_pad, d=PIXEL_PITCH)

    if z <= theory.lens_z:
        output = fresnel_propagate_padded(work, z, freq)
    else:
        at_lens = fresnel_propagate_padded(work, theory.lens_z, freq)
        lens = np.exp(-1j * theory.k * lens_x**2 / (2.0 * theory.f)).astype(
            np.complex64
        )
        output = fresnel_propagate_padded(at_lens * lens, z - theory.lens_z, freq)
    return output[start:start + n, start:start + n]


def subpixel_peak(values: np.ndarray, axis: np.ndarray, index: int) -> float:
    """Three-point parabolic peak estimate on one coordinate axis."""
    if index <= 0 or index >= values.size - 1:
        return float(axis[index])
    ym1, y0, yp1 = np.maximum(values[index - 1:index + 2], 1e-30)
    ym1, y0, yp1 = np.log(ym1), np.log(y0), np.log(yp1)
    denom = ym1 - 2.0 * y0 + yp1
    if abs(denom) < 1e-12:
        offset = 0.0
    else:
        offset = float(np.clip(0.5 * (ym1 - yp1) / denom, -1.0, 1.0))
    step = float(axis[1] - axis[0])
    return float(axis[index] + offset * step)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase-only", action="store_true",
                        help="Export the phase and hologram without the propagation scan.")
    args = parser.parse_args()
    HERE.mkdir(parents=True, exist_ok=True)
    if not np.isclose(theory.wavelength, WAVELENGTH, rtol=0.0, atol=1e-15):
        raise ValueError("Fig. 4 wavelength and CGH wavelength do not match.")
    z_grid = np.linspace(theory.z_min, theory.z_max, 941)
    phi_grid = np.linspace(0.0, 2.0 * np.pi, 1440, endpoint=False)
    with zero_trajectory():
        nesting_step = theory.verify_nonintersecting_family(z_grid, phi_grid)

    axis, X, Y, phase, z_map, support, theory_amplitude, solver_info = (
        make_reference_phase()
    )
    # Use the same stored phase and coordinates as the experimental CGHs.
    # Quantization before encoding preserves their original gray levels.
    phase_encoded = np.mod(phase, 2.0 * np.pi).astype(np.float32).astype(np.float64)
    x_encoded = X.astype(np.float32).astype(np.float64)
    y_encoded = Y.astype(np.float32).astype(np.float64)
    carrier = (2.0 * np.pi / GRATING_PERIOD) * (
        x_encoded * np.cos(GRATING_ANGLE) + y_encoded * np.sin(GRATING_ANGLE)
    )
    cgh = 0.5 * (1.0 + theory_amplitude * np.cos(carrier - phase_encoded))
    gray = np.rint(np.clip(cgh, 0.0, 1.0) * 255.0).astype(np.uint8)

    bmp_path = HERE / f"{OUTPUT_STEM}.bmp"
    png_path = HERE / f"{OUTPUT_STEM}.png"
    mat_path = HERE / f"{OUTPUT_STEM}.mat"
    phase_path = HERE / f"{OUTPUT_STEM}_phase_data.npz"
    # Match the experimentally used display orientation. Phase data stay in
    # the unrotated design frame for the numerical propagation scripts.
    gray_display = np.rot90(gray, k=1).copy()
    Image.fromarray(gray_display, mode="L").save(bmp_path)
    Image.fromarray(gray_display, mode="L").save(png_path)
    savemat(
        mat_path,
        {
            "CGH": cgh.astype(np.float32),
            "gray_level": gray,
            "gray_level_display_rot90ccw": gray_display,
            "phase_rad": np.mod(phase, 2.0 * np.pi).astype(np.float32),
            "amplitude_encoded": theory_amplitude,
            "theory_amplitude": theory_amplitude,
            "x_m": X.astype(np.float32),
            "y_m": Y.astype(np.float32),
            "wavelength_m": np.array([[WAVELENGTH]]),
            "pixel_pitch_m": np.array([[PIXEL_PITCH]]),
            "window_size_m": np.array([[WINDOW_SIZE]]),
            "grating_period_m": np.array([[GRATING_PERIOD]]),
            "grating_angle_rad": np.array([[GRATING_ANGLE]]),
            "trajectory_F": "0",
            "trajectory_G": "0",
            "hard_cutoff_z_m": np.array([[theory.z_max]]),
            "cosine_guard_enabled": np.array([[False]]),
        },
    )
    np.savez_compressed(
        phase_path,
        x=axis.astype(np.float32),
        y=axis.astype(np.float32),
        phase_rad=np.mod(phase, 2.0 * np.pi).astype(np.float32),
        phase_support=support,
        z_map=z_map.astype(np.float32),
        theory_amplitude=theory_amplitude,
        cgh=cgh.astype(np.float32),
        gray_level=gray,
        gray_level_display_rot90ccw=gray_display,
        wavelength_m=WAVELENGTH,
        pixel_pitch_m=PIXEL_PITCH,
        window_size_m=WINDOW_SIZE,
        grating_period_m=GRATING_PERIOD,
        grating_angle_rad=GRATING_ANGLE,
        hard_cutoff_z_m=theory.z_max,
        cosine_guard_enabled=False,
        phase_difference_rms_rad=solver_info["phase_difference_rms_rad"],
    )

    print(f"Phase-difference RMS: {solver_info['phase_difference_rms_rad']:.3e} rad")
    if args.phase_only:
        print(f"CGH BMP: {bmp_path}")
        print(f"Phase data: {phase_path}")
        return

    # The selected Burch first order carries A(x,y) exp(+i*phase). Its common
    # 1/4 factor is omitted because only normalized intensity is needed.
    selected_order = (
        theory_amplitude * np.exp(1j * np.mod(phase, 2.0 * np.pi))
    ).astype(np.complex64)
    central_axis = (np.arange(N) - (N - 1) / 2) * PIXEL_PITCH
    n_pad = N * PROPAGATION_PAD_FACTOR
    lens_axis = (np.arange(n_pad) - (n_pad - 1) / 2) * PIXEL_PITCH
    lens_x, _ = np.meshgrid(lens_axis, lens_axis, indexing="xy")

    z_values = Z_SCAN
    intensities = np.empty((z_values.size, N, N), dtype=np.float32)
    peak_positions = []
    roi = np.abs(central_axis) <= 0.5e-3
    roi_indices = np.flatnonzero(roi)

    print(
        f"Simulating selected first order through f={theory.f * 1e3:g} mm, "
        f"lens distance={theory.lens_z * 1e3:g} mm; "
        f"{PROPAGATION_PAD_FACTOR}x padded Fresnel grid."
    )
    for idx, z in enumerate(z_values):
        output = propagate_through_abcd(selected_order, float(z), lens_x)
        intensity = np.abs(output)**2
        intensities[idx] = intensity.astype(np.float32)
        roi_i = intensity[np.ix_(roi_indices, roi_indices)]
        iy0, ix0 = np.unravel_index(int(np.argmax(roi_i)), roi_i.shape)
        iy, ix = roi_indices[iy0], roi_indices[ix0]
        x_peak = subpixel_peak(intensity[iy, :], central_axis, ix)
        y_peak = subpixel_peak(intensity[:, ix], central_axis, iy)
        peak_positions.append((x_peak, y_peak))

    peak_positions = np.asarray(peak_positions, dtype=float)
    radial_peak = np.hypot(peak_positions[:, 0], peak_positions[:, 1])
    center_row = int(np.argmin(np.abs(central_axis)))
    xz = intensities[:, center_row, :]
    xz_norm = xz / np.maximum(xz.max(axis=1, keepdims=True), 1e-30)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    im = axes[0].imshow(
        np.log10(xz_norm + 1e-6),
        extent=[-WINDOW_SIZE * 0.5e3, WINDOW_SIZE * 0.5e3,
                z_values[0], z_values[-1]],
        origin="lower",
        aspect="auto",
        cmap="inferno",
        vmin=-5,
        vmax=0,
    )
    axes[0].axvline(0.0, color="cyan", linestyle="--", linewidth=1.0)
    axes[0].plot(peak_positions[:, 0] * 1e3, z_values, "c+", ms=6)
    axes[0].set_title("y ≈ 0 propagation; peak positions")
    axes[0].set_xlabel("x (mm)")
    axes[0].set_ylabel("z after input plane (m)")
    fig.colorbar(im, ax=axes[0], label="log$_{10}$(I / row max)")

    for z_target in (0.10, 0.30, 0.50):
        idx = int(np.argmin(np.abs(z_values - z_target)))
        profile = intensities[idx, center_row, :] / max(
            float(intensities[idx].max()), 1e-30
        )
        axes[1].plot(
            central_axis * 1e3,
            profile,
            label=f"z={z_values[idx]:.2f} m",
        )
    axes[1].set_xlim(-1.5, 1.5)
    axes[1].set_xlabel("x at y ≈ 0 (mm)")
    axes[1].set_ylabel("normalized intensity")
    axes[1].set_title("On-axis transverse profiles")
    axes[1].legend()
    sim_fig_path = HERE / f"{OUTPUT_STEM}_propagation.png"
    fig.savefig(sim_fig_path, dpi=180)
    plt.close(fig)

    sim_data_path = HERE / f"{OUTPUT_STEM}_propagation.npz"
    np.savez_compressed(
        sim_data_path,
        z_m=z_values,
        x_m=central_axis,
        y_m=central_axis,
        intensity=intensities,
        peak_x_m=peak_positions[:, 0],
        peak_y_m=peak_positions[:, 1],
        peak_radius_m=radial_peak,
        cgh_gray=gray,
    )
    result = {
        "trajectory_F": "0",
        "trajectory_G": "0",
        "wavelength_m": WAVELENGTH,
        "focal_length_m": float(theory.f),
        "lens_distance_m": float(theory.lens_z),
        "cone_slope": float(theory.sqrtC_fixed),
        "pixel_pitch_m": PIXEL_PITCH,
        "grid_shape": [N, N],
        "window_size_m": WINDOW_SIZE,
        "burch_grating_period_m": GRATING_PERIOD,
        "burch_grating_angle_rad": GRATING_ANGLE,
        "burch_encoded_amplitude": "hard aperture: 1 in target support, 0 outside",
        "hard_cutoff_z_m": float(theory.z_max),
        "cosine_guard_enabled": False,
        "selected_order_simulation": True,
        "padding_factor": PROPAGATION_PAD_FACTOR,
        "support_nesting_min_step_m": float(nesting_step),
        "phase_solver": solver_info["solver"],
        "phase_solver_residual": float(solver_info["residual_norm"]),
        "phase_support_pixels": int(np.count_nonzero(support)),
        "max_abs_peak_x_m": float(np.max(np.abs(peak_positions[:, 0]))),
        "max_abs_peak_y_m": float(np.max(np.abs(peak_positions[:, 1]))),
        "max_peak_radius_m": float(np.max(radial_peak)),
        "z_scan_m": z_values.tolist(),
        "peak_xy_m": peak_positions.tolist(),
    }
    results_path = HERE / f"{OUTPUT_STEM}_results.json"
    results_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"Phase support pixels: {np.count_nonzero(support)}")
    print(
        f"Nesting minimum sampled support step: {nesting_step * 1e3:.6g} mm"
    )
    print(
        f"Phase Poisson solver: {solver_info['solver']}, "
        f"residual={solver_info['residual_norm']:.3e}"
    )
    print("Peak positions in +/-0.5 mm ROI (z m, x mm, y mm):")
    for z, (xp, yp) in zip(z_values, peak_positions):
        print(f"  {z:.3f}, {xp * 1e3:+.5f}, {yp * 1e3:+.5f}")
    print(f"Maximum peak radial deviation: {np.max(radial_peak) * 1e3:.5f} mm")
    print(f"CGH BMP: {bmp_path}")
    print(f"Propagation plot: {sim_fig_path}")
    print(f"Simulation data: {sim_data_path}")
    print(f"Results: {results_path}")


if __name__ == "__main__":
    main()
