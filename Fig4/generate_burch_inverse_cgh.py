"""Recompute and encode the Fig. 4 inverse-designed phase on a larger SLM.

The theoretical mapping and phase reconstruction are reused from
self_accelerating_phase.py, evaluated on a 1200 x 1200 grid at 8 um pitch.
This expands the input window to 9.6 mm so the target ellipse is not cut.
The phase support is truncated at z_max. The Burch amplitude is 1 inside
that support and 0 outside, with a hard edge and no guard-band taper.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.io import savemat

import self_accelerating_phase as theory


HERE = Path(__file__).resolve().parents[1] / "outputs" / "Fig4"

# SLM sampling and carrier parameters for the inverse-designed examples.
N = 1200
PIXEL_PITCH = 8e-6
WAVELENGTH = 532e-9
GRATING_PERIOD = 24e-6
GRATING_ANGLE = np.pi / 2
WINDOW_SIZE = N * PIXEL_PITCH

OUTPUT_STEM = "Fig4_inverse_Burch_HardCut_L24um_theta90deg_1200x1200"


def compute_extended_input_phase():
    """Evaluate the Fig. 4 ray-to-input map and phase on the expanded grid."""
    if not np.isclose(theory.wavelength, WAVELENGTH, rtol=0.0, atol=1e-15):
        raise ValueError("The Fig. 4 wavelength does not match the Burch setup.")

    # Pixel centers are symmetric about zero; the 1200 pixels occupy physical
    # boundaries at +/-4.8 mm.
    axis = (np.arange(N) - (N - 1) / 2) * PIXEL_PITCH
    X, Y = np.meshgrid(axis, axis, indexing="xy")
    z_samples = np.linspace(theory.z_min, theory.z_max,
                            theory.z_root_samples)
    z_map = theory.invert_z_on_input_grid(X, Y, z_samples)
    aperture = np.isfinite(z_map)
    z_valid = z_map[aperture]

    print(
        f"Rebuilding Fig. 4 phase on {N} x {N} grid "
        f"({WINDOW_SIZE * 1e3:g} mm window); "
        f"{np.count_nonzero(aperture)} phase-support pixels."
    )
    # Inverse ray mapping: grad(Phi) = k B^{-1}(r_target - A r0).
    px = np.zeros_like(X)
    py = np.zeros_like(Y)
    px[aperture] = theory.k * (
        theory.F(z_valid) - theory.Ax(z_valid) * X[aperture]
    ) / theory.Bx(z_valid)
    py[aperture] = theory.k * (theory.G(z_valid) - Y[aperture]) / z_valid
    phase, phase_info = theory.reconstruct_phase_poisson(
        px, py, aperture, PIXEL_PITCH
    )

    theory_amplitude = aperture.astype(np.float32)
    return phase, X, Y, z_map, theory_amplitude, aperture, phase_info


def main() -> None:
    HERE.mkdir(parents=True, exist_ok=True)
    phase, x, y, z_map, theory_amplitude, aperture, phase_info = (
        compute_extended_input_phase()
    )
    # Use the same stored phase and coordinates as the experimental CGHs.
    # Quantization before encoding preserves their original gray levels.
    phase_encoded = np.mod(phase, 2.0 * np.pi).astype(np.float32).astype(np.float64)
    x_encoded = x.astype(np.float32).astype(np.float64)
    y_encoded = y.astype(np.float32).astype(np.float64)
    carrier = (2.0 * np.pi / GRATING_PERIOD) * (
        x_encoded * np.cos(GRATING_ANGLE) + y_encoded * np.sin(GRATING_ANGLE)
    )

    # Burch Eq. (9): CGH = 1/2 * [1 + A cos(carrier - phase)].
    cgh = 0.5 * (1.0 + theory_amplitude * np.cos(carrier - phase_encoded))
    gray = np.rint(np.clip(cgh, 0.0, 1.0) * 255.0).astype(np.uint8)

    bmp_path = HERE / f"{OUTPUT_STEM}.bmp"
    png_path = HERE / f"{OUTPUT_STEM}.png"
    mat_path = HERE / f"{OUTPUT_STEM}.mat"
    data_path = HERE / f"{OUTPUT_STEM}_phase_data.npz"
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
            "x_m": x.astype(np.float32),
            "y_m": y.astype(np.float32),
            "slm_pixel_pitch_m": np.array([[PIXEL_PITCH]]),
            "wavelength_m": np.array([[WAVELENGTH]]),
            "burch_grating_period_m": np.array([[GRATING_PERIOD]]),
            "burch_grating_angle_rad": np.array([[GRATING_ANGLE]]),
            "slm_window_size_m": np.array([[WINDOW_SIZE]]),
            "hard_cutoff_z_m": np.array([[theory.z_max]]),
        },
    )
    np.savez_compressed(
        data_path,
        x=x[0, :].astype(np.float32),
        y=y[:, 0].astype(np.float32),
        phase_rad=np.mod(phase, 2.0 * np.pi).astype(np.float32),
        theory_amplitude=theory_amplitude,
        phase_support=aperture,
        z_map=z_map.astype(np.float32),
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
        phase_difference_rms_rad=phase_info["phase_difference_rms_rad"],
    )

    fig, axes = plt.subplots(1, 2, figsize=(10, 5), constrained_layout=True)
    phase_plot = axes[0].imshow(
        np.mod(phase, 2.0 * np.pi),
        cmap="twilight",
        vmin=0.0,
        vmax=2.0 * np.pi,
        extent=[-WINDOW_SIZE * 0.5e3, WINDOW_SIZE * 0.5e3,
                -WINDOW_SIZE * 0.5e3, WINDOW_SIZE * 0.5e3],
        origin="lower",
    )
    axes[0].set_title("Fig. 4 phase, recomputed on expanded window")
    axes[0].set_xlabel("x (mm)")
    axes[0].set_ylabel("y (mm)")
    fig.colorbar(phase_plot, ax=axes[0], label="phase (rad)")
    axes[1].imshow(gray, cmap="gray", vmin=0, vmax=255, origin="lower")
    axes[1].set_title("8-bit Burch CGH with hard aperture")
    axes[1].set_xlabel("SLM pixel x")
    axes[1].set_ylabel("SLM pixel y")
    fig_path = HERE / f"{OUTPUT_STEM}_diagnostic.png"
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)

    support_y, support_x = np.nonzero(aperture)
    support_extent = (
        float(x[0, support_x.min()] * 1e3), float(x[0, support_x.max()] * 1e3),
        float(y[support_y.min(), 0] * 1e3), float(y[support_y.max(), 0] * 1e3),
    )
    print(f"Source theory: {Path(__file__).with_name('self_accelerating_phase.py')}")
    print(
        f"SLM: {N} x {N}, pitch={PIXEL_PITCH * 1e6:g} um, "
        f"pixel centers +/-{(N - 1) * PIXEL_PITCH * 0.5e3:.3f} mm "
        f"(window edges +/-{WINDOW_SIZE * 0.5e3:.3f} mm)"
    )
    print(
        f"Burch carrier: period={GRATING_PERIOD * 1e6:g} um, "
        f"angle={np.rad2deg(GRATING_ANGLE):g} deg"
    )
    print(
        "Recomputed phase support x/y extent (mm): "
        f"[{support_extent[0]:.3f}, {support_extent[1]:.3f}] x "
        f"[{support_extent[2]:.3f}, {support_extent[3]:.3f}]"
    )
    print(
        f"Theory phase solver: {phase_info['solver']}, "
        f"residual={phase_info['residual_norm']:.3e}; "
        f"phase-difference RMS={phase_info['phase_difference_rms_rad']:.3e} rad; "
        f"Burch A=1 for z in [{theory.z_min:g}, {theory.z_max:g}] m, "
        "hard 0 outside; no cosine guard."
    )
    print(f"CGH range: [{cgh.min():.6f}, {cgh.max():.6f}], gray range [{gray.min()}, {gray.max()}]")
    print(f"BMP: {bmp_path}")
    print(f"PNG: {png_path}")
    print(f"MAT: {mat_path}")
    print(f"Phase data: {data_path}")
    print(f"Diagnostic: {fig_path}")


if __name__ == "__main__":
    main()
