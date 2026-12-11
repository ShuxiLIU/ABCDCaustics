"""Create Burch amplitude holograms for an axicon field.

Encoding uses H = [1 + A*cos(carrier - phase)]/2. The negative carrier
order carries the desired exp(+i*phase) field.
The compensated version assumes a centered Gaussian input and a soft circular
flat-top target on the modulator plane; its waist/aperture are adjustable below.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.io import savemat


# SLM sampling and radial wavevector for the forward axicon example.
N = 1000
PIXEL_PITCH = 8e-6
WAVELENGTH = 532e-9
KR_OVER_K = 0.008

# Burch carrier parameters for the amplitude-hologram examples.
GRATING_PERIOD = 32e-6
GRATING_ANGLE = np.pi / 4

# The real SLM-plane amplitude profile was not measured. These are an
# additional apodization choice for the compensated trial, not limits on the
# 1000 x 1000 computational grid. The target field is flat to FLAT_TOP_RADIUS,
# cosine-tapered to zero at APERTURE_RADIUS, and zero beyond that radius.
ASSUMED_GAUSSIAN_WAIST = 6.0e-3  # 1/e^2 intensity radius
FLAT_TOP_RADIUS = 2.85e-3
APERTURE_RADIUS = 3.8e-3
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "Fig2"


def compensated_amplitude(radius: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the Burch amplitude mask and resulting soft flat-top field."""
    gaussian = np.exp(-radius**2 / ASSUMED_GAUSSIAN_WAIST**2)
    taper = np.zeros_like(radius, dtype=np.float64)
    flat = radius <= FLAT_TOP_RADIUS
    edge = (radius > FLAT_TOP_RADIUS) & (radius < APERTURE_RADIUS)
    taper[flat] = 1.0
    taper[edge] = 0.5 * (
        1.0 + np.cos(
            np.pi * (radius[edge] - FLAT_TOP_RADIUS)
            / (APERTURE_RADIUS - FLAT_TOP_RADIUS)
        )
    )

    # Scale the target so that its amplitude never exceeds the Gaussian input.
    target_field_amplitude = np.exp(
        -APERTURE_RADIUS**2 / ASSUMED_GAUSSIAN_WAIST**2
    ) * taper
    burch_amplitude = np.divide(
        target_field_amplitude,
        gaussian,
        out=np.zeros_like(gaussian),
        where=gaussian > 1e-12,
    )
    peak = float(np.max(burch_amplitude))
    if peak > 0:
        burch_amplitude /= peak
        target_field_amplitude /= peak
    return burch_amplitude, gaussian * burch_amplitude


def burch_hologram(amplitude: np.ndarray,
                   encoding_phase: np.ndarray,
                   x: np.ndarray,
                   y: np.ndarray) -> np.ndarray:
    carrier = (2 * np.pi / GRATING_PERIOD) * (
        x * np.cos(GRATING_ANGLE) + y * np.sin(GRATING_ANGLE)
    )
    # Burch amplitude encoding:
    # CGH = 1/2 * {1 + A cos(carrier - phase)}.
    return 0.5 * (1.0 + amplitude * np.cos(carrier - encoding_phase))


def measure_selected_order(field_amplitude: np.ndarray,
                          desired_phase: np.ndarray,
                          x: np.ndarray,
                          y: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    """Ideal selected-order Fourier-plane prediction for comparison only."""
    # The paper's Burch formula places the field into the two first orders.
    # This predicts the selected order, excluding the DC and opposite order.
    carrier_x = np.cos(GRATING_ANGLE) / GRATING_PERIOD
    carrier_y = np.sin(GRATING_ANGLE) / GRATING_PERIOD
    carrier_phase = 2 * np.pi * (carrier_x * x + carrier_y * y)
    # With cos(carrier - phase), the negative-carrier Fourier term carries
    # exp(+i*phase), matching the exp(+i*phase) convention.
    selected_field = field_amplitude * np.exp(
        1j * (desired_phase - carrier_phase)
    )
    spectrum = np.fft.fftshift(np.fft.fft2(selected_field, norm="ortho"))
    intensity = np.abs(spectrum) ** 2

    fx = np.fft.fftshift(np.fft.fftfreq(N, d=PIXEL_PITCH))
    FX, FY = np.meshgrid(fx, fx)
    ring_radius = KR_OVER_K / WAVELENGTH
    radial_distance = np.hypot(FX + carrier_x, FY + carrier_y)
    # A half-width of 0.5 cycles/mm includes the sampled spectral ring.
    band = np.abs(radial_distance - ring_radius) <= 0.5e3
    inner = radial_distance < ring_radius - 0.5e3
    ring_power = float(np.sum(intensity[band]))
    total_power = float(np.sum(intensity))
    sector = np.floor(
        (np.arctan2(FY + carrier_y, FX + carrier_x) + np.pi)
        * 72 / (2 * np.pi)
    ).astype(int) % 72
    sectors = np.array([
        np.sum(intensity[band & (sector == index)]) for index in range(72)
    ])
    metrics = {
        "annulus_angular_sector_CV": float(np.std(sectors) / np.mean(sectors)),
        "annulus_power_fraction_in_band": ring_power / total_power,
        "inner_region_to_annulus_power": float(np.sum(intensity[inner]) / ring_power),
    }
    return intensity, metrics


def save_candidate(name: str,
                   amplitude: np.ndarray,
                   encoding_phase: np.ndarray,
                   desired_phase: np.ndarray,
                   x: np.ndarray,
                   y: np.ndarray,
                   field_amplitude: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    intensity, metrics = measure_selected_order(field_amplitude, desired_phase, x, y)
    cgh = burch_hologram(amplitude, encoding_phase, x, y)
    gray = np.rint(np.clip(cgh, 0.0, 1.0) * 255).astype(np.uint8)
    stem = OUTPUT_DIR / name
    Image.fromarray(gray, mode="L").save(stem.with_suffix(".bmp"))
    Image.fromarray(gray, mode="L").save(stem.with_suffix(".png"))
    savemat(
        stem.with_suffix(".mat"),
        {
            "CGH": cgh.astype(np.float32),
            "amplitude_mask": amplitude.astype(np.float32),
            "burch_phase_rad": np.mod(encoding_phase, 2 * np.pi).astype(np.float32),
            "desired_axicon_phase_rad": np.mod(desired_phase, 2 * np.pi).astype(np.float32),
            "predicted_selected_order_amplitude": field_amplitude.astype(np.float32),
            "predicted_metrics": metrics,
            "slm_pixel_pitch_m": np.array([[PIXEL_PITCH]]),
            "wavelength_m": np.array([[WAVELENGTH]]),
            "kr_over_k": np.array([[KR_OVER_K]]),
            "burch_grating_period_m": np.array([[GRATING_PERIOD]]),
            "burch_grating_angle_rad": np.array([[GRATING_ANGLE]]),
            "burch_grating_angle_deg": np.array([[45.0]]),
        },
    )
    return intensity, metrics


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # Pixel centers span +/-3.996 mm on each axis. The square's corner radius
    # is about 5.651 mm; the axicon phase is evaluated at every pixel radius.
    # The separate compensated amplitude mask, when used, zeros the selected
    # first-order field only outside APERTURE_RADIUS.
    coordinate = (np.arange(N) - (N - 1) / 2) * PIXEL_PITCH
    x, y = np.meshgrid(coordinate, coordinate)
    radius = np.hypot(x, y)
    k = 2 * np.pi / WAVELENGTH
    axicon_phase = -KR_OVER_K * k * radius
    # Pass the desired field phase
    # directly as phi in cos(carrier - phi). The opposite carrier side then
    # carries exp(+i*axicon_phase) under the standard Fourier convention.
    burch_phase = axicon_phase
    carrier_phase = (2 * np.pi / GRATING_PERIOD) * (
        x * np.cos(GRATING_ANGLE) + y * np.sin(GRATING_ANGLE)
    )

    gaussian = np.exp(-radius**2 / ASSUMED_GAUSSIAN_WAIST**2)
    unit_amplitude = np.ones_like(radius)
    compensated, compensated_field = compensated_amplitude(radius)

    candidates = [
        (
            "Fig2_axicon_Burch_A1_w6mm_L32um_1000x1000",
            unit_amplitude,
            gaussian,
            "A=1 reference",
        ),
        (
            "Fig2_axicon_Burch_GaussianComp_w6mm_L32um_1000x1000",
            compensated,
            compensated_field,
            "Gaussian compensated",
        ),
    ]

    diagnostics = []
    for name, burch_amplitude, field_amplitude, label in candidates:
        print(f"Generating {label}: {name}")
        _, metrics = save_candidate(
            name, burch_amplitude, burch_phase, axicon_phase,
            x, y, field_amplitude
        )
        diagnostics.append((label, field_amplitude, metrics))
        print(f"  predicted ideal selected-order metrics: {metrics}")

    fx = np.fft.fftshift(np.fft.fftfreq(N, d=PIXEL_PITCH)) * 1e-3
    carrier_x = -np.cos(GRATING_ANGLE) / GRATING_PERIOD * 1e-3
    carrier_y = -np.sin(GRATING_ANGLE) / GRATING_PERIOD * 1e-3
    ring_radius = KR_OVER_K / WAVELENGTH * 1e-3
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), constrained_layout=True)
    extent = [fx[0], fx[-1], fx[0], fx[-1]]
    for ax, (label, field_amplitude, metrics) in zip(axes, diagnostics):
        field = field_amplitude * np.exp(1j * (axicon_phase - carrier_phase))
        intensity = np.abs(np.fft.fftshift(np.fft.fft2(field, norm="ortho"))) ** 2
        display = np.log10(intensity / max(float(intensity.max()), 1e-30) + 1e-8)
        ax.imshow(display, origin="lower", extent=extent, cmap="inferno",
                  vmin=-6, vmax=0)
        ax.set_xlim(carrier_x - 25, carrier_x + 25)
        ax.set_ylim(carrier_y - 25, carrier_y + 25)
        ax.set_aspect("equal")
        ax.set_title(
            f"{label}\n"
            f"sector CV={metrics['annulus_angular_sector_CV']:.3f}, "
            f"inner/ring={metrics['inner_region_to_annulus_power']:.3g}"
        )
        ax.set_xlabel("spatial frequency fx (cycles/mm)")
        ax.set_ylabel("spatial frequency fy (cycles/mm)")
    diagnostic_path = OUTPUT_DIR / "Fig2_axicon_Burch_w6mm_L32um_diagnostic.png"
    fig.savefig(diagnostic_path, dpi=180)
    plt.close(fig)
    print(f"Saved diagnostic: {diagnostic_path}")
    print(
        "Assumption for compensated image: centered Gaussian with "
        f"1/e^2 intensity radius {ASSUMED_GAUSSIAN_WAIST * 1e3:.1f} mm; "
        f"soft flat-top radius {FLAT_TOP_RADIUS * 1e3:.1f} mm and "
        f"outer radius {APERTURE_RADIUS * 1e3:.1f} mm."
    )


if __name__ == "__main__":
    main()
