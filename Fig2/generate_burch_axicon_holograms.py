"""Create Burch amplitude holograms for an axicon field.

Encoding uses H = [1 + A*cos(carrier - phase)]/2. The negative carrier
order carries the desired exp(+i*phase) field.
The encoded amplitude is uniform across the full modulation grid.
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

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "Fig2"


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
    # Pixel centers span +/-3.996 mm; the encoded amplitude is one everywhere.
    coordinate = (np.arange(N) - (N - 1) / 2) * PIXEL_PITCH
    x, y = np.meshgrid(coordinate, coordinate)
    radius = np.hypot(x, y)
    phase = -KR_OVER_K * (2 * np.pi / WAVELENGTH) * radius
    # A = 1 sets uniform fringe contrast. The Gaussian illumination used in
    # the diffraction simulation is neither encoded nor compensated here.
    amplitude = np.ones_like(radius)
    name = "Fig2_axicon_Burch_A1_L32um_1000x1000"
    intensity, metrics = save_candidate(name, amplitude, phase, phase, x, y, amplitude)

    # Show the negative diffraction order carrying exp(+i*phase).
    fx = np.fft.fftshift(np.fft.fftfreq(N, d=PIXEL_PITCH)) * 1e-3
    carrier_x = -np.cos(GRATING_ANGLE) / GRATING_PERIOD * 1e-3
    carrier_y = -np.sin(GRATING_ANGLE) / GRATING_PERIOD * 1e-3
    display = np.log10(intensity / max(float(intensity.max()), 1e-30) + 1e-8)
    fig, ax = plt.subplots(figsize=(5, 5), constrained_layout=True)
    ax.imshow(display, origin="lower", extent=[fx[0], fx[-1], fx[0], fx[-1]],
              cmap="inferno", vmin=-6, vmax=0)
    ax.set_xlim(carrier_x - 25, carrier_x + 25)
    ax.set_ylim(carrier_y - 25, carrier_y + 25)
    ax.set_aspect("equal")
    ax.set_title(f"Uniform amplitude\nsector CV={metrics['annulus_angular_sector_CV']:.3f}, "
                 f"inner/ring={metrics['inner_region_to_annulus_power']:.3g}")
    ax.set_xlabel("spatial frequency fx (cycles/mm)")
    ax.set_ylabel("spatial frequency fy (cycles/mm)")
    diagnostic_path = OUTPUT_DIR / "Fig2_axicon_Burch_L32um_diagnostic.png"
    fig.savefig(diagnostic_path, dpi=180)
    plt.close(fig)
    print(f"Saved hologram: {OUTPUT_DIR / name}.bmp")
    print(f"Selected-order metrics: {metrics}")
    print(f"Saved diagnostic: {diagnostic_path}")


if __name__ == "__main__":
    main()
