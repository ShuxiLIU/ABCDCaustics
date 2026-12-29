"""Simulate and plot theoretical caustic intensity distributions."""

import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# 1. Physical parameters (lengths in mm; phase in radians)
# ==========================================
wavelength = 532e-6  # Wavelength in mm (532 nm)
k = 2 * np.pi / wavelength  # Wavenumber in 1/mm
k_r = 0.008 * k  # Radial wavevector; k_r/k = 8 mrad

f = 100.0  # Cylindrical-lens focal length (mm)
l = 50.0  # Lens distance from the input plane (mm)

# ==========================================
# 2. Spatial grid
# ==========================================
L_view = 8  # Displayed field width (mm), spanning [-4, 4]
pad_factor = 1
L = L_view * pad_factor  # FFT domain; increase padding to check periodic wraparound
N = 2000  # Samples per transverse axis
dx = L / N  # Transverse sampling interval (mm)

# The inclusive export grid spans [-4, 4] mm. Its spacing is width/(N-1),
# independently of the endpoint-exclusive FFT propagation grid.
PHASE_DAT_RESOLUTION = 1000
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "Fig2"

def configure_grid(grid_size=N, padding=pad_factor):
    """Build an FFT grid; padding preserves the native transverse pitch."""
    global N, L, dx, x, y, X, Y, R, view_x, view_y, KZ
    if grid_size < 2 or padding < 1:
        raise ValueError("Grid size must be >= 2 and padding must be >= 1.")
    N = int(grid_size * padding)
    L = L_view * padding
    dx = L / N
    x = np.linspace(-L / 2, L / 2, N, endpoint=False)
    y = np.linspace(-L / 2, L / 2, N, endpoint=False)
    X, Y = np.meshgrid(x, y)
    R = np.sqrt(X**2 + Y**2)
    view_x = (x >= -L_view / 2) & (x < L_view / 2)
    view_y = (y >= -L_view / 2) & (y < L_view / 2)

    fx = np.fft.fftfreq(N, d=dx)
    fy = np.fft.fftfreq(N, d=dx)
    FX, FY = np.meshgrid(fx, fy)
    KX = 2 * np.pi * FX
    KY = 2 * np.pi * FY
    K_PERP_SQ = KX**2 + KY**2
    PROPAGATING = K_PERP_SQ <= k**2
    KZ = np.empty_like(K_PERP_SQ, dtype=complex)
    KZ[PROPAGATING] = np.sqrt(k**2 - K_PERP_SQ[PROPAGATING])
    KZ[~PROPAGATING] = 1j * np.sqrt(K_PERP_SQ[~PROPAGATING] - k**2)


def export_zemax_grid_phase(path, phase, width_mm):
    """Write a square phase grid in OpticStudio Grid Phase DAT format.

    The phase values are in radians. Grid coordinates are centered on zero,
    and the five per-point columns are phase followed by four zero columns.
    """
    ny, nx = phase.shape
    if nx != ny:
        raise ValueError("Zemax Grid Phase export expects a square phase array")

    spacing_mm = width_mm / (nx - 1)
    with path.open("w", encoding="ascii", newline="\n") as dat_file:
        dat_file.write(
            f"{nx:d} {ny:d} {spacing_mm:.12g} {spacing_mm:.12g} 0 0 0\n"
        )
        # C-order makes x vary fastest, matching the OpticStudio grid layout.
        for value in phase.ravel(order="C"):
            dat_file.write(f"{value:.12g} 0 0 0 0\n")


def export_phase_profiles():
    """Export the axicon and ideal cylindrical-lens phase profiles for Zemax."""
    phase_axis = np.linspace(
        -L_view / 2,
        L_view / 2,
        PHASE_DAT_RESOLUTION,
        dtype=np.float64,
    )
    phase_X, phase_Y = np.meshgrid(phase_axis, phase_axis, indexing="xy")

    # These are the signed phases used by exp(i*phase) in the simulated field.
    axicon_phase = -k_r * np.hypot(phase_X, phase_Y)
    cylindrical_lens_phase = -(k / (2 * f)) * phase_X**2

    axicon_path = OUTPUT_DIR / "Fig2_axicon_phase_grid.dat"
    lens_path = OUTPUT_DIR / "Fig2_cylindrical_lens_phase_grid.dat"
    export_zemax_grid_phase(axicon_path, axicon_phase, L_view)
    export_zemax_grid_phase(lens_path, cylindrical_lens_phase, L_view)

    print(f"Exported axicon phase: {axicon_path}")
    print(f"Exported cylindrical-lens phase: {lens_path}")
    print(
        f"  Grid Phase samples: {PHASE_DAT_RESOLUTION} x "
        f"{PHASE_DAT_RESOLUTION}, covering {L_view:g} mm x {L_view:g} mm, "
        f"spacing {L_view / (PHASE_DAT_RESOLUTION - 1):.9g} mm"
    )


# ==========================================
# 3. Angular-spectrum propagation (ASM)
# ==========================================
def propagate_ASM(U_in, z_dist):
    """Propagate in mm using the exact scalar angular spectrum, with carrier removed."""
    U_freq = np.fft.fft2(U_in)
    # Strict angular spectrum propagator:
    # kz = sqrt(k^2 - kx^2 - ky^2).  The constant carrier exp(i k z)
    # is removed because it is a global phase and does not affect intensity.
    H = np.exp(1j * z_dist * (KZ - k))
    U_out = np.fft.ifft2(U_freq * H)
    return U_out


def caustic_curve(z_val, num_points=1600):
    """Return the axicon caustic (mm); retain only positive source radii.

    At z=l+f the parametrization is singular, so no ray overlay is returned.
    The wave-optics propagator remains valid at that plane.
    """
    theta_0 = k_r / k
    phi = np.linspace(0, 2 * np.pi, num_points)
    denom = f + l - z_val

    if np.isclose(denom, 0.0):
        return None, None

    x_curve = -theta_0 * ((z_val - l)**2 / f) * np.cos(phi)**3
    y_curve = theta_0 * ((z_val - l)**2 / denom) * np.sin(phi)**3

    if z_val > l + f:
        ax_val = 1 - (z_val - l) / f
        bx_val = z_val - l * (z_val - l) / f
        r0 = theta_0 * (z_val * np.cos(phi)**2 +
                        (bx_val / ax_val) * np.sin(phi)**2)
        valid = r0 > 0
        x_curve = np.where(valid, x_curve, np.nan)
        y_curve = np.where(valid, y_curve, np.nan)

    return x_curve, y_curve


# ==========================================
# 4. Propagate the optical field
# ==========================================
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-size", type=int, default=2000,
                        help="Native samples per axis across the 8 mm physical window.")
    parser.add_argument("--padding-factor", type=int, default=1,
                        help="Enlarge the FFT domain at fixed transverse sampling.")
    parser.add_argument("--skip-phase-export", action="store_true",
                        help="Skip the optional OpticStudio DAT exports.")
    args = parser.parse_args()
    configure_grid(args.grid_size, args.padding_factor)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not args.skip_phase_export:
        export_phase_profiles()

    print("Initializing the input field and propagating to the lens...")
    # Model the incident beam with a Gaussian field envelope exp[-(r/w)^2],
    # where w = 4 mm is the 1/e field radius. The 8 mm square clips the beam.
    # This envelope weights the simulated field only. The axicon CGH uses
    # uniform Burch amplitude (A = 1) without Gaussian compensation.
    physical_mask = (np.abs(X) < L_view / 2) & (np.abs(Y) < L_view / 2)
    aperture = np.zeros_like(R)
    aperture[physical_mask] = np.exp(-(R[physical_mask] / 4)**2)
    U0 = np.exp(-1j * k_r * R) * aperture
    U_lens_front = propagate_ASM(U0, l)

    # Thin cylindrical-lens phase, focusing only along x
    lens_phase = np.exp(-1j * (k / (2 * f)) * X**2)
    U_lens_back = U_lens_front * lens_phase

    # Include the 150 mm focal plane; omit its singular analytical overlay.
    z_observe_list = [90, 120, 150, 180, 210, 240]
    intensity_results = []

    print("Computing diffraction at the observation planes...")
    for z_target in z_observe_list:
        delta_z = z_target - l
        if delta_z > 0:
            U_out = propagate_ASM(U_lens_back, delta_z)
        elif delta_z == 0:
            U_out = U_lens_back
        else:
            U_out = propagate_ASM(U0, z_target)

        intensity = np.abs(U_out[np.ix_(view_y, view_x)])**2
        intensity_results.append(intensity)
        print(f"  Completed z = {z_target} mm")

    # ==========================================
    # 5. Compare wave intensity with the analytical caustic
    # ==========================================
    print("Plotting results...")
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle(r'Far-field Unfolding of Axicon Caustics (Linear Intensity $I$)',
                 fontsize=18)
    extent_full = [-L_view / 2, L_view / 2, -L_view / 2, L_view / 2]

    for idx, ax in enumerate(axes.flatten()):
        z_val = z_observe_list[idx]
        I = intensity_results[idx]

        # Plot linear intensity; clip only the display scale at its 99.9th percentile.
        vmax_val = np.percentile(I, 99.9)

        im = ax.imshow(I,
                       extent=extent_full,
                       cmap='hot',
                       origin='lower',
                       vmax=vmax_val,
                       vmin=0)

        x_caustic, y_caustic = caustic_curve(z_val)
        if x_caustic is not None:
            ax.plot(x_caustic,
                    y_caustic,
                    linestyle='--',
                    color='white',
                    linewidth=1.0,
                    alpha=0.5)

        ax.set_title(f'z = {z_val} mm', fontsize=14)
        ax.set_xlabel('x (mm)')
        ax.set_ylabel('y (mm)')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='Intensity (a.u.)')

        # Label the geometrical topology
        if np.isclose(z_val, l + f):
            ax.text(0.05,
                    0.95,
                    'Focal plane\n(ray theory omitted)',
                    transform=ax.transAxes,
                    color='yellow',
                    fontsize=12,
                    va='top')
        elif z_val < l + f:
            ax.text(0.05,
                    0.95,
                    'Closed Astroid',
                    transform=ax.transAxes,
                    color='white',
                    fontsize=12,
                    va='top')
        else:
            ax.text(0.05,
                    0.95,
                    'Broken Arcs',
                    transform=ax.transAxes,
                    color='yellow',
                    fontsize=12,
                    va='top')

    plt.tight_layout()
    plt.subplots_adjust(top=0.92)
    output_path = OUTPUT_DIR / 'Fig2_intensity_caustics.png'
    fig.savefig(output_path, dpi=200, bbox_inches='tight')
    print(f"Saved intensity figure: {output_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
