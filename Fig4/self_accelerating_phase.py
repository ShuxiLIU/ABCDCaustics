"""
Self-accelerating beam phase modulation for the cylindrical-lens ABCD system.

This module implements the cylindrical-lens inverse construction in
"Optical caustics in non-axisymmetric ABCD systems". All lengths are in meters
and the reconstructed phase and its gradient are in rad and rad/m.
The target focal line is

    (F(z), G(z), z),    z in [z_min, z_max],

and each z is mapped to an ellipse on the input plane:

    ((x0 - P(z)) / B(z))**2 + ((y0 - Q(z)) / z)**2 = C(z).

The cone half-angle sqrt(C) is fixed at 5.5 mrad. The input amplitude is
one on the ellipses mapped to 5–50 cm and zero outside that hard aperture.
"""

from pathlib import Path
import os

import matplotlib.pyplot as plt
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg, spsolve


# -----------------------------------------------------------------------------
# Physical and numerical parameters
# -----------------------------------------------------------------------------
wavelength = 532e-9
k = 2.0 * np.pi / wavelength

f = 0.10
lens_z = 0.05

z_min = lens_z
z_max = 0.50
z_planes = (0.10, 0.30, 0.50)
diagnostic_z_planes = z_planes
diagnostic_z_band_half_width = 0.02

# Match the Fig. 4 CGH grid. Zero padding enlarges only the FFT domain.
N = 1200
dx = 8.0e-6
window_size = N * dx
propagation_pad_factor = 4

z_root_samples = 941

sqrtC_fixed = 5.5e-3

output_dir = str(Path(__file__).resolve().parents[1] / "outputs" / "Fig4")


# -----------------------------------------------------------------------------
# Target trajectory and cylindrical-lens ABCD functions
# -----------------------------------------------------------------------------
def F(z):
    return 5e-3 * z


def Fp(z):
    return np.full_like(np.asarray(z), 5e-3, dtype=float)


def G(z):
    return 5e-3 * z**2


def Gp(z):
    return 10e-3 * z


def Bx(z):
    """x block of B for free(lens_z) -> cylinder(f) -> free(z-lens_z)."""
    return z - lens_z * (z - lens_z) / f


def Bxp(z):
    return np.full_like(np.asarray(z), 1.0 - lens_z / f, dtype=float)


def Ax(z):
    return 1.0 - (z - lens_z) / f


def P_center(z):
    # Source-contour center P = B_x' F - B_x F'.
    return Bxp(z) * F(z) - Bx(z) * Fp(z)


def Q_center(z):
    return G(z) - z * Gp(z)


# -----------------------------------------------------------------------------
# Fixed cone angle C
# -----------------------------------------------------------------------------
_design_grid = np.linspace(z_min, z_max, 4000)
sqrtC_samples = np.full_like(_design_grid, sqrtC_fixed)


def sqrtC(z):
    """Fixed dimensionless cone-angle slope, corresponding to 5.5 mrad."""
    return np.full_like(np.asarray(z, dtype=float), sqrtC_fixed)


def C(z):
    return sqrtC(z)**2


def verify_nonintersecting_family(z_grid, phi_grid):
    """
    Verify strict nesting by checking support-function monotonicity.

    For the ellipse E(z), the support function in direction u=(cos phi,sin phi)
    is

        h(z,u) = u.c(z) + sqrt((a ux)^2 + (b uy)^2),

    where a=B(z)*sqrt(C(z)) and b=z*sqrt(C(z)).  If dh/dz > 0 for every
    direction u, then E(z1) is strictly inside E(z2) whenever z1 < z2.
    Because both u and -u are included in phi_grid, this also checks expansion
    on the negative side.
    """
    z = z_grid[:, None]
    ux = np.cos(phi_grid)[None, :]
    uy = np.sin(phi_grid)[None, :]

    a = Bx(z) * sqrtC(z)
    b = z * sqrtC(z)
    support = (ux * P_center(z) + uy * Q_center(z) + np.sqrt((a * ux)**2 +
                                                             (b * uy)**2))
    dh = np.diff(support, axis=0)
    min_step = np.min(dh)
    if min_step <= 0.0:
        raise RuntimeError(
            "The selected C(z) does not produce strictly nested ellipses. "
            f"Minimum sampled support increment: {min_step:.3e}.")
    return min_step


# -----------------------------------------------------------------------------
# Phase on the input plane
# -----------------------------------------------------------------------------
def reconstruct_phase_poisson(px, py, mask, spacing):
    """
    Recover phase from its gradient by a masked global least-squares solve.

    The unknown phase is defined only on pixels with mask=True.  For every valid
    horizontal and vertical neighbor pair, the solver enforces

        Phi[j+1] - Phi[j] ~= int p_x dx,
        Phi[i+1] - Phi[i] ~= int p_y dy.

    This is the discrete Poisson/Hodge-projection reconstruction of the gradient
    field.  It avoids choosing a path for the integration and is robust to small
    numerical curl errors from the z inversion and grid sampling.
    """
    ids = -np.ones(mask.shape, dtype=np.int64)
    ids[mask] = np.arange(np.count_nonzero(mask))
    n_unknown = int(ids.max() + 1)
    if n_unknown == 0:
        raise RuntimeError("No valid phase pixels were found.")

    h_edges = mask[:, :-1] & mask[:, 1:]
    v_edges = mask[:-1, :] & mask[1:, :]
    n_h = int(np.count_nonzero(h_edges))
    n_v = int(np.count_nonzero(v_edges))
    n_rows = n_h + n_v + 1

    row = np.empty(2 * (n_h + n_v) + 1, dtype=np.int64)
    col = np.empty_like(row)
    data = np.empty(row.size, dtype=float)
    rhs = np.empty(n_rows, dtype=float)

    ptr = 0
    r = 0

    left = ids[:, :-1][h_edges]
    right = ids[:, 1:][h_edges]
    row[ptr:ptr + 2 * n_h:2] = np.arange(r, r + n_h)
    row[ptr + 1:ptr + 2 * n_h:2] = np.arange(r, r + n_h)
    col[ptr:ptr + 2 * n_h:2] = left
    col[ptr + 1:ptr + 2 * n_h:2] = right
    data[ptr:ptr + 2 * n_h:2] = -1.0
    data[ptr + 1:ptr + 2 * n_h:2] = 1.0
    rhs[r:r + n_h] = 0.5 * (px[:, :-1][h_edges] + px[:, 1:][h_edges]) * spacing
    ptr += 2 * n_h
    r += n_h

    top = ids[:-1, :][v_edges]
    bottom = ids[1:, :][v_edges]
    row[ptr:ptr + 2 * n_v:2] = np.arange(r, r + n_v)
    row[ptr + 1:ptr + 2 * n_v:2] = np.arange(r, r + n_v)
    col[ptr:ptr + 2 * n_v:2] = top
    col[ptr + 1:ptr + 2 * n_v:2] = bottom
    data[ptr:ptr + 2 * n_v:2] = -1.0
    data[ptr + 1:ptr + 2 * n_v:2] = 1.0
    rhs[r:r + n_v] = 0.5 * (py[:-1, :][v_edges] + py[1:, :][v_edges]) * spacing
    ptr += 2 * n_v
    r += n_v

    # Gauge fixing: phase is unique only up to an additive constant.
    row[ptr] = r
    col[ptr] = 0
    data[ptr] = 1.0
    rhs[r] = 0.0

    system = sparse.coo_matrix((data, (row, col)),
                               shape=(n_rows, n_unknown)).tocsr()
    normal_matrix = system.T @ system
    normal_rhs = system.T @ rhs

    solver = "spsolve"
    try:
        phase_values = spsolve(normal_matrix.tocsc(), normal_rhs)
        residual_norm = np.linalg.norm(system @ phase_values - rhs)
        iterations = 0
        istop = 0
    except MemoryError:
        solver = "cg"
        diagonal = normal_matrix.diagonal()
        diagonal[diagonal == 0.0] = 1.0
        preconditioner = sparse.diags(1.0 / diagonal)
        phase_values, istop = cg(
            normal_matrix,
            normal_rhs,
            M=preconditioner,
            rtol=1e-8,
            atol=1e-8,
            maxiter=3000,
        )
        residual_norm = np.linalg.norm(system @ phase_values - rhs)
        iterations = -1

    phase = np.zeros(mask.shape, dtype=float)
    phase[mask] = phase_values
    info = {
        "solver": solver,
        "unknowns": n_unknown,
        "horizontal_edges": n_h,
        "vertical_edges": n_v,
        "solver_istop": int(istop),
        "solver_iterations": int(iterations),
        "residual_norm": float(residual_norm),
        "phase_difference_rms_rad": float(residual_norm / np.sqrt(n_h + n_v)),
    }
    return phase, info


def invert_z_on_input_grid(X, Y, z_samples):
    """
    Assign a unique z to each input-plane pixel by finding the only ellipse
    contour crossing that contains that pixel.
    """
    z_map = np.full_like(X, np.nan, dtype=float)

    z0 = z_samples[0]
    prev = (((X - P_center(z0)) / (Bx(z0) * sqrtC(z0)))**2 +
            ((Y - Q_center(z0)) / (z0 * sqrtC(z0)))**2 - 1.0)

    # Nested contours give a single sign crossing per active pixel. Linear
    # interpolation within each sampled z interval approximates the root.
    prev_z = z0
    for z1 in z_samples[1:]:
        curr = (((X - P_center(z1)) / (Bx(z1) * sqrtC(z1)))**2 +
                ((Y - Q_center(z1)) / (z1 * sqrtC(z1)))**2 - 1.0)
        crossing = np.isnan(z_map) & (prev >= 0.0) & (curr <= 0.0)
        denom = prev - curr
        good = crossing & (np.abs(denom) > 1e-14)
        z_map[good] = prev_z + (prev[good] / denom[good]) * (z1 - prev_z)
        prev = curr
        prev_z = z1

    return z_map


def centered_axis(n, spacing):
    """Place pixel centers symmetrically about the optical axis."""
    return (np.arange(n) - (n - 1) / 2) * spacing


def make_input_field():
    axis = centered_axis(N, dx)
    X, Y = np.meshgrid(axis, axis, indexing="xy")

    # Keep only pixels where Eq. (15) has a root in the design interval of Eq. (17).
    z_samples = np.linspace(z_min, z_max, z_root_samples)
    z_map = invert_z_on_input_grid(X, Y, z_samples)
    aperture = np.isfinite(z_map)

    z_valid = z_map[aperture]

    px = np.zeros_like(X)
    py = np.zeros_like(Y)
    px[aperture] = k * (F(z_valid) - Ax(z_valid) * X[aperture]) / Bx(z_valid)
    py[aperture] = k * (G(z_valid) - Y[aperture]) / z_valid

    phase, phase_info = reconstruct_phase_poisson(px, py, aperture, dx)

    amplitude = aperture.astype(float)

    return X, Y, amplitude * np.exp(
        1j * np.mod(phase, 2.0 * np.pi)), phase, z_map, phase_info


# -----------------------------------------------------------------------------
# Wave-optics propagation through the cylindrical lens.
# The Fresnel transfer function omits the intensity-irrelevant exp(i*k*z).
# Set propagation_pad_factor > 1 to enlarge the FFT domain. Apply the lens
# over that entire domain, then crop only at the final observation plane.
# -----------------------------------------------------------------------------
_H_FACTOR_CACHE = {}


def frequency_factor(n, spacing):
    key = (n, float(spacing))
    if key not in _H_FACTOR_CACHE:
        freq_sq = np.fft.fftfreq(n, d=spacing)**2
        _H_FACTOR_CACHE[key] = freq_sq[:, None] + freq_sq[None, :]
    return _H_FACTOR_CACHE[key]


def center_pad(U, factor):
    if factor == 1:
        return U
    n0 = U.shape[0]
    n1 = int(n0 * factor)
    if n1 <= n0:
        raise ValueError("propagation_pad_factor must be >= 1.")
    padded = np.zeros((n1, n1), dtype=U.dtype)
    start = (n1 - n0) // 2
    padded[start:start + n0, start:start + n0] = U
    return padded


def center_crop(U, n0):
    n1 = U.shape[0]
    start = (n1 - n0) // 2
    return U[start:start + n0, start:start + n0]


def propagate_fft_fresnel(U, distance, spacing=dx):
    H = np.exp(-1j * np.pi * wavelength * distance *
               frequency_factor(U.shape[0], spacing))
    return np.fft.ifft2(np.fft.fft2(U) * H)


def propagate_system(U0, z_abs, X=None):
    U_work = center_pad(U0, propagation_pad_factor)
    n_work = U_work.shape[0]
    x_work = centered_axis(n_work, dx)

    if z_abs <= lens_z:
        U_out = propagate_fft_fresnel(U_work, z_abs)
    else:
        U_lens_front = propagate_fft_fresnel(U_work, lens_z)
        # The cylindrical lens has the same x-dependent phase in every row.
        lens_phase = np.exp(-1j * k * x_work**2 / (2.0 * f))
        U_out = propagate_fft_fresnel(U_lens_front * lens_phase,
                                      z_abs - lens_z)

    return center_crop(U_out, U0.shape[0])


# -----------------------------------------------------------------------------
# Plotting
# -----------------------------------------------------------------------------
def save_phase_figure(X, Y, U0, z_map):
    extent = [
        X.min() * 1e3,
        X.max() * 1e3,
        Y.min() * 1e3,
        Y.max() * 1e3,
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    im0 = axes[0].imshow(np.abs(U0),
                         extent=extent,
                         origin="lower",
                         cmap="gray")
    axes[0].set_title("Input amplitude")
    axes[0].set_xlabel("x0 (mm)")
    axes[0].set_ylabel("y0 (mm)")
    fig.colorbar(im0, ax=axes[0], fraction=0.046)

    wrapped = np.ma.masked_where(~np.isfinite(z_map), np.mod(np.angle(U0), 2.0 * np.pi))
    im1 = axes[1].imshow(wrapped,
                         extent=extent,
                         origin="lower",
                         cmap="twilight", vmin=0.0, vmax=2.0 * np.pi)
    axes[1].set_title("Input phase modulo 2pi")
    axes[1].set_xlabel("x0 (mm)")
    axes[1].set_ylabel("y0 (mm)")
    fig.colorbar(im1, ax=axes[1], fraction=0.046)

    im2 = axes[2].imshow(z_map, extent=extent, origin="lower", cmap="viridis")
    axes[2].set_title("Unique z assigned by ellipses")
    axes[2].set_xlabel("x0 (mm)")
    axes[2].set_ylabel("y0 (mm)")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, label="z (m)")

    path = os.path.join(output_dir, "self_accelerating_input_phase.png")
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def save_propagation_figure(X, Y, U0):
    extent = [
        X.min() * 1e3,
        X.max() * 1e3,
        Y.min() * 1e3,
        Y.max() * 1e3,
    ]

    fig, axes = plt.subplots(1,
                             len(z_planes),
                             figsize=(18, 3.8),
                             constrained_layout=True)
    for ax, z in zip(axes, z_planes):
        Uz = propagate_system(U0, z, X)
        I = np.abs(Uz)**2
        # As in Fig. 4(b), each transverse plane has its own intensity scale.
        ax.imshow(I / I.max(),
                  extent=extent,
                  origin="lower",
                  cmap="hot",
                  vmin=0.0,
                  vmax=1.0)
        ax.plot(F(z) * 1e3, G(z) * 1e3, "wo", ms=7, mfc="none", mew=0.6)
        ax.set_title(f"z = {z:.2f} m")
        ax.set_xlabel("x (mm)")
        lim = 4
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
    axes[0].set_ylabel("y (mm)")

    path = os.path.join(output_dir, "self_accelerating_propagation.png")
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def _target_window_mask(X, Y, z, radius):
    return (X - F(z))**2 + (Y - G(z))**2 <= radius**2


def _format_contrast_stats(I, X, Y, z):
    peak = float(np.max(I))
    if peak <= 0.0:
        return "peak=0"

    target_mask = _target_window_mask(X, Y, z, 0.35e-3)
    background_mask = ~_target_window_mask(X, Y, z, 1.2e-3)

    target_peak = float(np.max(
        I[target_mask])) if np.any(target_mask) else peak
    background_p99 = float(np.percentile(I[background_mask], 99.0))
    background_p95 = float(np.percentile(I[background_mask], 95.0))

    return (f"target_peak={target_peak:.3e}, "
            f"bg_p99/target={background_p99 / target_peak:.3e}, "
            f"bg_p95/target={background_p95 / target_peak:.3e}")


def save_z_band_diagnostic_figure(X, Y, U0, z_map):
    """
    Split the input aperture by its designed z label.

    At a target plane z0, the local band contains only pixels with
    |z_map-z0| <= diagnostic_z_band_half_width.  The complement contains all
    other designed ellipses.  A strong complement field at z0 indicates that
    the visible background is caused by out-of-plane ellipse families rather
    than by FFT wraparound or a hard aperture edge.
    """
    extent = [
        X.min() * 1e3,
        X.max() * 1e3,
        Y.min() * 1e3,
        Y.max() * 1e3,
    ]

    finite = np.isfinite(z_map)
    fig, axes = plt.subplots(3,
                             len(diagnostic_z_planes),
                             figsize=(4.0 * len(diagnostic_z_planes), 10.0),
                             constrained_layout=True)
    row_titles = [
        "Full aperture",
        f"Local z band (+/-{diagnostic_z_band_half_width:.3f} m)",
        "All other z bands",
    ]

    print("z-band background diagnostic:")
    for col, z in enumerate(diagnostic_z_planes):
        local_mask = finite & (np.abs(z_map - z)
                               <= diagnostic_z_band_half_width)
        other_mask = finite & ~local_mask
        fields = [
            ("full", U0),
            ("local", U0 * local_mask),
            ("other", U0 * other_mask),
        ]

        full_peak = None
        for row, (name, field) in enumerate(fields):
            Uz = propagate_system(field, z, X)
            I = np.abs(Uz)**2
            if name == "full":
                full_peak = float(np.max(I))
            vmax = np.percentile(I, 99.7)
            if vmax <= 0.0:
                vmax = float(np.max(I)) if np.max(I) > 0.0 else 1.0

            ax = axes[row, col]
            ax.imshow(I,
                      extent=extent,
                      origin="lower",
                      cmap="hot",
                      vmin=0.0,
                      vmax=vmax)
            ax.plot(F(z) * 1e3, G(z) * 1e3, "wo", ms=4, mec="k", mew=0.5)
            ax.set_xlim(-4, 4)
            ax.set_ylim(-4, 4)
            if row == 0:
                ax.set_title(f"z = {z:.2f} m")
            if col == 0:
                ax.set_ylabel(row_titles[row])
            ax.set_xlabel("x (mm)")

            peak_ratio = float(np.max(I)) / full_peak if full_peak else 1.0
            print(f"  z={z:.2f} m, {name:5s}, "
                  f"active={np.count_nonzero(np.abs(field) > 0)}, "
                  f"peak/full_peak={peak_ratio:.3f}, "
                  f"{_format_contrast_stats(I, X, Y, z)}")

    path = os.path.join(output_dir, "self_accelerating_z_band_diagnostic.png")
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def save_data(X, Y, U0, phase, z_map, phase_info):
    path = os.path.join(output_dir, "self_accelerating_phase_data.npz")
    np.savez_compressed(
        path,
        x=X[0, :],
        y=Y[:, 0],
        field=U0,
        phase=phase,
        z_map=z_map,
        wavelength=wavelength,
        f=f,
        lens_z=lens_z,
        propagation_pad_factor=propagation_pad_factor,
        propagation_window_size=propagation_pad_factor * window_size,
        z_min=z_min,
        z_max=z_max,
        aperture_z_max=z_max,
        outer_guard_width=0.0,
        aperture_taper="none",
        sqrtC_fixed=sqrtC_fixed,
        sqrtC_min_value=sqrtC(z_min),
        sqrtC_max_value=sqrtC(z_max),
        sqrtC_z_grid=_design_grid,
        sqrtC_samples=sqrtC_samples,
        C_min_value=C(z_min),
        C_max_value=C(z_max),
        phase_unknowns=phase_info["unknowns"],
        phase_horizontal_edges=phase_info["horizontal_edges"],
        phase_vertical_edges=phase_info["vertical_edges"],
        phase_solver=phase_info["solver"],
        phase_solver_istop=phase_info["solver_istop"],
        phase_solver_iterations=phase_info["solver_iterations"],
        phase_residual_norm=phase_info["residual_norm"],
        phase_difference_rms_rad=phase_info["phase_difference_rms_rad"],
    )
    return path


def main():
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    if lens_z > f:
        raise ValueError("The sufficient nesting proof assumes lens_z <= f.")
    if z_min < lens_z:
        raise ValueError(
            "This example is configured for target planes after the lens.")

    min_support_step = verify_nonintersecting_family(
        np.linspace(z_min, z_max, z_root_samples),
        np.linspace(0.0, 2.0 * np.pi, 1440, endpoint=False))

    print("sqrt(C): "
          f"{sqrtC(z_min):.6g} at z_min -> {sqrtC(z_max):.6g} at z_max "
          "(fixed)")
    print(f"hard aperture: unit amplitude for z in [{z_min:.3f}, {z_max:.3f}] m, "
          "zero outside")
    print(f"input grid: {N} x {N}, pitch={dx*1e6:g} um, "
          f"window={window_size*1e3:.1f} mm")
    print("inner ellipse semi-axes at z_min: "
          f"ax={Bx(z_min) * sqrtC(z_min) * 1e3:.3f} mm, "
          f"ay={z_min * sqrtC(z_min) * 1e3:.3f} mm")
    print("outer ellipse semi-axes at z_max: "
          f"ax={Bx(z_max) * sqrtC(z_max) * 1e3:.3f} mm, "
          f"ay={z_max * sqrtC(z_max) * 1e3:.3f} mm")
    print("propagation grid: "
          f"{propagation_pad_factor * N} x {propagation_pad_factor * N}, "
          f"window={propagation_pad_factor * window_size * 1e3:.1f} mm")
    print(f"minimum sampled support increment = {min_support_step:.3e} m")
    print("building input field ...")
    X, Y, U0, phase, z_map, phase_info = make_input_field()

    print(
        f"active aperture pixels = {np.count_nonzero(np.abs(U0) > 0)} / {N*N}")
    print(
        "phase Poisson solver: "
        f"method={phase_info['solver']}, "
        f"unknowns={phase_info['unknowns']}, "
        f"edges={phase_info['horizontal_edges'] + phase_info['vertical_edges']}, "
        f"iterations={phase_info['solver_iterations']}, "
        f"residual={phase_info['residual_norm']:.3e}, "
        f"phase-difference RMS={phase_info['phase_difference_rms_rad']:.3e} rad, "
        f"istop={phase_info['solver_istop']}")
    data_path = save_data(X, Y, U0, phase, z_map, phase_info)
    phase_path = save_phase_figure(X, Y, U0, z_map)

    print("propagating through cylindrical-lens system ...")
    prop_path = save_propagation_figure(X, Y, U0)
    diagnostic_path = save_z_band_diagnostic_figure(X, Y, U0, z_map)

    print(f"saved data: {data_path}")
    print(f"saved phase figure: {phase_path}")
    print(f"saved propagation figure: {prop_path}")
    print(f"saved z-band diagnostic figure: {diagnostic_path}")


if __name__ == "__main__":
    main()
