"""Create clean Fig. 4 phase panels and a 3D trajectory panel with slices.

Input phase maps come from the paired 1200 x 1200 Burch CGH phase datasets.
Transverse intensity slices are recomputed from those same phase/amplitude
maps through the Fig. 4 cylindrical-lens system over its designed interval,
z = 5 to 50 cm; the plotted z axis begins at 0 cm.
"""

from __future__ import annotations

import gc
import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.patches import Polygon
from matplotlib.lines import Line2D
import numpy as np
from scipy import fft
from scipy.ndimage import map_coordinates

import self_accelerating_phase as theory


HERE = Path(__file__).resolve().parents[1] / "outputs" / "Fig4"
OUTPUT_DIR = HERE / "manuscript_current_design"
STRAIGHT_DATA = HERE / "Fig4_straight_focus_Burch_HardCut_L24um_theta90deg_1200x1200_phase_data.npz"
ACCEL_DATA = HERE / "Fig4_inverse_Burch_HardCut_L24um_theta90deg_1200x1200_phase_data.npz"
DATASETS = (
    ("Straight", STRAIGHT_DATA),
    ("Self-accelerating", ACCEL_DATA),
)

WAVELENGTH_M = 532e-9
PIXEL_PITCH_M = 8e-6
LENS_Z_M = 0.05
LENS_F_M = 0.10
PAD_FACTOR = 4
FFT_WORKERS = 4
Z_PLANES_M = np.asarray(
    sorted([0.05, 0.10, 0.30, *np.arange(0.07, 0.50, 0.02), 0.50]),
    dtype=np.float64,
)
ROI_HALF_WIDTH_MM = 0.70
ROI_SAMPLES = 101
SELECTED_PLANES_CM = (10.0, 30.0, 50.0)

PHASE_HALF_RANGE_MM = 4.2
STRAIGHT_PHASE_PNG = OUTPUT_DIR / "fig4a_straight_phase.png"
STRAIGHT_PHASE_PDF = OUTPUT_DIR / "fig4a_straight_phase.pdf"
ACCEL_PHASE_PNG = OUTPUT_DIR / "fig4a_self_accelerating_phase.png"
ACCEL_PHASE_PDF = OUTPUT_DIR / "fig4a_self_accelerating_phase.pdf"
PHASE_COLORBAR_PNG = OUTPUT_DIR / "fig4a_phase_colorbar.png"
PHASE_COLORBAR_PDF = OUTPUT_DIR / "fig4a_phase_colorbar.pdf"
TRAJECTORY_PNG = OUTPUT_DIR / "fig4b_3d_trajectory.png"
TRAJECTORY_PDF = OUTPUT_DIR / "fig4b_3d_trajectory.pdf"
SIMULATION_NPZ = OUTPUT_DIR / "fig4b_transverse_intensity_slices.npz"


def phase_square(
    data: dict[str, np.ndarray | float],
) -> tuple[np.ma.MaskedArray, tuple[float, float, float, float]]:
    """Return a square, origin-centered view that contains all phase support."""
    x_mm = data["x"] * 1e3
    y_mm = data["y"] * 1e3
    x_indices = np.flatnonzero(np.abs(x_mm) <= PHASE_HALF_RANGE_MM)
    y_indices = np.flatnonzero(np.abs(y_mm) <= PHASE_HALF_RANGE_MM)
    support = data["support"][np.ix_(y_indices, x_indices)]
    if (
        np.any(data["support"][:, 0])
        or np.any(data["support"][:, -1])
        or np.any(data["support"][0, :])
        or np.any(data["support"][-1, :])
    ):
        raise ValueError("The source grid itself clips part of the phase support.")
    if (
        np.any(support[:, 0])
        or np.any(support[:, -1])
        or np.any(support[0, :])
        or np.any(support[-1, :])
    ):
        raise ValueError("The requested square phase view clips the design support.")
    phase = np.mod(data["phase"][np.ix_(y_indices, x_indices)], 2 * np.pi)
    dx_mm = float(x_mm[1] - x_mm[0])
    dy_mm = float(y_mm[1] - y_mm[0])
    extent = (
        float(x_mm[x_indices[0]] - dx_mm / 2),
        float(x_mm[x_indices[-1]] + dx_mm / 2),
        float(y_mm[y_indices[0]] - dy_mm / 2),
        float(y_mm[y_indices[-1]] + dy_mm / 2),
    )
    return np.ma.array(phase, mask=~support), extent


def read_phase_data(path: Path) -> dict[str, np.ndarray | float]:
    with np.load(path, allow_pickle=False) as source:
        data = {
            "x": source["x"].astype(np.float64),
            "y": source["y"].astype(np.float64),
            "phase": source["phase_rad"].astype(np.float32),
            "amplitude": source["theory_amplitude"].astype(np.float32),
            "support": source["phase_support"].astype(bool),
            "pixel_pitch": float(source["pixel_pitch_m"]),
            "wavelength": float(source["wavelength_m"]),
        }
    if data["phase"].shape != data["support"].shape:
        raise ValueError(f"Phase/support dimensions differ in {path.name}")
    return data


def save_phase_images() -> tuple[dict, dict]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    maps = [read_phase_data(path) for _, path in DATASETS]
    cmap = plt.colormaps["twilight"].copy()
    cmap.set_bad("white")

    images = [phase_square(data) for data in maps]
    for (phase, extent), png, pdf in zip(
        images,
        (STRAIGHT_PHASE_PNG, ACCEL_PHASE_PNG),
        (STRAIGHT_PHASE_PDF, ACCEL_PHASE_PDF),
    ):
        fig = plt.figure(figsize=(5.8, 5.8), facecolor="white")
        ax = fig.add_axes((0, 0, 1, 1))
        ax.imshow(
            phase,
            extent=extent,
            origin="lower",
            cmap=cmap,
            vmin=0,
            vmax=2 * np.pi,
            interpolation="nearest",
            aspect="equal",
        )
        ax.set_axis_off()
        fig.savefig(png, dpi=600, facecolor="white", pad_inches=0)
        fig.savefig(pdf, facecolor="white", pad_inches=0)
        plt.close(fig)

    return maps[0], maps[1]


def save_phase_colorbar() -> None:
    """Export the shared 0..2pi phase scale with only its central pi tick."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({
        'font.family': 'Times New Roman', 'mathtext.fontset': 'stix',
        'pdf.fonttype': 42, 'ps.fonttype': 42,
    }):
        fig = plt.figure(figsize=(0.95, 3.6))
        cax = fig.add_axes((.12, .04, .28, .92))
        scalar = ScalarMappable(norm=Normalize(0, 2 * np.pi), cmap=plt.colormaps['twilight'])
        colorbar = fig.colorbar(scalar, cax=cax, orientation='vertical', ticks=[np.pi])
        colorbar.ax.set_yticklabels([r'$\pi$'])
        colorbar.ax.minorticks_off()
        colorbar.ax.tick_params(which='major', direction='in', length=5, width=.8,
                                color='white', labelcolor='black', labelsize=22, pad=6)
        colorbar.outline.set_linewidth(.6)
        colorbar.solids.set_rasterized(False)
        for path in (PHASE_COLORBAR_PNG, PHASE_COLORBAR_PDF):
            fig.savefig(path, dpi=600, transparent=True, bbox_inches='tight', pad_inches=.025)
        plt.close(fig)
    print('Created phase colorbar:', PHASE_COLORBAR_PNG, PHASE_COLORBAR_PDF)


def fresnel_transfer(distance_m: float, frequency_squared: np.ndarray) -> np.ndarray:
    """Paraxial H=exp[-i*pi*lambda*z*(fx^2+fy^2)]; frequencies are in 1/m."""
    phase = np.float32(np.pi * WAVELENGTH_M * distance_m) * frequency_squared
    transfer = np.empty(frequency_squared.shape, dtype=np.complex64)
    np.cos(phase, out=transfer.real)
    np.sin(phase, out=transfer.imag)
    transfer.imag *= -1
    return transfer


def sample_local_roi(
    intensity: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    center_x_mm: float,
    center_y_mm: float,
) -> np.ndarray:
    offsets_m = np.linspace(
        -ROI_HALF_WIDTH_MM * 1e-3,
        ROI_HALF_WIDTH_MM * 1e-3,
        ROI_SAMPLES,
    )
    target_x, target_y = np.meshgrid(
        center_x_mm * 1e-3 + offsets_m,
        center_y_mm * 1e-3 + offsets_m,
        indexing="xy",
    )
    dx = float(x[1] - x[0])
    row = (target_y - y[0]) / dx
    col = (target_x - x[0]) / dx
    roi = map_coordinates(
        intensity,
        (row, col),
        order=1,
        mode="nearest",
        prefilter=False,
    )
    return roi.astype(np.float32)


def simulate_transverse_slices(
    data: dict[str, np.ndarray | float], accelerated: bool
) -> tuple[list[np.ndarray], list[float], list[tuple[float, float]]]:
    if not np.isclose(data["pixel_pitch"], PIXEL_PITCH_M):
        raise ValueError("Input phase data do not use the expected 8 um pitch.")
    if not np.isclose(data["wavelength"], WAVELENGTH_M):
        raise ValueError("Input phase data and propagation wavelength differ.")
    if not np.isclose(theory.f, LENS_F_M) or not np.isclose(theory.lens_z, LENS_Z_M):
        raise ValueError("The Fig. 4 theory script has changed its lens settings.")

    x = data["x"]
    y = data["y"]
    phase = data["phase"]
    amplitude = data["amplitude"]
    n = len(x)
    n_pad = n * PAD_FACTOR
    start = (n_pad - n) // 2
    crop = np.s_[start : start + n, start : start + n]
    field = (amplitude * np.exp(1j * phase)).astype(np.complex64)
    del phase, amplitude

    padded = np.zeros((n_pad, n_pad), dtype=np.complex64)
    padded[crop] = field
    del field
    frequency = fft.fftfreq(n_pad, d=PIXEL_PITCH_M).astype(np.float32)
    frequency_squared = frequency[None, :] ** 2 + frequency[:, None] ** 2

    print(f"Propagating {'accelerating' if accelerated else 'straight'} field to lens...", flush=True)
    spectrum = fft.fft2(padded, workers=FFT_WORKERS)

    crops: list[np.ndarray] = []
    peaks: list[float] = []
    centers: list[tuple[float, float]] = []

    def append_plane(source_spectrum: np.ndarray, z_m: float, distance_m: float) -> None:
        transfer = fresnel_transfer(distance_m, frequency_squared)
        propagated = fft.ifft2(
            source_spectrum * transfer, workers=FFT_WORKERS
        ).astype(np.complex64, copy=False)
        del transfer
        field_crop = propagated[crop]
        intensity = (
            field_crop.real * field_crop.real + field_crop.imag * field_crop.imag
        ).astype(np.float32, copy=False)
        del propagated, field_crop
        if accelerated:
            center_x_mm = float(theory.F(float(z_m)) * 1e3)
            center_y_mm = float(theory.G(float(z_m)) * 1e3)
        else:
            center_x_mm = center_y_mm = 0.0
        roi = sample_local_roi(intensity, x, y, center_x_mm, center_y_mm)
        local_peak = float(np.max(roi))
        if local_peak <= 0.0:
            raise RuntimeError(f"No positive on-axis intensity at z={z_m:.3f} m")
        crops.append((roi / local_peak).astype(np.float32, copy=False))
        peaks.append(local_peak)
        centers.append((center_x_mm, center_y_mm))
        del intensity
        print(f"  z={z_m * 100:.0f} cm complete", flush=True)

    # Propagate directly from the input plane for samples before the lens at 5 cm.
    for z_m in Z_PLANES_M[Z_PLANES_M < LENS_Z_M]:
        append_plane(spectrum, float(z_m), float(z_m))

    transfer = fresnel_transfer(LENS_Z_M, frequency_squared)
    at_lens = fft.ifft2(spectrum * transfer, workers=FFT_WORKERS).astype(
        np.complex64, copy=False
    )
    del padded, spectrum, transfer
    gc.collect()

    x_work = (np.arange(n_pad) - (n_pad - 1) / 2) * PIXEL_PITCH_M
    lens_phase = np.exp(-1j * np.pi * x_work**2 / (WAVELENGTH_M * LENS_F_M))
    at_lens *= lens_phase[None, :].astype(np.complex64)
    spectrum_after_lens = fft.fft2(at_lens, workers=FFT_WORKERS)
    del at_lens, lens_phase
    gc.collect()

    for z_m in Z_PLANES_M[Z_PLANES_M >= LENS_Z_M]:
        append_plane(
            spectrum_after_lens,
            float(z_m),
            float(z_m - LENS_Z_M),
        )

    del spectrum_after_lens, frequency_squared
    gc.collect()
    return crops, peaks, centers


@dataclass(frozen=True)
class ObliqueBox:
    """Parallel 3D projection: z horizontal, y vertical, x receding up/right."""

    z_max_cm: float = 50.0
    x_min_mm: float = -0.80
    x_max_mm: float = 3.30
    y_min_mm: float = -0.80
    y_max_mm: float = 2.00
    length: float = 8.0
    depth_u: float = 2.0
    depth_v: float = 1.10
    height: float = 3.40

    def project(self, z_cm, x_mm, y_mm):
        fraction = (np.asarray(x_mm) - self.x_min_mm) / (self.x_max_mm - self.x_min_mm)
        u = self.length * np.asarray(z_cm) / self.z_max_cm + self.depth_u * fraction
        v = self.height * (np.asarray(y_mm) - self.y_min_mm) / (self.y_max_mm - self.y_min_mm) + self.depth_v * fraction
        return u, v


def intensity_colormaps():
    # Both scalar maps take I/Imax directly; no logarithm, power or gamma is applied.
    return (
        LinearSegmentedColormap.from_list(
            'straight_linear', [(0, '#000000'), (.12, '#004a97'), (.35, '#00c9ff'), (1, '#e9fcff')], N=1024
        ),
        LinearSegmentedColormap.from_list(
            'accelerating_linear', [(0, '#000000'), (.12, '#a82e00'), (.35, '#ff7b08'), (1, '#fff8ce')], N=1024
        ),
    )


def sample_stack_at_points(stack, z_cm, x_offset, y_offset):
    """Trilinearly sample measured simulation planes in their local moving ROI."""
    zi = np.interp(z_cm * .01, Z_PLANES_M, np.arange(len(Z_PLANES_M)))
    scale = (ROI_SAMPLES - 1) / (2 * ROI_HALF_WIDTH_MM)
    return map_coordinates(
        stack,
        (zi, (y_offset + ROI_HALF_WIDTH_MM) * scale, (x_offset + ROI_HALF_WIDTH_MM) * scale),
        order=1, mode='constant', cval=0.0, prefilter=False,
    )


def render_intensity_volume(box, stacks, width=2400, depth_steps=310):
    """Composite the actual 3D intensity along oblique camera rays, rear to front.

    Selected z planes are inserted at their exact ray intersections. The
    remaining volume uses a linear intensity-to-extinction transfer. All colors
    and opacity come from the simulated intensity; no geometric beam tube is added.
    """
    u_span = box.length + box.depth_u
    v_span = box.height + box.depth_v
    height = round(width * v_span / u_span)
    u = ((np.arange(width, dtype=np.float32) + .5) / width * u_span)[None, :]
    v = ((np.arange(height, dtype=np.float32) + .5) / height * v_span)[:, None]
    rgb = np.zeros((height, width, 3), np.float32)
    alpha = np.zeros((height, width), np.float32)
    x_span = box.x_max_mm - box.x_min_mm
    y_span = box.y_max_mm - box.y_min_mm
    dx = x_span / depth_steps
    cmaps = intensity_colormaps()
    hue = np.asarray(((.025, .65, 1.0), (1.0, .28, .015)), dtype=np.float32)
    plane_x = {
        z: box.x_min_mm + x_span * (u - box.length * z / box.z_max_cm) / box.depth_u
        for z in SELECTED_PLANES_CM
    }
    for index in range(depth_steps):
        x_high = box.x_max_mm - index * dx
        x_low = x_high - dx
        x = (x_high + x_low) * .5
        fraction = (x - box.x_min_mm) / x_span
        z = (u - box.depth_u * fraction) * box.z_max_cm / box.length
        y = box.y_min_mm + y_span * (v - box.depth_v * fraction) / box.height
        z_valid = (z >= Z_PLANES_M[0] * 100) & (z <= Z_PLANES_M[-1] * 100)
        total = np.zeros((height, width), np.float32)
        emission = np.zeros_like(rgb)
        for beam, stack in enumerate(stacks):
            cx = theory.F(z * .01) * 1e3 if beam else np.zeros_like(z)
            cy = theory.G(z * .01) * 1e3 if beam else np.zeros_like(z)
            xoff = x - cx
            yoff = y - cy
            mask = z_valid & (np.abs(xoff) <= ROI_HALF_WIDTH_MM) & (np.abs(yoff) <= ROI_HALF_WIDTH_MM)
            rows, cols = np.nonzero(mask)
            signal = sample_stack_at_points(stack, z[0, cols], xoff[0, cols], yoff[rows, cols])
            # Suppress the very weak diffuse pedestal, but keep all side lobes.
            signal = np.maximum(signal - .008, 0)
            total[rows, cols] += signal
            emission[rows, cols] += signal[:, None] * hue[beam]
        opacity = -np.expm1(-42.0 * dx * total)
        emission /= np.maximum(total[..., None], 1e-12)
        rgb *= (1 - opacity[..., None])
        rgb += emission * opacity[..., None]
        alpha *= (1 - opacity)
        alpha += opacity

        for z_plane, crossing_x in plane_x.items():
            active_cols = (crossing_x[0] <= x_high) & (crossing_x[0] > x_low)
            if not np.any(active_cols):
                continue
            cols_1d = np.flatnonzero(active_cols)
            xf = crossing_x[0, cols_1d]
            frac = (xf - box.x_min_mm) / x_span
            yy = box.y_min_mm + y_span * (v - box.depth_v * frac[None, :]) / box.height
            valid = (yy >= box.y_min_mm) & (yy <= box.y_max_mm)
            rows, local_cols = np.nonzero(valid)
            cols = cols_1d[local_cols]
            xx = xf[local_cols]
            yy = yy[rows, local_cols]
            plane_rgb = np.full((len(rows), 3), .006, np.float32)
            zz = np.full(len(rows), z_plane, np.float32)
            for beam, stack in enumerate(stacks):
                cx = float(theory.F(z_plane * .01) * 1e3) if beam else 0.0
                cy = float(theory.G(z_plane * .01) * 1e3) if beam else 0.0
                signal = sample_stack_at_points(stack, zz, xx - cx, yy - cy)
                plane_rgb += cmaps[beam](np.clip(signal, 0, 1))[:, :3].astype(np.float32)
            plane_opacity = .965
            rgb[rows, cols] = rgb[rows, cols] * (1 - plane_opacity) + np.clip(plane_rgb, 0, 1) * plane_opacity
            alpha[rows, cols] = alpha[rows, cols] * (1 - plane_opacity) + plane_opacity
        if index % 60 == 0 or index == depth_steps - 1:
            print(f'  Volume compositing {index + 1}/{depth_steps}', flush=True)
    # Matplotlib expects straight alpha; rgb above is premultiplied.
    rgb /= np.maximum(alpha[..., None], 1e-12)
    return np.dstack((np.clip(rgb, 0, 1), alpha)), (0, u_span, 0, v_span)


def render_trajectory_panel(straight_images, accel_images, peak_values, centers) -> None:
    plt.rcParams.update({
        'font.family': 'Times New Roman', 'font.size': 15, 'mathtext.fontset': 'stix',
        'pdf.fonttype': 42, 'ps.fonttype': 42,
    })
    box = ObliqueBox()
    stacks = (np.stack(straight_images), np.stack(accel_images))
    volume, extent = render_intensity_volume(box, stacks)
    fig = plt.figure(figsize=(11.0, 6.15), facecolor='white')
    ax = fig.add_axes((.075, .075, .865, .80))
    ax.set_aspect('equal')
    ax.set_axis_off()

    def plane(points, color):
        projected = [box.project(*p) for p in points]
        ax.add_patch(Polygon(projected, closed=True, facecolor=color, edgecolor='none', zorder=0))
        return np.asarray(projected)

    z0, z1 = 0.0, box.z_max_cm
    x0, x1 = box.x_min_mm, box.x_max_mm
    y0, y1 = box.y_min_mm, box.y_max_mm
    bottom = plane([(z0, x0, y0), (z1, x0, y0), (z1, x1, y0), (z0, x1, y0)], '#112232')
    rear = plane([(z0, x1, y0), (z1, x1, y0), (z1, x1, y1), (z0, x1, y1)], '#08131e')
    left = plane([(z0, x0, y0), (z0, x1, y0), (z0, x1, y1), (z0, x0, y1)], '#1b2b3a')
    ax.imshow(volume, origin='lower', extent=extent, interpolation='bilinear', zorder=2)
    for boundary in (bottom, rear, left):
        closed = np.vstack((boundary, boundary[0]))
        ax.plot(closed[:, 0], closed[:, 1], color='#53616e', lw=.9, zorder=3)

    for z in SELECTED_PLANES_CM:
        points = [box.project(z, x0, y0), box.project(z, x1, y0), box.project(z, x1, y1), box.project(z, x0, y1)]
        closed = np.asarray(points + [points[0]])
        ax.plot(closed[:, 0], closed[:, 1], color='#c5d0d8', lw=.8, alpha=.7, zorder=3)
        u, v = box.project(z, x0, y1)
        ax.text(u + .14, v - .20, rf'$z={z:g}$ cm', ha='left', va='top',
                fontsize=14, color='#f0f4f6', zorder=5)

    # Three physical axes use the actual projected cuboid edges, without a grid.
    for z in (0, 10, 20, 30, 40, 50):
        u, v = box.project(z, x0, y0)
        ax.plot((u, u), (v, v + .075), color='#cdd6de', lw=1, zorder=4)
        ax.text(u, v - .13, f'{z}', ha='center', va='top', fontsize=16)
    ax.text(box.length / 2, -.49, r'$z$ (cm)', ha='center', va='top', fontsize=19)
    for y in (-.5, 0, .5, 1, 1.5, 2):
        u, v = box.project(0, x0, y)
        ax.plot((u, u + .07), (v, v), color='#cdd6de', lw=1, zorder=4)
        ax.text(u - .13, v, f'{y:g}', ha='right', va='center', fontsize=16)
    ax.text(-.63, box.height / 2, r'$y$ (mm)', rotation=90, ha='center', va='center', fontsize=19)
    for x in (0, 1, 2, 3):
        u, v = box.project(0, x, y1)
        ax.plot((u, u), (v, v - .07), color='#cdd6de', lw=1, zorder=4)
        ax.text(u - .03, v + .08, f'{x:g}', ha='right', va='bottom', fontsize=14)
    ax.text(.80, box.height + .91, r'$x$ (mm)', rotation=29, ha='center', va='bottom', fontsize=18)

    ax.set_xlim(-.77, box.length + box.depth_u + .20)
    ax.set_ylim(-.77, box.height + box.depth_v + .65)
    fig.text(.023, .965, '(b)', fontsize=24, fontweight='bold', va='top')
    handles = [Line2D([], [], color='#00bff8', lw=3, label='Straight'),
               Line2D([], [], color='#ff7a12', lw=3, label='Self-accelerating')]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.38, .99), ncol=2,
               frameon=False, fontsize=16, handlelength=1.8, columnspacing=1.3)

    cmaps = intensity_colormaps()
    for j, cmap in enumerate(cmaps):
        cax = fig.add_axes((.77, .94 - j * .065, .17, .014))
        scalar = ScalarMappable(norm=Normalize(0, 1), cmap=cmap)
        bar = fig.colorbar(scalar, cax=cax, orientation='horizontal', ticks=[0, .5, 1])
        bar.ax.tick_params(labelsize=10, direction='in', pad=2, length=2)
        cax.text(-.055, .5, ('Straight', 'Accelerating')[j], transform=cax.transAxes,
                 ha='right', va='center', fontsize=11)
    fig.text(.85, .825, r'Slice $I/I_{\max}(z)$', ha='center', va='center', fontsize=13)
    fig.savefig(TRAJECTORY_PNG, dpi=500, bbox_inches='tight', pad_inches=.035)
    fig.savefig(TRAJECTORY_PDF, dpi=400, bbox_inches='tight', pad_inches=.035)
    plt.close(fig)

    np.savez_compressed(
        SIMULATION_NPZ, z_m=Z_PLANES_M,
        offsets_mm=np.linspace(-ROI_HALF_WIDTH_MM, ROI_HALF_WIDTH_MM, ROI_SAMPLES),
        straight_intensity=stacks[0], accelerating_intensity=stacks[1],
        straight_local_peak_intensity=np.asarray(peak_values[0]),
        accelerating_local_peak_intensity=np.asarray(peak_values[1]),
        straight_centers_mm=np.asarray(centers[0]), accelerating_centers_mm=np.asarray(centers[1]),
        intensity_normalization=np.asarray('each transverse slice divided by its local peak'),
        designed_interval_start_m=LENS_Z_M, phase_data_files=np.asarray([STRAIGHT_DATA.name, ACCEL_DATA.name]),
        wavelength_m=WAVELENGTH_M, pixel_pitch_m=PIXEL_PITCH_M,
        lens_focal_length_m=LENS_F_M, lens_position_m=LENS_Z_M, propagation_padding_factor=PAD_FACTOR,
        selected_planes_cm=np.asarray(SELECTED_PLANES_CM),
        projection=np.asarray('oblique parallel: z horizontal, y vertical, x up/right'),
        volume_opacity_model=np.asarray('linear extinction: 42*max(I/Imax-0.008, 0) per mm'),
        volume_interpolation=np.asarray('trilinear interpolation of simulated local cross sections; moving centers from F(z),G(z)'),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--render-only', action='store_true', help='Reuse the saved simulated intensity planes.')
    mode.add_argument('--phase-colorbar-only', action='store_true', help='Only export the standalone phase colorbar.')
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.phase_colorbar_only:
        save_phase_colorbar()
        return
    if args.render_only:
        with np.load(SIMULATION_NPZ, allow_pickle=False) as source:
            if not np.allclose(source['z_m'], Z_PLANES_M):
                raise ValueError('Cached z planes differ; run without --render-only first.')
            render_trajectory_panel(
                list(source['straight_intensity']), list(source['accelerating_intensity']),
                [source['straight_local_peak_intensity'], source['accelerating_local_peak_intensity']],
                [source['straight_centers_mm'], source['accelerating_centers_mm']],
            )
        return
    straight_data, accel_data = save_phase_images()
    save_phase_colorbar()
    x = straight_data["x"]
    y = straight_data["y"]
    if not (
        np.array_equal(x, accel_data["x"])
        and np.array_equal(y, accel_data["y"])
    ):
        raise ValueError("Straight and accelerating input grids are not aligned.")

    straight_images, straight_peaks, straight_centers = simulate_transverse_slices(
        straight_data, accelerated=False
    )
    accel_images, accel_peaks, accel_centers = simulate_transverse_slices(
        accel_data, accelerated=True
    )
    render_trajectory_panel(
        straight_images,
        accel_images,
        [straight_peaks, accel_peaks],
        [straight_centers, accel_centers],
    )
    print("Created phase panels:", STRAIGHT_PHASE_PNG, ACCEL_PHASE_PNG)
    print("Created subfigure (b):", TRAJECTORY_PNG, TRAJECTORY_PDF)
    print("Saved sampled intensity planes:", SIMULATION_NPZ)


if __name__ == "__main__":
    main()
